from __future__ import annotations

import json
import logging
import re
from typing import Iterator, List, Tuple

import httpx

from app.config import RuntimeConfig
from app.models.ml_engine import ml_engine
from app.models.schemas import CitationItem
from app.rag.chunker import tokenize_for_bm25

logger = logging.getLogger(__name__)


def decide_confidence_tier(
    original_query: str,
    citations: List[CitationItem],
    cfg: RuntimeConfig,
) -> Tuple[str, str, float]:
    """
    Determine response policy from CrossEncoder rerank score and lexical/evidence alignment:
      - HIGH_CONFIDENCE: strong semantic + lexical grounding -> direct authoritative answer
      - CONSERVATIVE: partial/boundary evidence -> cautious hedged response + verification reminder
      - REFUSE: no reliable evidence -> safe refusal preventing hallucination
    """
    if not citations:
        return "REFUSE", "无可靠依据拒答", 0.0

    top = citations[0]
    rerank_top = float(top.rerank_score)

    # Secondary lexical anchor guard: catches out-of-domain queries that share generic words (e.g. "多少钱", "保质期")
    # with unrelated KB passages (e.g. asking about "麻辣小龙虾" or "股票代码" or "奶茶")
    q_tokens = set(tokenize_for_bm25(original_query))
    evidence_text = " ".join(c.parent_content for c in citations[:2])
    overlap_tokens = [t for t in q_tokens if len(t) >= 2 and t in evidence_text]
    overlap_ratio = len(overlap_tokens) / max(len([t for t in q_tokens if len(t) >= 2]), 1)

    # Combine CrossEncoder confidence with modest lexical anchor awareness
    adjusted_conf = rerank_top
    if overlap_ratio < 0.15 and rerank_top < 0.72:
        adjusted_conf = min(adjusted_conf, 0.24)
    elif overlap_ratio < 0.28 and rerank_top < 0.55:
        adjusted_conf *= 0.75

    adjusted_conf = round(max(0.0, min(1.0, adjusted_conf)), 4)

    if adjusted_conf >= cfg.high_confidence_threshold:
        return "HIGH_CONFIDENCE", "高置信度正常回答", adjusted_conf
    if adjusted_conf >= cfg.conservative_threshold:
        return "CONSERVATIVE", "证据边界保守回答", adjusted_conf
    return "REFUSE", "低置信度直接拒答", adjusted_conf


def _split_evidence_sentences(text: str) -> List[str]:
    """Split a parent chunk into clean self-contained factual sentences."""
    cleaned = re.sub(r"^【[^】]+】\s*", "", text.strip())
    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    sentences: List[str] = []
    for ln in raw_lines:
        # Remove leading markdown bullet dashes
        ln = re.sub(r"^[-•]\s*", "", ln).strip()
        if not ln:
            continue
        parts = re.split(r"(?<=[。！？；])", ln)
        for p in parts:
            p = p.strip()
            if len(p) >= 8:
                sentences.append(p)
    return sentences


def _grounded_local_synthesis(
    original_query: str,
    decision: str,
    citations: List[CitationItem],
) -> str:
    """
    Zero-hallucination local synthesis engine (works out-of-the-box without external paid LLM API).
    Extracts and ranks the highest-evidence sentences from the reranked parent chunks using
    CrossEncoder + lexical overlap against the ORIGINAL query, preserving exact numbers and rules.
    """
    if decision == "REFUSE" or not citations:
        return (
            "抱歉，当前企业知识库中未检索到与您问题直接相关的可靠业务依据，为避免编造错误信息，系统无法直接作答。\n\n"
            "建议您：\n"
            "1. 确认所咨询的产品名称、渠道（门店/外卖/团购）或政策类别是否属于当前业务手册范围；\n"
            "2. 如需查询实时库存、单店个案或未收录政策，请联系所属大区经理或总部客服专席核实。"
        )

    q_tokens = set(tokenize_for_bm25(original_query))
    candidate_sents: List[Tuple[int, str, float]] = []
    seen_norm = set()

    for cite in citations[:3]:
        # Skip low-relevance trailing citations so irrelevant passages don't pollute synthesis
        if cite.citation_id > 1 and cite.rerank_score < 0.28:
            continue
        for sent in _split_evidence_sentences(cite.parent_content):
            norm = re.sub(r"\s+", "", sent)
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            s_tokens = set(tokenize_for_bm25(sent))
            lex_overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
            candidate_sents.append((cite.citation_id, sent, lex_overlap + cite.rerank_score * 0.35))

    if not candidate_sents:
        top = citations[0]
        body = re.sub(r"^【[^】]+】\s*", "", top.child_snippet).strip()
        return f"根据《{top.doc_title}》（{top.section_title}）[{top.citation_id}]：\n{body}"

    # Pre-select top 10 by heuristic, then precision-rank with CrossEncoder against ORIGINAL query
    candidate_sents.sort(key=lambda x: x[2], reverse=True)
    shortlist = candidate_sents[:8]

    if ml_engine.ready and len(shortlist) > 1:
        ce_scores = ml_engine.rerank(original_query, [s[1] for s in shortlist])
        scored = [
            (cid, sent, 0.72 * ce + 0.28 * heur)
            for (cid, sent, heur), ce in zip(shortlist, ce_scores)
        ]
        scored.sort(key=lambda x: x[2], reverse=True)
    else:
        scored = shortlist

    # Keep top 2~3 tightly grounded factual sentences
    picked = scored[:3]
    # Filter out clearly weak extra sentences
    top_s = picked[0][2]
    final_sents = [item for idx, item in enumerate(picked) if idx == 0 or item[2] >= top_s * 0.62]

    lines: List[str] = []
    if decision == "CONSERVATIVE":
        lines.append(
            "根据当前知识库检索到的相关条款，为您整理参考依据如下（涉及具体边界条件或个案，建议结合门店/总部人工复核确认）："
        )
    else:
        lines.append(f"根据企业现行规范《{citations[0].doc_title}》等知识库依据，答复如下：")

    for cid, sent, _ in final_sents:
        clean_sent = sent.rstrip("；;")
        if not clean_sent.endswith(("。", "！", "？")):
            clean_sent += "。"
        lines.append(f"- {clean_sent} [{cid}]")

    if decision == "CONSERVATIVE":
        lines.append(
            "\n*注：以上内容仅依据已收录的通用规范条款作保守答复，未超出文档明确约定范围。*"
        )

    return "\n".join(lines)


def _build_llm_messages(
    original_query: str,
    decision: str,
    citations: List[CitationItem],
) -> List[dict]:
    context_blocks = []
    for c in citations:
        context_blocks.append(
            f"[证据 {c.citation_id}] 来源：《{c.doc_title}》- {c.section_title}\n{c.parent_content}"
        )
    context_str = "\n\n".join(context_blocks)

    tone_instruction = (
        "当前检索置信度处于中等边界，请务必采用保守谨慎的话术，仅陈述资料中明确写明的条款，对于未涵盖的边界情形须明确提醒用户联系门店或总部人工核实，严禁推测或编造。"
        if decision == "CONSERVATIVE"
        else "请以自然亲切、专业清晰的官方客服口吻直接回答，不要在正文里出现“知识库证据”“参考材料”等内部系统字样。"
    )

    system_prompt = (
        "你是食品企业官方智能客服与门店业务知识助手。严格遵守以下规则：\n"
        "1. 只能依据下方【参考资料】作答，严禁编造任何未在资料中出现的价格、克重、保质期、折扣或政策条款；\n"
        "2. 严格保留用户原始问题中的限定条件（如「外卖」「门店」「隔夜」「未开封」「已开封」等），不得张冠李戴；\n"
        "3. 每条关键事实后请用方括号标明资料编号，如 [1]、[2]；\n"
        f"4. {tone_instruction}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"【参考资料】\n{context_str}\n\n【用户原始问题】\n{original_query}",
        },
    ]


def _call_external_llm(
    original_query: str,
    decision: str,
    citations: List[CitationItem],
    cfg: RuntimeConfig,
) -> str:
    """Call any OpenAI-compatible LLM (GLM / DeepSeek / DashScope / SiliconFlow / OpenAI / Ollama) with strict grounding prompt."""
    url = cfg.llm_api_base.rstrip("/") + "/chat/completions"
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {cfg.llm_api_key}", "Content-Type": "application/json"},
        json={
            "model": cfg.llm_model,
            "messages": _build_llm_messages(original_query, decision, citations),
            "temperature": 0.15,
            "max_tokens": 600,
        },
        timeout=25.0,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _stream_external_llm(
    original_query: str,
    decision: str,
    citations: List[CitationItem],
    cfg: RuntimeConfig,
) -> Iterator[str]:
    """Stream tokens incrementally from an OpenAI-compatible chat completions endpoint."""
    url = cfg.llm_api_base.rstrip("/") + "/chat/completions"
    with httpx.stream(
        "POST",
        url,
        headers={
            "Authorization": f"Bearer {cfg.llm_api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        json={
            "model": cfg.llm_model,
            "messages": _build_llm_messages(original_query, decision, citations),
            "temperature": 0.15,
            "max_tokens": 600,
            "stream": True,
        },
        timeout=httpx.Timeout(connect=10.0, read=45.0, write=15.0, pool=10.0),
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("data:"):
                payload = line[5:].strip()
            else:
                continue
            if not payload or payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                yield content


def generate_answer(
    original_query: str,
    decision: str,
    citations: List[CitationItem],
    cfg: RuntimeConfig,
) -> Tuple[str, str]:
    """Generate final grounded response (External LLM if configured, else Grounded Extractive Synthesis)."""
    if decision == "REFUSE":
        return _grounded_local_synthesis(original_query, "REFUSE", citations), "refusal"

    if cfg.llm_api_key and cfg.llm_api_base:
        try:
            answer = _call_external_llm(original_query, decision, citations, cfg)
            return answer, "llm_rag"
        except Exception as exc:
            logger.warning("External LLM failed (%s), falling back to grounded synthesis", exc)

    return _grounded_local_synthesis(original_query, decision, citations), "grounded_synthesis"


def stream_generate_answer(
    original_query: str,
    decision: str,
    citations: List[CitationItem],
    cfg: RuntimeConfig,
) -> Iterator[Tuple[str, str]]:
    """
    Yield (delta_text, gen_mode) tuples incrementally for SSE streaming.
    Falls back seamlessly to local grounded synthesis if external LLM fails before emitting tokens.
    """
    if decision == "REFUSE":
        text = _grounded_local_synthesis(original_query, "REFUSE", citations)
        yield text, "refusal"
        return

    if cfg.llm_api_key and cfg.llm_api_base:
        emitted = False
        try:
            for token in _stream_external_llm(original_query, decision, citations, cfg):
                emitted = True
                yield token, "llm_rag"
            if emitted:
                return
        except Exception as exc:
            logger.warning("External LLM stream failed (%s), falling back to grounded synthesis", exc)
            if emitted:
                return

    text = _grounded_local_synthesis(original_query, decision, citations)
    # Chunk local synthesis cleanly so UI still animates smoothly when no external API is configured
    step = 18
    for i in range(0, len(text), step):
        yield text[i : i + step], "grounded_synthesis"
