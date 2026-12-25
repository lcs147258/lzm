from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from app.models.ml_engine import ml_engine
from app.models.schemas import CitationItem, ClaimCheckItem
from app.rag.chunker import tokenize_for_bm25


def extract_atomic_claims(answer: str) -> List[str]:
    """Split a generated answer into atomic factual claims (filtering meta/disclaimer lead-ins)."""
    cleaned = re.sub(r"\[\d+\]", "", answer)
    cleaned = re.sub(r"\*+([^*]+)\*+", r"\1", cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

    claims: List[str] = []
    skip_prefixes = (
        "根据企业现行规范",
        "根据当前知识库检索",
        "注：",
        "建议您",
        "抱歉，当前企业知识库",
        "【",
    )
    for ln in lines:
        ln = re.sub(r"^[-•\d\.、]+\s*", "", ln).strip()
        if not ln or any(ln.startswith(p) for p in skip_prefixes):
            continue
        parts = re.split(r"[。！？；]", ln)
        for p in parts:
            p = p.strip()
            if len(p) >= 8 and not any(p.startswith(sp) for sp in skip_prefixes):
                claims.append(p)
    return claims[:10]


def verify_claims_against_citations(
    answer: str,
    citations: List[CitationItem],
    is_faq_direct: bool = False,
) -> Tuple[List[ClaimCheckItem], float]:
    """
    Claim-level grounding verification:
      Checks every atomic factual claim in the generated answer against the retrieved evidence
      (lexical token overlap + numeric integrity + BGE-Small semantic alignment) to compute
      Fact Support Rate (事实支撑率) and Hallucination Rate (实际幻觉率).
    """
    claims = extract_atomic_claims(answer)
    if not claims:
        return [], 1.0

    if is_faq_direct:
        items = [
            ClaimCheckItem(claim=c, supported=True, support_score=0.98, matched_citation=1)
            for c in claims
        ]
        return items, 1.0

    if not citations:
        items = [
            ClaimCheckItem(claim=c, supported=False, support_score=0.0, matched_citation=None)
            for c in claims
        ]
        return items, 0.0

    # Precompute BGE-Small embeddings for claims & citations if engine ready
    claim_vecs = ml_engine.encode_bge_small(claims, is_query=False) if ml_engine.ready else []
    cite_texts = [c.parent_content for c in citations]
    cite_vecs = ml_engine.encode_bge_small(cite_texts, is_query=False) if ml_engine.ready else []

    results: List[ClaimCheckItem] = []
    supported_count = 0

    for idx, claim in enumerate(claims):
        c_tokens = set(tokenize_for_bm25(claim))
        c_nums = set(re.findall(r"\d+(?:\.\d+)?", claim))
        best_score = 0.0
        best_cid: Optional[int] = None

        for j, cite in enumerate(citations):
            p_text = cite.parent_content
            p_tokens = set(tokenize_for_bm25(p_text))
            lex_recall = len(c_tokens & p_tokens) / max(len(c_tokens), 1)

            # Numbers in claim must appear in evidence to prevent numeric hallucination!
            if c_nums:
                num_hits = sum(1 for n in c_nums if n in p_text)
                num_ratio = num_hits / len(c_nums)
            else:
                num_ratio = 1.0

            sem_sim = (
                ml_engine.cosine_similarity(claim_vecs[idx], cite_vecs[j])
                if (claim_vecs and cite_vecs)
                else lex_recall
            )

            # Direct substring check (extractive grounding)
            norm_claim = re.sub(r"[\s，。、；：！？\"'（）()【】]", "", claim)
            norm_parent = re.sub(r"[\s，。、；：！？\"'（）()【】]", "", p_text)
            if len(norm_claim) >= 10 and norm_claim[:18] in norm_parent:
                score = 0.99
            else:
                score = (0.45 * lex_recall + 0.35 * sem_sim + 0.20 * num_ratio)
                if c_nums and num_ratio < 0.5:
                    score *= 0.55

            if score > best_score:
                best_score = score
                best_cid = cite.citation_id

        is_supported = best_score >= 0.52
        if is_supported:
            supported_count += 1
        results.append(
            ClaimCheckItem(
                claim=claim,
                supported=is_supported,
                support_score=round(min(1.0, best_score), 4),
                matched_citation=best_cid if is_supported else None,
            )
        )

    support_rate = round(supported_count / max(len(results), 1), 4)
    return results, support_rate


def evaluate_key_facts(
    answer: str,
    retrieved_text: str,
    key_facts: List[str],
) -> Dict[str, object]:
    """
    Compare expected atomic Key Facts against BOTH generated answer and retrieved contexts,
    enabling exact failure attribution:
      - 检索遗漏 (Retrieval Miss): key fact missing from BOTH retrieved context and answer
      - 答案遗漏 (Answer Omission): key fact present in retrieved context, but missed in answer
      - 完整覆盖 (Covered): key fact present in generated answer
    """
    if not key_facts:
        return {
            "key_fact_recall": 1.0,
            "context_fact_recall": 1.0,
            "hit_facts": [],
            "answer_omissions": [],
            "retrieval_misses": [],
        }

    norm_ans = re.sub(r"[\s,，]", "", answer).lower()
    norm_ctx = re.sub(r"[\s,，]", "", retrieved_text).lower()

    hit_facts: List[str] = []
    answer_omissions: List[str] = []
    retrieval_misses: List[str] = []

    for kf in key_facts:
        kf_norm = re.sub(r"[\s,，]", "", kf).lower()
        in_ans = kf_norm in norm_ans
        in_ctx = kf_norm in norm_ctx
        if in_ans:
            hit_facts.append(kf)
        elif in_ctx:
            answer_omissions.append(kf)
        else:
            retrieval_misses.append(kf)

    total = len(key_facts)
    return {
        "key_fact_recall": round(len(hit_facts) / total, 4),
        "context_fact_recall": round((len(hit_facts) + len(answer_omissions)) / total, 4),
        "hit_facts": hit_facts,
        "answer_omissions": answer_omissions,
        "retrieval_misses": retrieval_misses,
    }
