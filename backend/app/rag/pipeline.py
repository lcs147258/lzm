from __future__ import annotations

import json
import time
from typing import Iterator, Optional

from app.cache import redis_store
from app.config import RuntimeConfig
from app.database import db
from app.eval.claim_verifier import verify_claims_against_citations
from app.models.schemas import ChatResponse, CitationItem, FaqCheckTrace, QueryRewriteTrace
from app.rag.faq_engine import faq_engine
from app.rag.generator import decide_confidence_tier, generate_answer, stream_generate_answer
from app.rag.query_rewriter import rewrite_query
from app.rag.retriever import hybrid_retrieve_and_rerank
from app.rag.risk_guard import check_high_risk


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def run_rag_pipeline(
    query: str,
    session_id: str = "default",
    use_cache: bool = True,
    cfg_override: Optional[RuntimeConfig] = None,
    record_log: bool = True,
) -> ChatResponse:
    """
    End-to-End Enterprise RAG Pipeline:
      0. Redis Query Cache Check
      1. High-Risk Consultation Interception (Rule Lexicon + Fine-tuned bert-base-chinese)
      2. 102-FAQ Fast-Path (Jieba + BM25 + Domain Slot Validation + BGE-Small Semantic Re-check)
      3. Query Rewriting (Domain/LLM expansion while locking critical constraints like 外卖/隔夜)
      4. Hybrid Retrieval (pgvector BGE-M3 + ParadeDB pg_search BM25 + RRF -> Parent Chunk -> CrossEncoder on ORIGINAL query)
      5. Confidence-Tiered Generation (HIGH_CONFIDENCE / CONSERVATIVE / REFUSE)
      6. Claim-Level Evidence Verification + Redis Cache & ParadeDB QA Audit Log
    """
    t0 = time.perf_counter()
    clean_q = query.strip()
    cfg = cfg_override or redis_store.get_runtime_config()

    # Step 0: Redis Cache Check
    if use_cache and cfg.enable_redis_cache:
        cached = redis_store.get_cached_answer(clean_q, cfg)
        if cached:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            resp = ChatResponse(**{**cached, "cache_hit": True, "latency_ms": latency_ms})
            if record_log:
                redis_store.append_session_turn(session_id, "user", clean_q)
                redis_store.append_session_turn(
                    session_id, "assistant", resp.answer, {"decision": resp.decision, "cache_hit": True}
                )
            return resp

    # Step 1: High-Risk Interception (Rule Lexicon + Fine-Tuned bert-base-chinese)
    risk_trace, refusal_text = check_high_risk(clean_q, cfg)
    if risk_trace.blocked and refusal_text:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        resp = ChatResponse(
            query=clean_q,
            answer=refusal_text,
            decision="REFUSE",
            decision_label="高风险合规拦截",
            confidence=round(1.0 - risk_trace.bert_probability, 4) if risk_trace.bert_probability <= 1 else 0.0,
            cache_hit=False,
            generation_mode="refusal",
            latency_ms=latency_ms,
            citations=[],
            risk_trace=risk_trace,
            faq_trace=FaqCheckTrace(hit=False, reject_reason="高风险拦截阶段已终止后续流程"),
            rewrite_trace=QueryRewriteTrace(
                original_query=clean_q, rewritten_query=clean_q, rewrite_mode="skipped_risk"
            ),
            claims=[],
            fact_support_rate=1.0,
        )
        _finalize(resp, session_id, cfg, record_log, use_cache)
        return resp

    # Step 2: 102-FAQ Fast-Path (Jieba + BM25 + Slot Validation + BGE-Small)
    faq_trace, matched_faq = faq_engine.search(clean_q, cfg)
    if faq_trace.hit and matched_faq is not None:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        faq_cite = CitationItem(
            citation_id=1,
            doc_code=matched_faq["faq_code"],
            doc_title=f"企业高频 FAQ 知识库（{matched_faq['category']}）",
            doc_category=matched_faq["category"],
            section_title=matched_faq["question"],
            parent_id=0,
            child_id=int(matched_faq.get("id", 0)),
            child_snippet=matched_faq["answer"],
            parent_content=f"标准问题：{matched_faq['question']}\n官方答复：{matched_faq['answer']}",
            bm25_score=faq_trace.bm25_score,
            vector_score=faq_trace.semantic_score,
            rrf_score=faq_trace.semantic_score,
            rerank_score=faq_trace.semantic_score,
        )
        claims, support_rate = verify_claims_against_citations(
            matched_faq["answer"], [faq_cite], is_faq_direct=True
        )
        resp = ChatResponse(
            query=clean_q,
            answer=matched_faq["answer"],
            decision="FAQ_FAST_PATH",
            decision_label="高频FAQ直出（免大模型）",
            confidence=round(faq_trace.semantic_score, 4),
            cache_hit=False,
            generation_mode="faq_direct",
            latency_ms=latency_ms,
            citations=[faq_cite],
            risk_trace=risk_trace,
            faq_trace=faq_trace,
            rewrite_trace=QueryRewriteTrace(
                original_query=clean_q, rewritten_query=clean_q, rewrite_mode="skipped_faq"
            ),
            claims=claims,
            fact_support_rate=support_rate,
        )
        _finalize(resp, session_id, cfg, record_log, use_cache)
        return resp

    # Step 3: Query Rewriting (preserving original constraints like 外卖 / 隔夜)
    rewrite_trace = rewrite_query(clean_q, cfg)

    # Step 4: Hybrid Retrieval (pgvector + ParadeDB BM25 + RRF -> Parent Chunk -> CrossEncoder on ORIGINAL query)
    citations = hybrid_retrieve_and_rerank(
        original_query=clean_q,
        rewritten_query=rewrite_trace.rewritten_query,
    )

    # Step 5: Confidence Tiering & Grounded Generation
    decision, decision_label, confidence = decide_confidence_tier(clean_q, citations, cfg)
    answer_text, gen_mode = generate_answer(clean_q, decision, citations, cfg)

    # Step 6: Claim-Level Grounding Check
    if decision == "REFUSE":
        claims, support_rate = [], 1.0
    else:
        claims, support_rate = verify_claims_against_citations(answer_text, citations)

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    resp = ChatResponse(
        query=clean_q,
        answer=answer_text,
        decision=decision,
        decision_label=decision_label,
        confidence=confidence,
        cache_hit=False,
        generation_mode=gen_mode,
        latency_ms=latency_ms,
        citations=citations if decision != "REFUSE" else citations[:2],
        risk_trace=risk_trace,
        faq_trace=faq_trace,
        rewrite_trace=rewrite_trace,
        claims=claims,
        fact_support_rate=support_rate,
    )
    _finalize(resp, session_id, cfg, record_log, use_cache)
    return resp


def stream_rag_pipeline(
    query: str,
    session_id: str = "default",
    use_cache: bool = True,
    cfg_override: Optional[RuntimeConfig] = None,
    record_log: bool = True,
) -> Iterator[str]:
    """
    SSE-streaming variant of the Enterprise RAG Pipeline.
    Emits live `status` stage updates, real-time `delta` tokens from the LLM (or chunked fallback),
    and a final `done` event containing the complete ChatResponse payload with citations & traces.
    """
    t0 = time.perf_counter()
    clean_q = query.strip()
    cfg = cfg_override or redis_store.get_runtime_config()

    try:
        # Step 0: Redis Cache Check (instant return)
        if use_cache and cfg.enable_redis_cache:
            cached = redis_store.get_cached_answer(clean_q, cfg)
            if cached:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                resp = ChatResponse(**{**cached, "cache_hit": True, "latency_ms": latency_ms})
                if record_log:
                    redis_store.append_session_turn(session_id, "user", clean_q)
                    redis_store.append_session_turn(
                        session_id, "assistant", resp.answer, {"decision": resp.decision, "cache_hit": True}
                    )
                yield _sse("done", resp.model_dump())
                return

        # Step 1: High-Risk Interception
        yield _sse("status", {
            "stage": "risk",
            "label": "正在进行规则词表与 BERT 风控审查…",
            "customer_label": "正在理解您的问题…",
        })
        risk_trace, refusal_text = check_high_risk(clean_q, cfg)
        if risk_trace.blocked and refusal_text:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            resp = ChatResponse(
                query=clean_q,
                answer=refusal_text,
                decision="REFUSE",
                decision_label="高风险合规拦截",
                confidence=round(1.0 - risk_trace.bert_probability, 4) if risk_trace.bert_probability <= 1 else 0.0,
                cache_hit=False,
                generation_mode="refusal",
                latency_ms=latency_ms,
                citations=[],
                risk_trace=risk_trace,
                faq_trace=FaqCheckTrace(hit=False, reject_reason="高风险拦截阶段已终止后续流程"),
                rewrite_trace=QueryRewriteTrace(
                    original_query=clean_q, rewritten_query=clean_q, rewrite_mode="skipped_risk"
                ),
                claims=[],
                fact_support_rate=1.0,
            )
            _finalize(resp, session_id, cfg, record_log, use_cache)
            yield _sse("done", resp.model_dump())
            return

        # Step 2: 102-FAQ Fast-Path
        yield _sse("status", {
            "stage": "faq",
            "label": "正在匹配 102 条高频 FAQ 槽位快速通道…",
            "customer_label": "正在查询常见服务指南…",
        })
        faq_trace, matched_faq = faq_engine.search(clean_q, cfg)
        if faq_trace.hit and matched_faq is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            faq_cite = CitationItem(
                citation_id=1,
                doc_code=matched_faq["faq_code"],
                doc_title=f"企业高频 FAQ 知识库（{matched_faq['category']}）",
                doc_category=matched_faq["category"],
                section_title=matched_faq["question"],
                parent_id=0,
                child_id=int(matched_faq.get("id", 0)),
                child_snippet=matched_faq["answer"],
                parent_content=f"标准问题：{matched_faq['question']}\n官方答复：{matched_faq['answer']}",
                bm25_score=faq_trace.bm25_score,
                vector_score=faq_trace.semantic_score,
                rrf_score=faq_trace.semantic_score,
                rerank_score=faq_trace.semantic_score,
            )
            claims, support_rate = verify_claims_against_citations(
                matched_faq["answer"], [faq_cite], is_faq_direct=True
            )
            resp = ChatResponse(
                query=clean_q,
                answer=matched_faq["answer"],
                decision="FAQ_FAST_PATH",
                decision_label="高频FAQ直出（免大模型）",
                confidence=round(faq_trace.semantic_score, 4),
                cache_hit=False,
                generation_mode="faq_direct",
                latency_ms=latency_ms,
                citations=[faq_cite],
                risk_trace=risk_trace,
                faq_trace=faq_trace,
                rewrite_trace=QueryRewriteTrace(
                    original_query=clean_q, rewritten_query=clean_q, rewrite_mode="skipped_faq"
                ),
                claims=claims,
                fact_support_rate=support_rate,
            )
            _finalize(resp, session_id, cfg, record_log, use_cache)
            yield _sse("done", resp.model_dump())
            return

        # Step 3: Query Rewriting
        yield _sse("status", {
            "stage": "rewrite",
            "label": "正在进行查询改写与业务限定词锁定…",
            "customer_label": "正在为您检索官方产品与服务手册…",
        })
        rewrite_trace = rewrite_query(clean_q, cfg)

        # Step 4: Hybrid Retrieval & CrossEncoder Rerank
        yield _sse("status", {
            "stage": "retrieve",
            "label": "正在执行 BGE-M3 向量 + ParadeDB BM25 混合检索与 CrossEncoder 精排…",
            "customer_label": "正在核对官方规范条款…",
        })
        citations = hybrid_retrieve_and_rerank(
            original_query=clean_q,
            rewritten_query=rewrite_trace.rewritten_query,
        )
        decision, decision_label, confidence = decide_confidence_tier(clean_q, citations, cfg)

        # Step 5: Streamed Generation
        yield _sse("status", {
            "stage": "generate",
            "label": f"精排完成（置信度 {confidence * 100:.1f}%），正在流式生成溯源答复…",
            "customer_label": "已核对官方规范条款，正在为您整理答复…",
            "decision": decision,
            "decision_label": decision_label,
        })

        chunks: list[str] = []
        gen_mode = "refusal" if decision == "REFUSE" else "grounded_synthesis"
        for delta_text, mode in stream_generate_answer(clean_q, decision, citations, cfg):
            gen_mode = mode
            chunks.append(delta_text)
            if decision != "REFUSE":
                yield _sse("delta", {"delta": delta_text, "generation_mode": gen_mode})

        answer_text = "".join(chunks).strip()

        # Step 6: Claim-Level Grounding Check
        if decision == "REFUSE":
            claims, support_rate = [], 1.0
        else:
            claims, support_rate = verify_claims_against_citations(answer_text, citations)

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        resp = ChatResponse(
            query=clean_q,
            answer=answer_text,
            decision=decision,
            decision_label=decision_label,
            confidence=confidence,
            cache_hit=False,
            generation_mode=gen_mode,
            latency_ms=latency_ms,
            citations=citations if decision != "REFUSE" else citations[:2],
            risk_trace=risk_trace,
            faq_trace=faq_trace,
            rewrite_trace=rewrite_trace,
            claims=claims,
            fact_support_rate=support_rate,
        )
        _finalize(resp, session_id, cfg, record_log, use_cache)
        yield _sse("done", resp.model_dump())
    except Exception as exc:
        yield _sse("error", {"detail": f"流式问答处理异常：{exc}"})


def _finalize(
    resp: ChatResponse,
    session_id: str,
    cfg: RuntimeConfig,
    record_log: bool,
    use_cache: bool,
) -> None:
    if use_cache and cfg.enable_redis_cache:
        redis_store.set_cached_answer(resp.query, cfg, resp.model_dump())

    if record_log:
        redis_store.append_session_turn(session_id, "user", resp.query)
        redis_store.append_session_turn(
            session_id,
            "assistant",
            resp.answer,
            {"decision": resp.decision, "confidence": resp.confidence, "cache_hit": resp.cache_hit},
        )
        try:
            db.log_qa(
                session_id=session_id,
                original_query=resp.query,
                rewritten_query=resp.rewrite_trace.rewritten_query,
                decision=resp.decision,
                risk_blocked=resp.risk_trace.blocked,
                faq_hit=resp.faq_trace.hit,
                confidence=resp.confidence,
                cache_hit=resp.cache_hit,
                latency_ms=resp.latency_ms,
                answer=resp.answer,
                trace=resp.model_dump(),
            )
        except Exception:
            pass
