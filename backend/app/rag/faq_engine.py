from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import RuntimeConfig
from app.models.ml_engine import ml_engine
from app.models.schemas import FaqCheckTrace
from app.rag.chunker import extract_domain_slots, tokenize_for_bm25

logger = logging.getLogger(__name__)


class FaqFastPathEngine:
    """
    102-FAQ Fast-Path Engine:
      Jieba tokenization -> BM25 lexical recall -> Domain Slot Validation -> BGE-Small semantic re-verification.
    Prevents "答非所问" false pass-throughs (e.g. 外卖 vs 门店, 隔夜 vs 未开封, 猪蹄 vs 鸭脖).
    """

    def __init__(self) -> None:
        self.faqs: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.embeddings: Optional[np.ndarray] = None

    def build_index(self, faq_rows: List[Dict[str, Any]]) -> None:
        self.faqs = faq_rows
        tokenized_corpus = [
            tokenize_for_bm25(row["question"]) for row in faq_rows
        ]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        vecs = [row["embedding"] for row in faq_rows if row.get("embedding") is not None]
        if len(vecs) == len(faq_rows) and len(vecs) > 0:
            self.embeddings = np.asarray(vecs, dtype=np.float32)
        else:
            self.embeddings = None
        logger.info("FAQ Fast-Path index built with %d FAQs", len(self.faqs))

    @staticmethod
    def validate_slots(
        query_slots: Dict[str, List[str]], faq_slots: Dict[str, List[str]]
    ) -> Tuple[bool, str]:
        """
        Strict slot consistency verification:
          1. Product slot: if user specifies a concrete product, FAQ must match that product (no duck-neck answer for pork-trotter!).
          2. Channel slot: if user specifies a channel (外卖/团购/门店/团餐), FAQ cannot specify a different channel or omit critical channel (外卖/团购).
          3. Time/storage condition slot: if user mentions 隔夜/常温/已开封/加热, FAQ must match or not contradict it.
          4. Policy type slot: if both specify a policy_type and they are completely disjoint, reject!
        """
        # 1. Product check
        q_prods = set(query_slots.get("product", []))
        f_prods = set(faq_slots.get("product", []))
        if q_prods and f_prods and not (q_prods & f_prods):
            return False, f"产品槽位冲突：用户问{sorted(q_prods)}，候选FAQ为{sorted(f_prods)}"
        if q_prods and not f_prods:
            # Generic FAQ answering a specific product question -> safer to verify via RAG unless policy is universal
            if any(p in query_slots.get("policy_type", []) for p in ("价格", "规格", "配料过敏原")):
                return False, f"产品槽位缺失：用户指定具体产品{sorted(q_prods)}，候选FAQ为通用条目"

        # 2. Channel check (critical for 外卖 vs 门店 vs 团购!)
        q_ch = set(query_slots.get("channel", []))
        f_ch = set(faq_slots.get("channel", []))
        if q_ch and f_ch and not (q_ch & f_ch):
            return False, f"渠道槽位冲突：用户问{sorted(q_ch)}，候选FAQ为{sorted(f_ch)}"
        if (q_ch & {"外卖", "团购", "团餐"}) and not (f_ch & q_ch):
            return False, f"关键渠道约束缺失：用户限定{sorted(q_ch)}，候选FAQ未覆盖该渠道"

        # 3. Time & storage condition check (critical for 隔夜 / 已开封 / 常温 / 加热!)
        q_tc = set(query_slots.get("time_cond", []))
        f_tc = set(faq_slots.get("time_cond", []))
        if "隔夜" in q_tc and "隔夜" not in f_tc:
            return False, "关键条件缺失：用户包含「隔夜」条件，候选FAQ未针对隔夜场景"
        if "常温" in q_tc and "常温" not in f_tc:
            return False, "关键条件缺失：用户包含「常温」条件，候选FAQ未针对常温场景"
        if "未开封" in q_tc and "未开封" not in f_tc:
            return False, "关键状态缺失：用户明确询问「未开封」，候选FAQ未限定未开封状态"
        if "已开封" in q_tc and "已开封" not in f_tc:
            return False, "关键状态缺失：用户明确询问「已开封」，候选FAQ未限定已开封状态"
        if "加热" in q_tc and "加热" not in f_tc:
            return False, "食用条件缺失：用户问「加热/复热」，候选FAQ未覆盖加热场景"

        # 4. Policy type check
        q_pol = set(query_slots.get("policy_type", []))
        f_pol = set(faq_slots.get("policy_type", []))
        if q_pol and f_pol and not (q_pol & f_pol):
            return False, f"咨询意图槽位冲突：用户问{sorted(q_pol)}，候选FAQ为{sorted(f_pol)}"

        return True, "全部业务槽位校验一致"

    def search(self, query: str, cfg: RuntimeConfig) -> Tuple[FaqCheckTrace, Optional[Dict[str, Any]]]:
        if not cfg.enable_faq_fastpath or not self.faqs or self.bm25 is None:
            return (
                FaqCheckTrace(
                    hit=False,
                    reject_reason="FAQ 快速通道未启用或索引为空",
                ),
                None,
            )

        q_tokens = tokenize_for_bm25(query)
        q_slots = extract_domain_slots(query)
        if not q_tokens:
            return FaqCheckTrace(hit=False, query_slots=q_slots, reject_reason="有效检索词为空"), None

        bm25_scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(bm25_scores)[::-1][:5]

        # Encode query once with BGE-Small for semantic re-verification
        q_vec = None
        if ml_engine.ready and self.embeddings is not None:
            q_vec = np.asarray(ml_engine.encode_bge_small([query], is_query=True)[0], dtype=np.float32)

        best_candidate_trace: Optional[FaqCheckTrace] = None

        for idx in top_indices:
            idx = int(idx)
            faq = self.faqs[idx]
            b_score = float(bm25_scores[idx])
            f_slots = faq.get("slots") or extract_domain_slots(faq["question"])
            sem_score = float(np.dot(q_vec, self.embeddings[idx])) if (q_vec is not None and self.embeddings is not None) else 0.0
            slot_ok, slot_msg = self.validate_slots(q_slots, f_slots)

            trace = FaqCheckTrace(
                hit=False,
                candidate_faq_code=faq["faq_code"],
                candidate_question=faq["question"],
                bm25_score=round(b_score, 3),
                semantic_score=round(sem_score, 4),
                query_slots=q_slots,
                faq_slots=f_slots,
                slot_passed=slot_ok,
                slot_reason=slot_msg,
            )

            if best_candidate_trace is None:
                best_candidate_trace = trace

            # Require ALL THREE gates: BM25 lexical match + Slot validation + BGE-Small semantic match
            if b_score >= cfg.faq_bm25_threshold and slot_ok and sem_score >= cfg.faq_semantic_threshold:
                trace.hit = True
                trace.reject_reason = None
                return trace, faq

            # Also allow very high semantic similarity (>= 0.88) when slots pass even if BM25 is slightly below threshold
            if sem_score >= max(cfg.faq_semantic_threshold + 0.08, 0.88) and slot_ok and b_score >= 1.2:
                trace.hit = True
                trace.reject_reason = None
                return trace, faq

        # Build clear rejection reason for the top candidate
        assert best_candidate_trace is not None
        reasons: List[str] = []
        if best_candidate_trace.bm25_score < cfg.faq_bm25_threshold:
            reasons.append(f"BM25得分 {best_candidate_trace.bm25_score:.2f} < {cfg.faq_bm25_threshold}")
        if not best_candidate_trace.slot_passed:
            reasons.append(best_candidate_trace.slot_reason)
        if best_candidate_trace.semantic_score < cfg.faq_semantic_threshold:
            reasons.append(
                f"BGE-Small语义分 {best_candidate_trace.semantic_score:.3f} < {cfg.faq_semantic_threshold}"
            )
        best_candidate_trace.reject_reason = "；".join(reasons) if reasons else "未达到FAQ直出阈值，转入全链路RAG"
        return best_candidate_trace, None


faq_engine = FaqFastPathEngine()
