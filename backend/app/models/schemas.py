from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(default="default")
    use_cache: bool = Field(default=True)


class CitationItem(BaseModel):
    citation_id: int
    doc_code: str
    doc_title: str
    doc_category: str
    section_title: str
    parent_id: int
    child_id: int
    child_snippet: str
    parent_content: str
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class RiskCheckTrace(BaseModel):
    blocked: bool
    stage: str  # PASS | RULE_LEXICON | BERT_CLASSIFIER
    risk_category: Optional[str] = None
    matched_rules: List[str] = Field(default_factory=list)
    bert_probability: float = 0.0
    bert_label: str = "safe"
    reason: str = ""


class FaqCheckTrace(BaseModel):
    hit: bool
    candidate_faq_code: Optional[str] = None
    candidate_question: Optional[str] = None
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    query_slots: Dict[str, List[str]] = Field(default_factory=dict)
    faq_slots: Dict[str, List[str]] = Field(default_factory=dict)
    slot_passed: bool = False
    slot_reason: str = ""
    reject_reason: Optional[str] = None


class QueryRewriteTrace(BaseModel):
    original_query: str
    rewritten_query: str
    expanded_terms: List[str] = Field(default_factory=list)
    preserved_constraints: List[str] = Field(default_factory=list)
    rewrite_mode: str = "domain_expander"  # domain_expander | llm | disabled
    rerank_uses_original: bool = True


class ClaimCheckItem(BaseModel):
    claim: str
    supported: bool
    support_score: float
    matched_citation: Optional[int] = None


class ChatResponse(BaseModel):
    query: str
    answer: str
    decision: str  # FAQ_FAST_PATH | HIGH_CONFIDENCE | CONSERVATIVE | REFUSE
    decision_label: str
    confidence: float
    cache_hit: bool = False
    generation_mode: str = "grounded_synthesis"  # faq_direct | llm_rag | grounded_synthesis | refusal
    latency_ms: float
    citations: List[CitationItem] = Field(default_factory=list)
    risk_trace: RiskCheckTrace
    faq_trace: FaqCheckTrace
    rewrite_trace: QueryRewriteTrace
    claims: List[ClaimCheckItem] = Field(default_factory=list)
    fact_support_rate: float = 1.0


class DocumentCreateRequest(BaseModel):
    doc_code: Optional[str] = None
    title: str = Field(..., min_length=2, max_length=200)
    category: str = Field(default="企业知识文档")
    content: str = Field(..., min_length=30)


class FaqCreateRequest(BaseModel):
    category: str = Field(default="高频咨询")
    question: str = Field(..., min_length=3, max_length=300)
    answer: str = Field(..., min_length=5, max_length=1500)


class EvalRunRequest(BaseModel):
    mode: str = Field(default="quick")  # quick (30 stratified) | full (180 all) | intent_135 | faq_ablation
    limit: Optional[int] = None


class ConfigUpdateRequest(BaseModel):
    llm_api_base: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_model: Optional[str] = None
    high_confidence_threshold: Optional[float] = None
    conservative_threshold: Optional[float] = None
    faq_semantic_threshold: Optional[float] = None
    faq_bm25_threshold: Optional[float] = None
    risk_bert_threshold: Optional[float] = None
    enable_query_rewrite: Optional[bool] = None
    enable_faq_fastpath: Optional[bool] = None
    enable_risk_guard: Optional[bool] = None
    enable_redis_cache: Optional[bool] = None
