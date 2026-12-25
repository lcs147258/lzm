from __future__ import annotations

import os
from pydantic import BaseModel
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "基于检索增强生成的食品企业智能问答系统"
    database_url: str = "postgresql://foodrag:foodrag_secure_pwd@paradedb:5432/foodrag_db"
    redis_url: str = "redis://redis:6379/0"
    hf_endpoint: str = "https://huggingface.co"
    hf_home: str = "/app/hf_cache"
    model_artifacts_dir: str = "/app/model_artifacts"

    # Model IDs matching resume tech stack
    bge_m3_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-base"
    bge_small_model: str = "BAAI/bge-small-zh-v1.5"
    bert_risk_base_model: str = "google-bert/bert-base-chinese"

    # Parent-child chunking parameters (Parent 1200 chars, Child 300 chars)
    parent_chunk_size: int = 1200
    parent_chunk_overlap: int = 120
    child_chunk_size: int = 300
    child_chunk_overlap: int = 50

    # Retrieval & RRF parameters
    vector_top_k: int = 12
    bm25_top_k: int = 12
    rrf_k: int = 60
    rerank_top_k: int = 4

    # Default runtime thresholds
    high_confidence_threshold: float = 0.56
    conservative_threshold: float = 0.30
    faq_semantic_threshold: float = 0.78
    faq_bm25_threshold: float = 2.2
    risk_bert_threshold: float = 0.68

    # Optional external OpenAI-compatible LLM
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    cache_ttl_seconds: int = 600

    class Config:
        env_file = ".env"
        extra = "ignore"


class RuntimeConfig(BaseModel):
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    high_confidence_threshold: float = 0.56
    conservative_threshold: float = 0.30
    faq_semantic_threshold: float = 0.78
    faq_bm25_threshold: float = 2.2
    risk_bert_threshold: float = 0.68
    enable_query_rewrite: bool = True
    enable_faq_fastpath: bool = True
    enable_risk_guard: bool = True
    enable_redis_cache: bool = True


settings = Settings()
os.environ.setdefault("HF_ENDPOINT", settings.hf_endpoint)
os.environ.setdefault("HF_HOME", settings.hf_home)
