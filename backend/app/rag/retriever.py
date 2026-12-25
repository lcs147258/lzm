from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.config import settings
from app.database import db
from app.models.ml_engine import ml_engine
from app.models.schemas import CitationItem
from app.rag.chunker import tokenize_for_bm25

logger = logging.getLogger(__name__)


def hybrid_retrieve_and_rerank(
    original_query: str,
    rewritten_query: str,
    vector_top_k: int = settings.vector_top_k,
    bm25_top_k: int = settings.bm25_top_k,
    rrf_k: int = settings.rrf_k,
    rerank_top_k: int = settings.rerank_top_k,
) -> List[CitationItem]:
    """
    Full Hybrid Parent-Child Retrieval Pipeline:
      1. Dense Semantic Recall via pgvector (BGE-M3 1024-dim embedding of rewritten_query)
      2. Sparse Keyword Recall via ParadeDB pg_search BM25 (Jieba tokens of rewritten_query)
      3. Reciprocal Rank Fusion (RRF: 1 / (k + rank)) at Child Chunk level
      4. Map winning Child Chunks -> Parent Chunks (1200 chars, deduplicated by parent_id)
      5. CrossEncoder Reranking (BAAI/bge-reranker-base) strictly using ORIGINAL user query
         so critical constraints (e.g. 外卖 / 隔夜) are never diluted by query expansion!
    """
    if not ml_engine.ready:
        return []

    # Step 1: pgvector dense semantic recall
    q_emb = ml_engine.encode_bge_m3([rewritten_query])[0]
    vec_rows = db.search_vector(q_emb, top_k=vector_top_k)

    # Step 2: ParadeDB BM25 keyword recall
    bm25_tokens = tokenize_for_bm25(rewritten_query)
    bm25_rows = db.search_bm25(bm25_tokens, top_k=bm25_top_k)

    # Step 3: RRF fusion at Child Chunk granularity
    fused_children: Dict[int, Dict[str, Any]] = {}

    for rank, row in enumerate(vec_rows, start=1):
        cid = int(row["child_id"])
        entry = fused_children.setdefault(
            cid,
            {
                "child_id": cid,
                "parent_id": int(row["parent_id"]),
                "doc_id": int(row["doc_id"]),
                "doc_code": row["doc_code"],
                "doc_title": row["doc_title"],
                "doc_category": row["doc_category"],
                "section_title": row["section_title"],
                "child_content": row["child_content"],
                "parent_content": row["parent_content"],
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["vector_rank"] = rank
        entry["vector_score"] = round(float(row["vector_score"]), 4)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, row in enumerate(bm25_rows, start=1):
        cid = int(row["child_id"])
        entry = fused_children.setdefault(
            cid,
            {
                "child_id": cid,
                "parent_id": int(row["parent_id"]),
                "doc_id": int(row["doc_id"]),
                "doc_code": row["doc_code"],
                "doc_title": row["doc_title"],
                "doc_category": row["doc_category"],
                "section_title": row["section_title"],
                "child_content": row["child_content"],
                "parent_content": row["parent_content"],
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_rank"] = rank
        entry["bm25_score"] = round(float(row["bm25_score"]), 4)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    if not fused_children:
        return []

    # Step 4: Sort by RRF score & collapse into unique Parent Chunks (preserving best-matching child snippet)
    sorted_children = sorted(fused_children.values(), key=lambda x: x["rrf_score"], reverse=True)
    parent_candidates: List[Dict[str, Any]] = []
    seen_parents = set()
    for item in sorted_children:
        pid = item["parent_id"]
        if pid in seen_parents:
            continue
        seen_parents.add(pid)
        parent_candidates.append(item)
        if len(parent_candidates) >= 8:
            break

    # Step 5: CrossEncoder Reranking on ORIGINAL user query (critical constraint preservation!)
    # Score both child_content and parent_content and blend (favoring crisp child precision + parent completeness)
    child_passages = [c["child_content"] for c in parent_candidates]
    parent_passages = [c["parent_content"][:850] for c in parent_candidates]
    child_scores = ml_engine.rerank(original_query, child_passages)
    parent_scores = ml_engine.rerank(original_query, parent_passages)

    for c, cs, ps in zip(parent_candidates, child_scores, parent_scores):
        c["rerank_score"] = round(max(cs, 0.55 * ps + 0.45 * cs), 4)

    parent_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    top_parents = parent_candidates[:rerank_top_k]

    citations: List[CitationItem] = []
    for idx, item in enumerate(top_parents, start=1):
        citations.append(
            CitationItem(
                citation_id=idx,
                doc_code=item["doc_code"],
                doc_title=item["doc_title"],
                doc_category=item["doc_category"],
                section_title=item["section_title"],
                parent_id=item["parent_id"],
                child_id=item["child_id"],
                child_snippet=item["child_content"],
                parent_content=item["parent_content"],
                vector_rank=item["vector_rank"],
                vector_score=item["vector_score"],
                bm25_rank=item["bm25_rank"],
                bm25_score=item["bm25_score"],
                rrf_score=round(float(item["rrf_score"]), 5),
                rerank_score=float(item["rerank_score"]),
            )
        )
    return citations
