from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.cache import redis_store
from app.config import RuntimeConfig, settings
from app.data.eval_datasets import EVAL_180, INTENT_135
from app.data.faq_102 import FAQ_102
from app.data.knowledge_docs import KNOWLEDGE_DOCUMENTS
from app.database import db
from app.eval.ragas_evaluator import (
    FAQ_ABLATION_CASES,
    RAGAS_AVAILABLE,
    RAGAS_VERSION,
    create_eval_run_record,
    execute_faq_ablation_job,
    execute_intent_135_job,
    execute_rag_eval_job,
)
from app.models.ml_engine import ml_engine
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConfigUpdateRequest,
    DocumentCreateRequest,
    EvalRunRequest,
    FaqCreateRequest,
)
from app.rag.chunker import extract_domain_slots, split_markdown_parent_child, tokenize_for_bm25
from app.rag.faq_engine import faq_engine
from app.rag.pipeline import run_rag_pipeline, stream_rag_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("foodrag")

bootstrap_state: Dict[str, Any] = {
    "phase": "initializing",
    "ready": False,
    "message": "正在初始化数据库连接与模型引擎...",
    "started_at": time.time(),
    "ready_at": None,
}


def _ingest_document_to_db(doc_code: str, title: str, category: str, source_file: str, content: str) -> Dict[str, Any]:
    """Run Markdown heading-aware Parent-Child chunking + BGE-M3 embedding + ParadeDB indexing."""
    parents = split_markdown_parent_child(
        content,
        parent_size=settings.parent_chunk_size,
        parent_overlap=settings.parent_chunk_overlap,
        child_size=settings.child_chunk_size,
        child_overlap=settings.child_chunk_overlap,
    )
    all_child_texts = [c.content for p in parents for c in p.children]
    all_child_vecs = ml_engine.encode_bge_m3(all_child_texts, batch_size=8) if all_child_texts else []

    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (doc_code, title, category, source_file, content, char_count, parent_count, child_count)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_code) DO UPDATE SET
                    title = EXCLUDED.title,
                    category = EXCLUDED.category,
                    content = EXCLUDED.content,
                    char_count = EXCLUDED.char_count,
                    parent_count = EXCLUDED.parent_count,
                    child_count = EXCLUDED.child_count
                RETURNING id;
                """,
                (
                    doc_code,
                    title,
                    category,
                    source_file,
                    content,
                    len(content),
                    len(parents),
                    len(all_child_texts),
                ),
            )
            doc_id = int(cur.fetchone()["id"])
            # Clean previous chunks if re-ingesting same doc_code
            cur.execute("DELETE FROM parent_chunks WHERE doc_id = %s;", (doc_id,))

            vec_cursor = 0
            for p in parents:
                cur.execute(
                    """
                    INSERT INTO parent_chunks (doc_id, section_title, chunk_index, content, char_count, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    RETURNING id;
                    """,
                    (
                        doc_id,
                        p.section_title,
                        p.chunk_index,
                        p.content,
                        p.char_count,
                        json.dumps({"doc_code": doc_code, "category": category}, ensure_ascii=False),
                    ),
                )
                parent_id = int(cur.fetchone()["id"])

                for c in p.children:
                    emb = all_child_vecs[vec_cursor]
                    vec_cursor += 1
                    cur.execute(
                        """
                        INSERT INTO child_chunks
                            (parent_id, doc_id, section_title, chunk_index, content, bm25_tokens, char_count, embedding, metadata)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb);
                        """,
                        (
                            parent_id,
                            doc_id,
                            c.section_title,
                            c.chunk_index,
                            c.content,
                            c.bm25_tokens,
                            c.char_count,
                            emb,
                            json.dumps({"doc_code": doc_code, "category": category}, ensure_ascii=False),
                        ),
                    )
        conn.commit()

    redis_store.invalidate_qa_cache()
    return {
        "id": doc_id,
        "doc_code": doc_code,
        "title": title,
        "category": category,
        "parent_count": len(parents),
        "child_count": len(all_child_texts),
        "char_count": len(content),
    }


def _reload_faq_index_from_db() -> None:
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, faq_code, category, question, answer, slots, embedding FROM faqs ORDER BY id ASC;")
            rows = list(cur.fetchall())
    faq_engine.build_index(rows)


def _seed_initial_data() -> None:
    stats = db.count_stats()

    # Seed 6 enterprise Markdown knowledge documents if empty
    if stats["documents"] == 0:
        bootstrap_state["phase"] = "indexing_kb"
        bootstrap_state["message"] = "正在切分 6 份企业 Markdown 知识库并写入 BGE-M3 向量与 ParadeDB BM25 索引..."
        for doc in KNOWLEDGE_DOCUMENTS:
            info = _ingest_document_to_db(
                doc_code=doc["doc_code"],
                title=doc["title"],
                category=doc["category"],
                source_file=doc["source_file"],
                content=doc["content"],
            )
            logger.info(
                "Indexed %s (%s): %d parents, %d children",
                info["doc_code"],
                info["title"],
                info["parent_count"],
                info["child_count"],
            )

    # Seed 102 high-frequency FAQs with BGE-Small embeddings if empty
    if stats["faqs"] == 0:
        bootstrap_state["phase"] = "indexing_faqs"
        bootstrap_state["message"] = "正在构建 102 条高频 FAQ 槽位索引与 BGE-Small 语义向量..."
        questions = [item["question"] for item in FAQ_102]
        vecs = ml_engine.encode_bge_small(questions, is_query=False, batch_size=32)
        with db.connection() as conn:
            with conn.cursor() as cur:
                for item, emb in zip(FAQ_102, vecs):
                    bm25_toks = " ".join(tokenize_for_bm25(item["question"]))
                    cur.execute(
                        """
                        INSERT INTO faqs (faq_code, category, question, answer, slots, bm25_tokens, embedding)
                        VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::vector)
                        ON CONFLICT (faq_code) DO NOTHING;
                        """,
                        (
                            item["faq_code"],
                            item["category"],
                            item["question"],
                            item["answer"],
                            json.dumps(item["slots"], ensure_ascii=False),
                            bm25_toks,
                            emb,
                        ),
                    )
            conn.commit()
        logger.info("Seeded %d FAQs into ParadeDB", len(FAQ_102))

    _reload_faq_index_from_db()


def _bootstrap_worker() -> None:
    try:
        bootstrap_state["phase"] = "loading_models"
        bootstrap_state["message"] = "正在加载 BGE-Small / BERT风控模型 / CrossEncoder / BGE-M3..."
        ml_engine.load_all()
        _seed_initial_data()
        bootstrap_state["phase"] = "ready"
        bootstrap_state["ready"] = True
        bootstrap_state["ready_at"] = time.time()
        bootstrap_state["message"] = "全链路 RAG 引擎与 4 组模型已就绪"
        logger.info("Bootstrap finished in %.1fs", bootstrap_state["ready_at"] - bootstrap_state["started_at"])
    except Exception as exc:
        bootstrap_state["phase"] = "error"
        bootstrap_state["ready"] = False
        bootstrap_state["message"] = f"初始化异常: {exc}"
        logger.exception("Bootstrap failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_pool()
    redis_store.connect()
    t = threading.Thread(target=_bootstrap_worker, daemon=True)
    t.start()
    yield
    db.close()


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_ready() -> None:
    if not bootstrap_state["ready"] or not ml_engine.ready:
        raise HTTPException(
            status_code=503,
            detail=f"系统模型仍在启动初始化中（当前阶段：{bootstrap_state['phase']} - {bootstrap_state['message']}），请稍后几秒重试。",
        )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "ready": bootstrap_state["ready"],
        "phase": bootstrap_state["phase"],
    }


@app.get("/api/system/status")
def system_status() -> Dict[str, Any]:
    cfg = redis_store.get_runtime_config()
    stats = db.count_stats()
    cache_stats = redis_store.get_cache_stats()
    return {
        "app_name": settings.app_name,
        "ready": bootstrap_state["ready"],
        "phase": bootstrap_state["phase"],
        "message": bootstrap_state["message"],
        "database": {
            "engine": "ParadeDB (PostgreSQL 16)",
            "pgvector_version": db.pgvector_version,
            "pg_search_version": db.pg_search_version,
            "bm25_mode": db.bm25_mode,
        },
        "redis": {
            "connected": redis_store.ping(),
            "cache_hits": cache_stats["hits"],
            "cache_misses": cache_stats["misses"],
            "cached_keys": cache_stats["keys"],
        },
        "models": ml_engine.status,
        "bert_eval_metrics": ml_engine.bert_eval_metrics,
        "ragas": {
            "available": RAGAS_AVAILABLE,
            "version": RAGAS_VERSION,
        },
        "llm": {
            "mode": "external_openai_compatible" if (cfg.llm_api_key and cfg.llm_api_base) else "local_grounded_synthesis",
            "model": cfg.llm_model if (cfg.llm_api_key and cfg.llm_api_base) else "本地证据溯源合成引擎（零幻觉保底）",
            "configured": bool(cfg.llm_api_key and cfg.llm_api_base),
        },
        "stats": stats,
        "chunking": {
            "parent_size": settings.parent_chunk_size,
            "child_size": settings.child_chunk_size,
            "rrf_k": settings.rrf_k,
        },
        "benchmarks": {
            "rag_eval_size": len(EVAL_180),
            "intent_eval_size": len(INTENT_135),
            "faq_ablation_size": len(FAQ_ABLATION_CASES),
        },
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    _require_ready()
    return run_rag_pipeline(
        query=req.query,
        session_id=req.session_id,
        use_cache=req.use_cache,
    )


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    _require_ready()
    return StreamingResponse(
        stream_rag_pipeline(
            query=req.query,
            session_id=req.session_id,
            use_cache=req.use_cache,
        ),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/chat/history")
def chat_history(session_id: str = "default", limit: int = 20) -> Dict[str, Any]:
    sql = """
    SELECT id, session_id, original_query, rewritten_query, decision, risk_blocked,
           faq_hit, confidence, cache_hit, latency_ms, answer, created_at
    FROM qa_logs
    WHERE session_id = %s
    ORDER BY id DESC
    LIMIT %s;
    """
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (session_id, limit))
            rows = list(cur.fetchall())
    return {
        "session_id": session_id,
        "redis_turns": redis_store.get_session_history(session_id),
        "logs": rows,
    }


@app.get("/api/documents")
def list_documents() -> Dict[str, Any]:
    sql = """
    SELECT id, doc_code, title, category, source_file, char_count, parent_count, child_count, created_at
    FROM documents
    ORDER BY id ASC;
    """
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = list(cur.fetchall())
    return {"documents": rows}


@app.get("/api/documents/{doc_id}/chunks")
def get_document_chunks(doc_id: int) -> Dict[str, Any]:
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, doc_code, title, category, content FROM documents WHERE id = %s;", (doc_id,))
            doc = cur.fetchone()
            if not doc:
                raise HTTPException(status_code=404, detail="文档不存在")

            cur.execute(
                "SELECT id, section_title, chunk_index, content, char_count FROM parent_chunks WHERE doc_id = %s ORDER BY chunk_index ASC;",
                (doc_id,),
            )
            parents = list(cur.fetchall())

            cur.execute(
                "SELECT id, parent_id, section_title, chunk_index, content, bm25_tokens, char_count FROM child_chunks WHERE doc_id = %s ORDER BY parent_id ASC, chunk_index ASC;",
                (doc_id,),
            )
            children = list(cur.fetchall())

    children_by_parent: Dict[int, List[Dict[str, Any]]] = {}
    for ch in children:
        children_by_parent.setdefault(int(ch["parent_id"]), []).append(ch)

    for p in parents:
        p["children"] = children_by_parent.get(int(p["id"]), [])

    return {"document": doc, "parents": parents}


@app.post("/api/documents")
def create_document(req: DocumentCreateRequest) -> Dict[str, Any]:
    _require_ready()
    code = req.doc_code or f"KB-{uuid.uuid4().hex[:6].upper()}"
    return _ingest_document_to_db(
        doc_code=code,
        title=req.title,
        category=req.category,
        source_file=f"{code.lower()}.md",
        content=req.content,
    )


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    category: str = Form(default="自定义上传"),
) -> Dict[str, Any]:
    _require_ready()
    raw = await file.read()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("gbk", errors="ignore")
    if len(content.strip()) < 20:
        raise HTTPException(status_code=400, detail="上传文档内容过短（至少 20 字）")
    fname = file.filename or "uploaded.md"
    doc_title = title.strip() if title and title.strip() else fname.rsplit(".", 1)[0]
    code = f"KB-{uuid.uuid4().hex[:6].upper()}"
    return _ingest_document_to_db(
        doc_code=code,
        title=doc_title,
        category=category,
        source_file=fname,
        content=content,
    )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int) -> Dict[str, Any]:
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s RETURNING doc_code;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="文档不存在")
        conn.commit()
    redis_store.invalidate_qa_cache()
    return {"deleted": True, "doc_code": row["doc_code"]}


@app.get("/api/faqs")
def list_faqs(category: Optional[str] = None, q: Optional[str] = None) -> Dict[str, Any]:
    sql = "SELECT id, faq_code, category, question, answer, slots FROM faqs WHERE 1=1"
    params: List[Any] = []
    if category and category != "全部":
        sql += " AND category = %s"
        params.append(category)
    if q and q.strip():
        sql += " AND (question ILIKE %s OR answer ILIKE %s OR faq_code ILIKE %s)"
        like = f"%{q.strip()}%"
        params.extend([like, like, like])
    sql += " ORDER BY id ASC;"

    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = list(cur.fetchall())
            cur.execute("SELECT category, COUNT(*) AS cnt FROM faqs GROUP BY category ORDER BY cnt DESC;")
            cats = list(cur.fetchall())
    return {"total": len(rows), "categories": cats, "faqs": rows}


@app.post("/api/faqs")
def create_faq(req: FaqCreateRequest) -> Dict[str, Any]:
    _require_ready()
    code = f"FAQ-U{uuid.uuid4().hex[:4].upper()}"
    slots = extract_domain_slots(req.question)
    bm25_toks = " ".join(tokenize_for_bm25(req.question))
    emb = ml_engine.encode_bge_small([req.question], is_query=False)[0]
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO faqs (faq_code, category, question, answer, slots, bm25_tokens, embedding)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::vector)
                RETURNING id, faq_code, category, question, answer, slots;
                """,
                (
                    code,
                    req.category,
                    req.question,
                    req.answer,
                    json.dumps(slots, ensure_ascii=False),
                    bm25_toks,
                    emb,
                ),
            )
            row = cur.fetchone()
        conn.commit()
    _reload_faq_index_from_db()
    redis_store.invalidate_qa_cache()
    return dict(row)


@app.delete("/api/faqs/{faq_id}")
def delete_faq(faq_id: int) -> Dict[str, Any]:
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM faqs WHERE id = %s RETURNING faq_code;", (faq_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="FAQ 不存在")
        conn.commit()
    _reload_faq_index_from_db()
    redis_store.invalidate_qa_cache()
    return {"deleted": True, "faq_code": row["faq_code"]}


@app.get("/api/eval/benchmark")
def get_benchmark_preview() -> Dict[str, Any]:
    by_policy: Dict[str, int] = {}
    by_cat: Dict[str, int] = {}
    for it in EVAL_180:
        by_policy[it["expected_policy"]] = by_policy.get(it["expected_policy"], 0) + 1
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + 1

    return {
        "rag_total": len(EVAL_180),
        "by_policy": by_policy,
        "by_category": by_cat,
        "sensitive_count": sum(1 for x in EVAL_180 if x.get("is_sensitive")),
        "intent_135_total": len(INTENT_135),
        "faq_ablation_total": len(FAQ_ABLATION_CASES),
        "sample_items": EVAL_180[:20],
    }


@app.post("/api/eval/run")
def start_eval_run(req: EvalRunRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    _require_ready()
    mode = req.mode
    if mode == "full":
        total = req.limit or len(EVAL_180)
        run_id = create_eval_run_record("full", total)
        background_tasks.add_task(execute_rag_eval_job, run_id, "full", req.limit)
    elif mode == "intent_135":
        total = len(INTENT_135)
        run_id = create_eval_run_record("intent_135", total)
        background_tasks.add_task(execute_intent_135_job, run_id)
    elif mode == "faq_ablation":
        total = len(FAQ_ABLATION_CASES)
        run_id = create_eval_run_record("faq_ablation", total)
        background_tasks.add_task(execute_faq_ablation_job, run_id)
    else:
        total = req.limit or 36
        run_id = create_eval_run_record("quick", total)
        background_tasks.add_task(execute_rag_eval_job, run_id, "quick", total)

    return {"run_id": run_id, "mode": mode, "total_items": total, "status": "running"}


@app.get("/api/eval/runs")
def list_eval_runs(limit: int = 15) -> Dict[str, Any]:
    sql = """
    SELECT id, run_type, status, total_items, completed_items, summary, created_at, completed_at
    FROM eval_runs
    ORDER BY id DESC
    LIMIT %s;
    """
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (limit,))
            rows = list(cur.fetchall())
    for r in rows:
        if r["status"] == "running":
            prog = redis_store.get_eval_progress(int(r["id"]))
            if prog:
                r["completed_items"] = prog.get("completed", r["completed_items"])
    return {"runs": rows}


@app.get("/api/eval/runs/{run_id}")
def get_eval_run(run_id: int) -> Dict[str, Any]:
    sql = """
    SELECT id, run_type, status, total_items, completed_items, summary, details, created_at, completed_at
    FROM eval_runs
    WHERE id = %s;
    """
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (run_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="评测记录不存在")
    if row["status"] == "running":
        prog = redis_store.get_eval_progress(run_id)
        if prog:
            row["completed_items"] = prog.get("completed", row["completed_items"])
    return dict(row)


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    cfg = redis_store.get_runtime_config()
    data = cfg.model_dump()
    # Mask API key when returning to UI
    if data.get("llm_api_key"):
        key = data["llm_api_key"]
        data["llm_api_key_masked"] = f"{key[:4]}****{key[-4:]}" if len(key) > 8 else "****"
        data["has_llm_api_key"] = True
        data["llm_api_key"] = ""
    else:
        data["llm_api_key_masked"] = ""
        data["has_llm_api_key"] = False
    return data


@app.put("/api/config")
def update_config(req: ConfigUpdateRequest) -> Dict[str, Any]:
    current = redis_store.get_runtime_config().model_dump()
    patch = req.model_dump(exclude_none=True)
    # Keep existing key if empty string isn't explicitly intended to clear
    if "llm_api_key" in patch and patch["llm_api_key"] == "__KEEP__":
        patch.pop("llm_api_key")
    updated = RuntimeConfig(**{**current, **patch})
    redis_store.save_runtime_config(updated)
    return get_config()


@app.post("/api/cache/clear")
def clear_cache() -> Dict[str, Any]:
    removed = redis_store.invalidate_qa_cache()
    return {"cleared_keys": removed}
