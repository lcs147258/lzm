from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings

logger = logging.getLogger(__name__)


class ParadeDatabase:
    """PostgreSQL + ParadeDB (pg_search BM25) + pgvector unified database layer."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.pool: Optional[ConnectionPool] = None
        self.pgvector_version: str = "unknown"
        self.pg_search_version: str = "unknown"
        self.bm25_mode: str = "paradedb_disjunction"  # verified on init

    def _configure_conn(self, conn: psycopg.Connection) -> None:
        try:
            register_vector(conn)
        except Exception:
            # Extension may not exist on the very first bootstrap connection
            pass

    def init_pool(self) -> None:
        # First ensure extensions exist before registering pgvector on pooled connections
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute("CREATE EXTENSION IF NOT EXISTS pg_search;")
                cur.execute(
                    "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_search');"
                )
                for extname, extver in cur.fetchall():
                    if extname == "vector":
                        self.pgvector_version = extver
                    elif extname == "pg_search":
                        self.pg_search_version = extver

        self.pool = ConnectionPool(
            conninfo=self.dsn,
            min_size=2,
            max_size=12,
            configure=self._configure_conn,
            kwargs={"row_factory": dict_row},
        )
        self.init_schema()
        self._detect_bm25_mode()
        logger.info(
            "ParadeDB initialized: pgvector=%s, pg_search=%s, bm25_mode=%s",
            self.pgvector_version,
            self.pg_search_version,
            self.bm25_mode,
        )

    def close(self) -> None:
        if self.pool:
            self.pool.close()

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        assert self.pool is not None, "Database pool not initialized"
        with self.pool.connection() as conn:
            yield conn

    def init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS documents (
            id SERIAL PRIMARY KEY,
            doc_code TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            source_file TEXT NOT NULL,
            content TEXT NOT NULL,
            char_count INT NOT NULL DEFAULT 0,
            parent_count INT NOT NULL DEFAULT 0,
            child_count INT NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS parent_chunks (
            id SERIAL PRIMARY KEY,
            doc_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            section_title TEXT NOT NULL,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            char_count INT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb
        );

        CREATE TABLE IF NOT EXISTS child_chunks (
            id SERIAL PRIMARY KEY,
            parent_id INT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
            doc_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            section_title TEXT NOT NULL,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            bm25_tokens TEXT NOT NULL,
            char_count INT NOT NULL,
            embedding vector(1024),
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb
        );

        CREATE TABLE IF NOT EXISTS faqs (
            id SERIAL PRIMARY KEY,
            faq_code TEXT UNIQUE NOT NULL,
            category TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            slots JSONB NOT NULL DEFAULT '{}'::jsonb,
            bm25_tokens TEXT NOT NULL,
            embedding vector(512)
        );

        CREATE TABLE IF NOT EXISTS qa_logs (
            id SERIAL PRIMARY KEY,
            session_id TEXT NOT NULL,
            original_query TEXT NOT NULL,
            rewritten_query TEXT NOT NULL,
            decision TEXT NOT NULL,
            risk_blocked BOOLEAN NOT NULL DEFAULT FALSE,
            faq_hit BOOLEAN NOT NULL DEFAULT FALSE,
            confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
            latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            answer TEXT NOT NULL,
            trace JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS eval_runs (
            id SERIAL PRIMARY KEY,
            run_type TEXT NOT NULL,
            status TEXT NOT NULL,
            total_items INT NOT NULL DEFAULT 0,
            completed_items INT NOT NULL DEFAULT 0,
            summary JSONB NOT NULL DEFAULT '{}'::jsonb,
            details JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            completed_at TIMESTAMPTZ
        );

        CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_id ON parent_chunks(doc_id);
        CREATE INDEX IF NOT EXISTS idx_child_chunks_parent_id ON child_chunks(parent_id);
        CREATE INDEX IF NOT EXISTS idx_child_chunks_doc_id ON child_chunks(doc_id);
        CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding_hnsw
            ON child_chunks USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX IF NOT EXISTS idx_faqs_embedding_hnsw
            ON faqs USING hnsw (embedding vector_cosine_ops);
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

        # Create ParadeDB pg_search BM25 index on child_chunks
        with self.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_child_chunks_bm25
                        ON child_chunks
                        USING bm25 (id, bm25_tokens, section_title)
                        WITH (key_field='id');
                        """
                    )
                conn.commit()
            except Exception as exc:
                conn.rollback()
                logger.warning("ParadeDB BM25 index creation notice: %s", exc)

    def _detect_bm25_mode(self) -> None:
        """Probe exact ParadeDB pg_search BM25 query syntax supported by this container version."""
        candidates = [
            (
                "paradedb_disjunction",
                "SELECT id, paradedb.score(id) AS s FROM child_chunks WHERE bm25_tokens ||| %s LIMIT 1",
                "测试 熟食",
            ),
            (
                "paradedb_parse",
                "SELECT id, paradedb.score(id) AS s FROM child_chunks WHERE bm25_tokens @@@ paradedb.parse(%s) LIMIT 1",
                "测试 OR 熟食",
            ),
            (
                "paradedb_at",
                "SELECT id, paradedb.score(id) AS s FROM child_chunks WHERE bm25_tokens @@@ %s LIMIT 1",
                "测试 OR 熟食",
            ),
        ]
        for mode, sql, param in candidates:
            with self.connection() as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute(sql, (param,))
                        cur.fetchall()
                    self.bm25_mode = mode
                    return
                except Exception as exc:
                    conn.rollback()
                    logger.info("BM25 probe %s skipped: %s", mode, exc)
        self.bm25_mode = "pg_tsvector_fallback"

    @staticmethod
    def _sanitize_tokens(tokens: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for t in tokens:
            t2 = re.sub(r"[^\w\u4e00-\u9fff]+", "", t).strip()
            if t2 and len(t2) >= 1 and t2 not in seen:
                seen.add(t2)
                cleaned.append(t2)
        return cleaned[:24]

    def search_vector(self, query_embedding: List[float], top_k: int = 12) -> List[Dict[str, Any]]:
        sql = """
        SELECT
            c.id AS child_id,
            c.parent_id,
            c.doc_id,
            d.doc_code,
            d.title AS doc_title,
            d.category AS doc_category,
            c.section_title,
            c.content AS child_content,
            p.content AS parent_content,
            1 - (c.embedding <=> %s::vector) AS vector_score
        FROM child_chunks c
        JOIN parent_chunks p ON p.id = c.parent_id
        JOIN documents d ON d.id = c.doc_id
        WHERE c.embedding IS NOT NULL
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s;
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (query_embedding, query_embedding, top_k))
                return list(cur.fetchall())

    def search_bm25(self, tokens: List[str], top_k: int = 12) -> List[Dict[str, Any]]:
        clean = self._sanitize_tokens(tokens)
        if not clean:
            return []

        if self.bm25_mode == "paradedb_disjunction":
            q = " ".join(clean)
            sql = """
            SELECT
                c.id AS child_id,
                c.parent_id,
                c.doc_id,
                d.doc_code,
                d.title AS doc_title,
                d.category AS doc_category,
                c.section_title,
                c.content AS child_content,
                p.content AS parent_content,
                paradedb.score(c.id) AS bm25_score
            FROM child_chunks c
            JOIN parent_chunks p ON p.id = c.parent_id
            JOIN documents d ON d.id = c.doc_id
            WHERE c.bm25_tokens ||| %s
            ORDER BY bm25_score DESC
            LIMIT %s;
            """
        elif self.bm25_mode == "paradedb_parse":
            q = " OR ".join(clean)
            sql = """
            SELECT
                c.id AS child_id,
                c.parent_id,
                c.doc_id,
                d.doc_code,
                d.title AS doc_title,
                d.category AS doc_category,
                c.section_title,
                c.content AS child_content,
                p.content AS parent_content,
                paradedb.score(c.id) AS bm25_score
            FROM child_chunks c
            JOIN parent_chunks p ON p.id = c.parent_id
            JOIN documents d ON d.id = c.doc_id
            WHERE c.bm25_tokens @@@ paradedb.parse(%s)
            ORDER BY bm25_score DESC
            LIMIT %s;
            """
        elif self.bm25_mode == "paradedb_at":
            q = " OR ".join(clean)
            sql = """
            SELECT
                c.id AS child_id,
                c.parent_id,
                c.doc_id,
                d.doc_code,
                d.title AS doc_title,
                d.category AS doc_category,
                c.section_title,
                c.content AS child_content,
                p.content AS parent_content,
                paradedb.score(c.id) AS bm25_score
            FROM child_chunks c
            JOIN parent_chunks p ON p.id = c.parent_id
            JOIN documents d ON d.id = c.doc_id
            WHERE c.bm25_tokens @@@ %s
            ORDER BY bm25_score DESC
            LIMIT %s;
            """
        else:
            q = " | ".join(clean)
            sql = """
            SELECT
                c.id AS child_id,
                c.parent_id,
                c.doc_id,
                d.doc_code,
                d.title AS doc_title,
                d.category AS doc_category,
                c.section_title,
                c.content AS child_content,
                p.content AS parent_content,
                ts_rank_cd(to_tsvector('simple', c.bm25_tokens), to_tsquery('simple', %s)) AS bm25_score
            FROM child_chunks c
            JOIN parent_chunks p ON p.id = c.parent_id
            JOIN documents d ON d.id = c.doc_id
            WHERE to_tsvector('simple', c.bm25_tokens) @@ to_tsquery('simple', %s)
            ORDER BY bm25_score DESC
            LIMIT %s;
            """
            with self.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (q, q, top_k))
                    return list(cur.fetchall())

        with self.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, (q, top_k))
                    return list(cur.fetchall())
            except Exception as exc:
                conn.rollback()
                logger.warning("ParadeDB BM25 query failed (%s), retrying simple token search", exc)
                return []

    def count_stats(self) -> Dict[str, int]:
        sql = """
        SELECT
            (SELECT COUNT(*) FROM documents) AS documents,
            (SELECT COUNT(*) FROM parent_chunks) AS parent_chunks,
            (SELECT COUNT(*) FROM child_chunks) AS child_chunks,
            (SELECT COUNT(*) FROM faqs) AS faqs,
            (SELECT COUNT(*) FROM qa_logs) AS qa_logs,
            (SELECT COUNT(*) FROM eval_runs) AS eval_runs;
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone()
                return {k: int(v) for k, v in row.items()}

    def log_qa(
        self,
        session_id: str,
        original_query: str,
        rewritten_query: str,
        decision: str,
        risk_blocked: bool,
        faq_hit: bool,
        confidence: float,
        cache_hit: bool,
        latency_ms: float,
        answer: str,
        trace: Dict[str, Any],
    ) -> int:
        sql = """
        INSERT INTO qa_logs
            (session_id, original_query, rewritten_query, decision, risk_blocked,
             faq_hit, confidence, cache_hit, latency_ms, answer, trace)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
        RETURNING id;
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        session_id,
                        original_query,
                        rewritten_query,
                        decision,
                        risk_blocked,
                        faq_hit,
                        confidence,
                        cache_hit,
                        latency_ms,
                        answer,
                        json.dumps(trace, ensure_ascii=False),
                    ),
                )
                row = cur.fetchone()
            conn.commit()
            return int(row["id"])


db = ParadeDatabase(settings.database_url)
