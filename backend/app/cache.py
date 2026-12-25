from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

import redis

from app.config import RuntimeConfig, settings

logger = logging.getLogger(__name__)

RUNTIME_CONFIG_KEY = "foodrag:runtime_config"
CACHE_STATS_KEY = "foodrag:cache_stats"


class RedisStore:
    def __init__(self, url: str) -> None:
        self.url = url
        self.client: Optional[redis.Redis] = None
        self.connected: bool = False

    def connect(self) -> None:
        try:
            self.client = redis.Redis.from_url(
                self.url,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
            self.client.ping()
            self.connected = True
            logger.info("Redis connected at %s", self.url)
        except Exception as exc:
            self.connected = False
            logger.warning("Redis connection failed: %s", exc)

    def ping(self) -> bool:
        if not self.client:
            return False
        try:
            self.connected = bool(self.client.ping())
            return self.connected
        except Exception:
            self.connected = False
            return False

    @staticmethod
    def _query_key(query: str, cfg: RuntimeConfig) -> str:
        sig = (
            f"{query.strip().lower()}|"
            f"{cfg.high_confidence_threshold:.2f}|{cfg.conservative_threshold:.2f}|"
            f"{cfg.faq_semantic_threshold:.2f}|{cfg.risk_bert_threshold:.2f}|"
            f"{int(cfg.enable_query_rewrite)}|{int(cfg.enable_faq_fastpath)}|{int(cfg.enable_risk_guard)}|"
            f"{bool(cfg.llm_api_key)}|{cfg.llm_model}"
        )
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
        return f"foodrag:qa_cache:{digest}"

    def get_cached_answer(self, query: str, cfg: RuntimeConfig) -> Optional[Dict[str, Any]]:
        if not self.connected or not self.client or not cfg.enable_redis_cache:
            return None
        try:
            raw = self.client.get(self._query_key(query, cfg))
            if raw:
                self.client.hincrby(CACHE_STATS_KEY, "hits", 1)
                return json.loads(raw)
            self.client.hincrby(CACHE_STATS_KEY, "misses", 1)
            return None
        except Exception:
            return None

    def set_cached_answer(self, query: str, cfg: RuntimeConfig, payload: Dict[str, Any]) -> None:
        if not self.connected or not self.client or not cfg.enable_redis_cache:
            return
        try:
            self.client.setex(
                self._query_key(query, cfg),
                settings.cache_ttl_seconds,
                json.dumps(payload, ensure_ascii=False),
            )
        except Exception:
            pass

    def invalidate_qa_cache(self) -> int:
        if not self.connected or not self.client:
            return 0
        try:
            keys = list(self.client.scan_iter("foodrag:qa_cache:*"))
            if keys:
                return int(self.client.delete(*keys))
        except Exception:
            pass
        return 0

    def append_session_turn(self, session_id: str, role: str, content: str, meta: Optional[Dict[str, Any]] = None) -> None:
        if not self.connected or not self.client:
            return
        try:
            key = f"foodrag:session:{session_id}"
            item = json.dumps({"role": role, "content": content, "meta": meta or {}}, ensure_ascii=False)
            self.client.rpush(key, item)
            self.client.ltrim(key, -20, -1)
            self.client.expire(key, 86400)
        except Exception:
            pass

    def get_session_history(self, session_id: str) -> List[Dict[str, Any]]:
        if not self.connected or not self.client:
            return []
        try:
            items = self.client.lrange(f"foodrag:session:{session_id}", 0, -1)
            return [json.loads(x) for x in items]
        except Exception:
            return []

    def get_runtime_config(self) -> RuntimeConfig:
        default = RuntimeConfig(
            llm_api_base=settings.llm_api_base,
            llm_api_key=settings.llm_api_key,
            llm_model=settings.llm_model,
            high_confidence_threshold=settings.high_confidence_threshold,
            conservative_threshold=settings.conservative_threshold,
            faq_semantic_threshold=settings.faq_semantic_threshold,
            faq_bm25_threshold=settings.faq_bm25_threshold,
            risk_bert_threshold=settings.risk_bert_threshold,
        )
        if not self.connected or not self.client:
            return default
        try:
            raw = self.client.get(RUNTIME_CONFIG_KEY)
            if not raw:
                return default
            data = json.loads(raw)
            return RuntimeConfig(**{**default.model_dump(), **data})
        except Exception:
            return default

    def save_runtime_config(self, cfg: RuntimeConfig) -> RuntimeConfig:
        if self.connected and self.client:
            try:
                self.client.set(RUNTIME_CONFIG_KEY, cfg.model_dump_json())
                self.invalidate_qa_cache()
            except Exception:
                pass
        return cfg

    def get_cache_stats(self) -> Dict[str, int]:
        if not self.connected or not self.client:
            return {"hits": 0, "misses": 0, "keys": 0}
        try:
            raw = self.client.hgetall(CACHE_STATS_KEY)
            keys = sum(1 for _ in self.client.scan_iter("foodrag:qa_cache:*"))
            return {
                "hits": int(raw.get("hits", 0)),
                "misses": int(raw.get("misses", 0)),
                "keys": keys,
            }
        except Exception:
            return {"hits": 0, "misses": 0, "keys": 0}

    def set_eval_progress(self, run_id: int, payload: Dict[str, Any]) -> None:
        if not self.connected or not self.client:
            return
        try:
            self.client.setex(f"foodrag:eval_progress:{run_id}", 3600, json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass

    def get_eval_progress(self, run_id: int) -> Optional[Dict[str, Any]]:
        if not self.connected or not self.client:
            return None
        try:
            raw = self.client.get(f"foodrag:eval_progress:{run_id}")
            return json.loads(raw) if raw else None
        except Exception:
            return None


redis_store = RedisStore(settings.redis_url)
