import hashlib
import json
import re
import time
from typing import Any, Dict, Optional, Sequence

class FAQCacheService:
    """
    Local in-memory cache for repeated FAQ queries.
    Saves LLM tokens and delivers sub-50ms latency.
    """
    HISTORY_WINDOW = 6

    def __init__(self, max_size: int = 500, ttl_seconds: int = 3600 * 24):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def normalize_key(query: str) -> str:
        # Lowercase, strip punctuation and extra spaces
        q = query.lower().strip()
        q = re.sub(r'[^\w\s]', '', q)
        return re.sub(r'\s+', ' ', q)

    @classmethod
    def build_key(cls, query: str, history: Optional[Sequence[Any]] = None) -> str:
        normalized_query = cls.normalize_key(query)
        if not history:
            return normalized_query

        normalized_history = []
        for msg in history[-cls.HISTORY_WINDOW:]:
            if isinstance(msg, dict):
                role = str(msg.get("role", "")).strip().lower()
                content = str(msg.get("content", ""))
            else:
                role = str(getattr(msg, "role", "")).strip().lower()
                content = str(getattr(msg, "content", ""))
            normalized_history.append([role, cls.normalize_key(content)])

        digest = hashlib.sha256(
            json.dumps(normalized_history, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return f"{normalized_query}::ctx:{digest}"

    def get(self, query: str, history: Optional[Sequence[Any]] = None) -> Optional[Dict[str, Any]]:
        key = self.build_key(query, history)
        entry = self._cache.get(key)
        if not entry:
            return None

        # Check TTL
        if time.time() - entry["timestamp"] > self.ttl_seconds:
            del self._cache[key]
            return None

        return entry["data"]

    def set(self, query: str, data: Dict[str, Any], history: Optional[Sequence[Any]] = None) -> None:
        key = self.build_key(query, history)
        # Simple FIFO eviction if capacity exceeded
        # ponytail: in-memory dict eviction; upgrade to Redis if multiple workers
        if len(self._cache) >= self.max_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[key] = {
            "timestamp": time.time(),
            "data": data
        }

    def clear(self) -> None:
        self._cache.clear()

# Singleton instance
faq_cache = FAQCacheService()
