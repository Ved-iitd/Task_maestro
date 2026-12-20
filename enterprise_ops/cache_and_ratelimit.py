"""
Production AI API Shields (`enterprise_ops/cache_and_ratelimit.py`):
  1. RBAC-Scoped TTL Cache: Cache key includes `(user_role, normalized_query)` so
     privileged HR answers can NEVER leak to Sales via cache hits!
  2. Sliding-Window Rate Limiter: Caps requests per `user_id` within `window_sec`
     and returns HTTP `429 Too Many Requests` before traffic spikes burn LLM credits.
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel


class RoleScopedTTLCache:
    """In-memory TTL cache partitioned strictly by `user_role`."""

    def __init__(self, ttl_seconds: float = 60.0) -> None:
        self.ttl = ttl_seconds
        self._store: dict[str, tuple[float, Any]] = {}

    @staticmethod
    def _make_key(user_role: str, query: str) -> str:
        normalized = " ".join(query.strip().lower().split())
        raw = f"{user_role.lower()}::{normalized}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, user_role: str, query: str) -> Any | None:
        key = self._make_key(user_role, query)
        entry = self._store.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, user_role: str, query: str, value: Any) -> None:
        key = self._make_key(user_role, query)
        self._store[key] = (time.monotonic() + self.ttl, value)


class SlidingWindowRateLimiter:
    """Per-user sliding-window rate limiter returning 429 when limit is exceeded."""

    def __init__(self, max_requests: int = 3, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, user_id: str) -> None:
        now = time.monotonic()
        q = self._hits[user_id]
        while q and (now - q[0]) > self.window:
            q.popleft()

        if len(q) >= self.max_requests:
            retry_after = max(1, int(self.window - (now - q[0])))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded ({self.max_requests} reqs / {int(self.window)}s).",
                headers={"Retry-After": str(retry_after)},
            )
        q.append(now)


class AskRequest(BaseModel):
    user_id: str
    user_role: str
    question: str


def create_shielded_app(max_requests: int = 3, ttl_seconds: float = 60.0) -> FastAPI:
    app = FastAPI(title="Shielded AI API (Cache + Rate Limit)")
    cache = RoleScopedTTLCache(ttl_seconds=ttl_seconds)
    limiter = SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=60.0)

    def enforce_rate_limit(req: AskRequest) -> AskRequest:
        limiter.check(req.user_id)
        return req

    @app.post("/ask")
    def ask(req: AskRequest = Depends(enforce_rate_limit)):
        cached = cache.get(req.user_role, req.question)
        if cached is not None:
            return {"cache_hit": True, "role": req.user_role, "answer": cached}

        # Simulate expensive LLM + RAG work
        time.sleep(0.08)
        if req.user_role.lower() == "hr":
            ans = "HR Confidential: VP of Sales base salary is ₹68,00,000/yr."
        else:
            ans = "Access denied: no HR documents available for role 'sales'."

        cache.set(req.user_role, req.question, ans)
        return {"cache_hit": False, "role": req.user_role, "answer": ans}

    return app
