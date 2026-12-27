"""Redis-backed challenge store, rate limiter, and account lockouts.

Falls back to an in-memory store ONLY when `allow_memory_fallback=True` (dev/tests).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


class EphemeralStore:
    """Async key-value/counter store backed by Redis with optional in-memory fallback."""

    def __init__(self, redis_url: str, *, allow_memory_fallback: bool = True) -> None:
        self._redis_url = redis_url
        self._allow_memory_fallback = allow_memory_fallback
        self._redis: Redis | None = None
        self._redis_failed = False
        self._mem_kv: dict[str, tuple[str, float]] = {}
        self._mem_counts: dict[str, tuple[int, float]] = {}

    async def _client(self) -> Redis | None:
        if self._redis is not None:
            return self._redis
        if self._redis_failed:
            return None
        if not self._redis_url or not self._redis_url.strip():
            if not self._allow_memory_fallback:
                raise RuntimeError("REDIS_URL is required when memory fallback is disabled")
            logger.warning("REDIS_URL not configured; using in-memory store")
            self._redis_failed = True
            return None
        try:
            client = Redis.from_url(
                self._redis_url, decode_responses=True, socket_connect_timeout=1.5
            )
            await client.ping()
            self._redis = client
            return client
        except (RedisError, OSError, ValueError) as exc:
            if not self._allow_memory_fallback:
                raise RuntimeError("Redis unavailable and memory fallback disabled") from exc
            logger.warning(
                "Redis unavailable; using in-memory store",
                extra={"fields": {"error": str(exc)}},
            )
            self._redis_failed = True
            return None

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    def _prune_mem(self) -> None:
        now = time.monotonic()
        for k in [k for k, (_, exp) in self._mem_kv.items() if exp <= now]:
            self._mem_kv.pop(k, None)
        for k in [k for k, (_, exp) in self._mem_counts.items() if exp <= now]:
            self._mem_counts.pop(k, None)

    async def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int) -> None:
        raw = json.dumps(value)
        client = await self._client()
        if client is not None:
            await client.set(key, raw, ex=ttl_seconds)
            return
        self._prune_mem()
        self._mem_kv[key] = (raw, time.monotonic() + ttl_seconds)

    async def pop_json(self, key: str) -> dict[str, Any] | None:
        """Atomically fetch and delete a one-time value (prevents replay attacks)."""
        client = await self._client()
        if client is not None:
            raw = await client.getdel(key)
            if not raw:
                return None
            parsed: dict[str, Any] = json.loads(raw)
            return parsed
        self._prune_mem()
        entry = self._mem_kv.pop(key, None)
        if entry is None:
            return None
        raw, exp = entry
        if exp <= time.monotonic():
            return None
        mem_parsed: dict[str, Any] = json.loads(raw)
        return mem_parsed

    async def incr_with_ttl(self, key: str, ttl_seconds: int) -> int:
        client = await self._client()
        if client is not None:
            count = int(await client.incr(key))
            if count == 1:
                await client.expire(key, ttl_seconds)
            return count
        self._prune_mem()
        now = time.monotonic()
        current, exp = self._mem_counts.get(key, (0, now + ttl_seconds))
        if exp <= now:
            current = 0
            exp = now + ttl_seconds
        current += 1
        self._mem_counts[key] = (current, exp)
        return current

    async def get_int(self, key: str) -> int:
        client = await self._client()
        if client is not None:
            val = await client.get(key)
            return int(val) if val is not None else 0
        self._prune_mem()
        entry = self._mem_counts.get(key)
        if entry is None or entry[1] <= time.monotonic():
            return 0
        return entry[0]

    async def delete(self, key: str) -> None:
        client = await self._client()
        if client is not None:
            await client.delete(key)
            return
        self._mem_kv.pop(key, None)
        self._mem_counts.pop(key, None)

    async def check_rate_limit(
        self, key: str, *, limit: int, window_seconds: int
    ) -> tuple[bool, int]:
        """Return (allowed, current_count)."""
        count = await self.incr_with_ttl(f"rl:{key}", window_seconds)
        return count <= limit, count

    async def is_locked(self, subject: str) -> bool:
        return (await self.get_int(f"lock:{subject}")) > 0

    async def record_failure(
        self,
        subject: str,
        *,
        threshold: int,
        window_seconds: int,
        lockout_seconds: int,
    ) -> tuple[int, bool]:
        """Increment failure counter and lock subject when threshold is reached."""
        fails = await self.incr_with_ttl(f"fail:{subject}", window_seconds)
        locked = False
        if fails >= threshold:
            await self.incr_with_ttl(f"lock:{subject}", lockout_seconds)
            locked = True
        return fails, locked

    async def clear_failures(self, subject: str) -> None:
        await self.delete(f"fail:{subject}")
        await self.delete(f"lock:{subject}")

    async def ping(self) -> str:
        client = await self._client()
        if client is not None:
            await client.ping()
            return "redis"
        return "memory"
