"""Redis-backed per-model concurrency leases.

Ports the Redis semaphore in ``internal/models/limiter/limiter.go``. The source
is Tencent/WeKnora (Copyright (c) Tencent Holdings Limited. All rights
reserved.); see the repository LICENSE.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from threading import Event, Lock, Thread
import time
from uuid import uuid4

from redis import Redis

from rag_agentic.models.embedding_concurrency import (
    EmbeddingRuntimeStat,
    Release,
)


logger = logging.getLogger(__name__)
DEFAULT_LEASE_TTL = 30.0
DEFAULT_POLL_INTERVAL = 0.2
MODEL_SEMAPHORE_PREFIX = "weknora:modelsem:"


def _noop() -> None:
    return None


_NOOP: Release = _noop

_ACQUIRE_SCRIPT = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
local count = redis.call('ZCARD', KEYS[1])
if count < tonumber(ARGV[2]) then
    redis.call('ZADD', KEYS[1], ARGV[1] + ARGV[4], ARGV[3])
    redis.call('PEXPIRE', KEYS[1], ARGV[4] * 2)
    return 1
end
return 0
"""


@dataclass
class _TrackedSemaphore:
    limit: int = 0
    waiting: int = 0
    name: str = ""


class RedisRuntimeStatsError(RuntimeError):
    """A Redis stats error that preserves successful model rows."""

    def __init__(
        self, message: str, stats: list[EmbeddingRuntimeStat], cause: Exception
    ):
        self.stats = stats
        self.cause = cause
        super().__init__(message)


class RedisModelLimiter:
    """Distributed, lease-based model semaphore with fail-open behavior."""

    def __init__(
        self,
        client: Redis | None,
        *,
        lease_ttl: float = DEFAULT_LEASE_TTL,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
    ):
        if lease_ttl <= 0:
            raise ValueError("lease_ttl must be greater than 0")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be greater than 0")
        self._client = client
        self._lease_ttl = lease_ttl
        self._lease_ttl_ms = max(1, int(lease_ttl * 1000))
        self._poll_interval = poll_interval
        self._lock = Lock()
        self._tracked: dict[str, _TrackedSemaphore] = {}

    @staticmethod
    def redis_key(model_id: str) -> str:
        return MODEL_SEMAPHORE_PREFIX + model_id

    def acquire(
        self,
        key: str,
        limit: int,
        *,
        cancellation_event: Event | None = None,
    ) -> Release:
        if self._client is None or not key or limit <= 0:
            return _NOOP

        with self._lock:
            tracked = self._tracked.setdefault(key, _TrackedSemaphore())
            tracked.limit = limit
            tracked.waiting += 1

        redis_key = self.redis_key(key)
        token = str(uuid4())
        try:
            while True:
                if cancellation_event is not None and cancellation_event.is_set():
                    return _NOOP
                now_ms = int(time.time() * 1000)
                try:
                    admitted = int(
                        self._client.eval(
                            _ACQUIRE_SCRIPT,
                            1,
                            redis_key,
                            now_ms,
                            limit,
                            token,
                            self._lease_ttl_ms,
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "[ModelLimiter] acquire failed for key=%s; failing open: %s",
                        key,
                        exc,
                    )
                    return _NOOP

                if admitted == 1:
                    return self._hold(redis_key, token)
                if cancellation_event is not None:
                    if cancellation_event.wait(self._poll_interval):
                        return _NOOP
                else:
                    time.sleep(self._poll_interval)
        finally:
            with self._lock:
                tracked.waiting -= 1

    def runtime_stats(self) -> list[EmbeddingRuntimeStat]:
        with self._lock:
            tracked_snapshot = [
                (model_id, state.limit, state.waiting, state.name)
                for model_id, state in self._tracked.items()
            ]
        tracked_snapshot.sort(key=lambda item: item[0])
        if self._client is None:
            return []

        now_ms = int(time.time() * 1000)
        stats = []
        first_error = None
        for model_id, limit, waiting, name in tracked_snapshot:
            try:
                active = self._client.zcount(
                    self.redis_key(model_id), now_ms + 1, "+inf"
                )
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                continue
            stats.append(
                EmbeddingRuntimeStat(
                    model_id=model_id,
                    name=name,
                    active=int(active),
                    waiting=waiting,
                    limit=limit,
                )
            )
        if first_error is not None:
            raise RedisRuntimeStatsError(
                "failed to read one or more Redis model semaphore stats",
                stats,
                first_error,
            ) from first_error
        return stats

    def set_model_name(self, model_id: str, name: str) -> None:
        if not model_id or not name:
            return
        with self._lock:
            state = self._tracked.setdefault(model_id, _TrackedSemaphore())
            state.name = name

    def _hold(self, redis_key: str, token: str) -> Release:
        stop = Event()

        def heartbeat() -> None:
            interval = self._lease_ttl / 3
            while not stop.wait(interval):
                now_ms = int(time.time() * 1000)
                try:
                    # XX is essential: a late heartbeat must not recreate a
                    # lease that release has already removed.
                    self._client.zadd(
                        redis_key,
                        {token: now_ms + self._lease_ttl_ms},
                        xx=True,
                    )
                    self._client.pexpire(redis_key, self._lease_ttl_ms * 2)
                except Exception:
                    logger.debug("[ModelLimiter] heartbeat failed", exc_info=True)

        heartbeat_thread = Thread(
            target=heartbeat,
            name="model-limiter-heartbeat",
            daemon=True,
        )
        heartbeat_thread.start()
        released = False
        release_lock = Lock()

        def release() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            stop.set()
            try:
                self._client.zrem(redis_key, token)
            except Exception:
                logger.debug("[ModelLimiter] lease release failed", exc_info=True)

        return release
