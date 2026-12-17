"""Per-model concurrency gates for embedding provider calls.

The wrapper is adapted from ``internal/models/embedding/concurrency_wrapper.go``
and the process governor/local limiter from ``internal/models/limiter``. The Go
source is Tencent/WeKnora (Copyright (c) Tencent Holdings Limited. All rights
reserved.); see the repository LICENSE.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
import re
from threading import Condition, Event, Lock
from typing import Callable, Iterator, Mapping, Protocol


Release = Callable[[], None]
_background_task: ContextVar[bool] = ContextVar(
    "rag_agentic_background_task", default=False
)


def _noop() -> None:
    return None


_NOOP: Release = _noop


@dataclass(frozen=True)
class EmbeddingRuntimeStat:
    model_id: str
    name: str
    active: int
    waiting: int
    limit: int


@dataclass
class _Semaphore:
    condition: Condition
    limit: int
    name: str = ""
    active: int = 0
    waiting: int = 0


class ModelConcurrencyLimiter(Protocol):
    def acquire(
        self, key: str, limit: int, *, cancellation_event: Event | None = None
    ) -> Release: ...


class LocalModelLimiter:
    """An in-process, per-model semaphore for single-instance deployments."""

    def __init__(self):
        self._lock = Lock()
        self._semaphores: dict[str, _Semaphore] = {}
        self._model_names: dict[str, str] = {}

    def acquire(
        self, key: str, limit: int, *, cancellation_event: Event | None = None
    ) -> Release:
        if not key or limit <= 0:
            return _NOOP

        with self._lock:
            semaphore = self._semaphores.get(key)
            if semaphore is None:
                semaphore = _Semaphore(
                    condition=Condition(self._lock),
                    limit=limit,
                    name=self._model_names.get(key, ""),
                )
                self._semaphores[key] = semaphore
            elif semaphore.limit != limit:
                semaphore.limit = limit
                semaphore.condition.notify_all()
            semaphore.waiting += 1

        try:
            with semaphore.condition:
                while True:
                    if cancellation_event is not None and cancellation_event.is_set():
                        return _NOOP
                    if semaphore.active < semaphore.limit:
                        semaphore.active += 1
                        return self._release_once(semaphore)
                    semaphore.condition.wait(
                        timeout=0.05 if cancellation_event is not None else None
                    )
        finally:
            with semaphore.condition:
                semaphore.waiting -= 1
                semaphore.condition.notify_all()

    @staticmethod
    def _release_once(semaphore: _Semaphore) -> Release:
        released = False
        release_lock = Lock()

        def release() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            with semaphore.condition:
                semaphore.active -= 1
                semaphore.condition.notify_all()

        return release

    def set_model_name(self, model_id: str, name: str) -> None:
        if not model_id or not name:
            return
        with self._lock:
            self._model_names[model_id] = name
            semaphore = self._semaphores.get(model_id)
            if semaphore is not None:
                semaphore.name = name

    def runtime_stats(self) -> list[EmbeddingRuntimeStat]:
        with self._lock:
            return [
                EmbeddingRuntimeStat(
                    model_id=model_id,
                    name=semaphore.name,
                    active=semaphore.active,
                    waiting=semaphore.waiting,
                    limit=semaphore.limit,
                )
                for model_id, semaphore in sorted(self._semaphores.items())
            ]


_governor_lock = Lock()
_governor: ModelConcurrencyLimiter | None = None
_global_limit = 0
DEFAULT_MODEL_MAX_CONCURRENCY = 32


def configure_governor(
    limiter: ModelConcurrencyLimiter | None, default_limit: int
) -> None:
    """Install the process-wide limiter and fallback limit."""
    global _governor, _global_limit
    with _governor_lock:
        _governor = limiter
        _global_limit = default_limit


def set_global_limit(limit: int) -> None:
    """Retune the fallback limit without replacing the configured limiter."""
    global _global_limit
    with _governor_lock:
        _global_limit = limit


def initialize_model_governor(
    *,
    redis_client=None,
    single_process: bool = False,
    settings_get_int: Callable[[str, str, int], int] | None = None,
    environ: Mapping[str, str] | None = None,
):
    """Install Redis governance or a local semaphore for Lite mode.

    ``settings_get_int`` is the system-settings resolver and owns DB > env >
    default precedence, matching the Go setting service contract.
    """
    if settings_get_int is not None:
        default_limit = settings_get_int(
            "model.max_concurrency",
            "WEKNORA_MODEL_MAX_CONCURRENCY",
            DEFAULT_MODEL_MAX_CONCURRENCY,
        )
        if type(default_limit) is not int:
            raise TypeError("model.max_concurrency setting must be an integer")
    else:
        env = os.environ if environ is None else environ
        raw_limit = env.get("WEKNORA_MODEL_MAX_CONCURRENCY", "")
        if re.fullmatch(r"[+-]?[0-9]+", raw_limit):
            default_limit = int(raw_limit)
        else:
            default_limit = DEFAULT_MODEL_MAX_CONCURRENCY

    if single_process:
        limiter = LocalModelLimiter()
    else:
        from rag_agentic.models.redis_limiter import RedisModelLimiter

        limiter = RedisModelLimiter(redis_client)
    configure_governor(limiter, default_limit)
    return limiter


def apply_model_max_concurrency(
    settings_get_int: Callable[[str, str, int], int],
) -> int:
    """Apply a live system-setting update without replacing the backend."""
    limit = settings_get_int(
        "model.max_concurrency",
        "WEKNORA_MODEL_MAX_CONCURRENCY",
        DEFAULT_MODEL_MAX_CONCURRENCY,
    )
    if type(limit) is not int:
        raise TypeError("model.max_concurrency setting must be an integer")
    set_global_limit(limit)
    return limit


def gate_named(
    model_id: str,
    model_name: str,
    model_limit: int = 0,
    *,
    cancellation_event: Event | None = None,
) -> Release:
    with _governor_lock:
        limiter, default_limit = _governor, _global_limit
    limit = model_limit if model_limit > 0 else default_limit
    if limiter is None or limit <= 0 or not _background_task.get():
        return _NOOP
    try:
        set_name = getattr(limiter, "set_model_name", None)
        if set_name is not None:
            set_name(model_id, model_name)
        release = limiter.acquire(
            model_id, limit, cancellation_event=cancellation_event
        )
        return release if callable(release) else _NOOP
    except Exception:
        # A throttling outage must never prevent model traffic.
        return _NOOP


def runtime_stats() -> tuple[list[EmbeddingRuntimeStat], bool, Exception | None]:
    with _governor_lock:
        limiter = _governor
    inspect = getattr(limiter, "runtime_stats", None) if limiter is not None else None
    if inspect is None:
        return [], False, None
    try:
        return inspect(), True, None
    except Exception as exc:
        return list(getattr(exc, "stats", [])), True, exc


@contextmanager
def background_task() -> Iterator[None]:
    """Mark synchronous work and executor calls as background processing."""
    token = _background_task.set(True)
    try:
        yield
    finally:
        _background_task.reset(token)


class ConcurrencyEmbedder:
    """Gate each embedding provider call while forwarding the embedder API."""

    def __init__(self, inner, max_concurrency: int = 0, *, pooler=None):
        self._inner = inner
        self._limit = max_concurrency
        self._pooler = pooler

    @property
    def inner(self):
        return self._inner

    @property
    def max_concurrency(self) -> int:
        return self._limit

    def embed(self, text: str, *, cancellation_event: Event | None = None):
        release = self._acquire(cancellation_event)
        try:
            if cancellation_event is None:
                return self._inner.embed(text)
            return self._inner.embed(text, cancellation_event=cancellation_event)
        finally:
            release()

    def batch_embed(self, texts, *, cancellation_event: Event | None = None):
        release = self._acquire(cancellation_event)
        try:
            if cancellation_event is None:
                return self._inner.batch_embed(texts)
            return self._inner.batch_embed(texts, cancellation_event=cancellation_event)
        finally:
            release()

    def batch_embed_with_pool(self, texts, *, cancellation_event=None, model=None):
        # Outer decorators such as Langfuse pass themselves so each pool chunk
        # retains its instrumentation. Accept that override only when it wraps
        # this gate; an unrelated adapter could otherwise bypass concurrency.
        selected_model = self
        if getattr(model, "_inner", None) is self:
            selected_model = model
        if self._pooler is None:
            return selected_model.batch_embed(
                texts, cancellation_event=cancellation_event
            )
        if cancellation_event is None:
            return self._pooler.batch_embed_with_pool(selected_model, texts)
        return self._pooler.batch_embed_with_pool(
            selected_model, texts, cancellation_event=cancellation_event
        )

    def batch_embed_images(self, images, *, cancellation_event: Event | None = None):
        method = getattr(self._inner, "batch_embed_images", None)
        if method is None:
            raise NotImplementedError("embedding model does not support image inputs")
        release = self._acquire(cancellation_event)
        try:
            if cancellation_event is None:
                return method(images)
            return method(images, cancellation_event=cancellation_event)
        finally:
            release()

    def accepts_images(self) -> bool:
        method = getattr(self._inner, "accepts_images", None)
        return bool(method()) if method is not None else False

    def image_limits(self):
        method = getattr(self._inner, "image_limits", None)
        return method() if method is not None else None

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def get_dimensions(self) -> int:
        return self._inner.get_dimensions()

    def _acquire(self, cancellation_event: Event | None) -> Release:
        return gate_named(
            self.get_model_id(),
            self.get_model_name(),
            self._limit,
            cancellation_event=cancellation_event,
        )

    def __getattr__(self, name: str):
        return getattr(self._inner, name)
