"""Per-invocation metering hooks for provider usage and retry boundaries.

Ports Tencent/WeKnora's ``internal/models/api/usage_observer.go`` contract.
The observer is scoped with a ContextVar so concurrent model calls do not
share attempt state.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Iterator, Protocol, TypeVar

from rag_agentic.models.api import TokenUsage


class UsageObserver(Protocol):
    """Observe usage and admit each paid retry before it reaches a provider."""

    def observe(self, usage: TokenUsage) -> None: ...

    def retry(self, error: BaseException) -> None: ...


_observer: ContextVar[UsageObserver | None] = ContextVar(
    "rag_agentic_model_usage_observer", default=None
)
_T = TypeVar("_T")
BatchMeter = Callable[[str, Sequence[str], int, Callable[[], _T]], _T]
_batch_meter: ContextVar[BatchMeter | None] = ContextVar(
    "rag_agentic_model_batch_meter", default=None
)


@contextmanager
def observe_model_usage(observer: UsageObserver) -> Iterator[None]:
    """Bind an observer for one model call and restore the previous context."""
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


def observe_usage(usage: TokenUsage | None) -> None:
    """Forward provider counters to the observer when one is bound."""
    observer = _observer.get()
    if observer is not None and usage is not None:
        observer.observe(usage)


def before_model_retry(error: BaseException) -> None:
    """Settle and reauthorize before a provider adapter retries a request."""
    observer = _observer.get()
    if observer is not None:
        observer.retry(error)


@contextmanager
def observe_model_batches(meter: BatchMeter) -> Iterator[None]:
    """Bind metering to each provider batch after modality limits are applied."""
    token = _batch_meter.set(meter)
    try:
        yield
    finally:
        _batch_meter.reset(token)


def run_metered_batch(
    query: str,
    texts: Sequence[str],
    images: int,
    send: Callable[[], _T],
) -> _T:
    """Meter one actual provider request while preserving its return value."""
    meter = _batch_meter.get()
    return send() if meter is None else meter(query, texts, images, send)


def observe_embedding_usage(value: Any) -> None:
    """Record the input-only usage fields shared by Go embedding adapters."""
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError("embedding usage must be an object")
    counters = []
    for name in ("prompt_tokens", "input_tokens", "total_tokens"):
        count = value.get(name, 0)
        if type(count) is not int or not -(1 << 63) <= count <= (1 << 63) - 1:
            raise ValueError(f"embedding usage {name} must be an integer")
        counters.append(count)
    tokens = max(0, *counters)
    if tokens > 0:
        observe_usage(TokenUsage(prompt_tokens=tokens, total_tokens=tokens))
