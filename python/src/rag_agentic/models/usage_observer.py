"""Per-invocation metering hooks for provider usage and retry boundaries.

Ports Tencent/WeKnora's ``internal/models/api/usage_observer.go`` contract.
The observer is scoped with a ContextVar so concurrent model calls do not
share attempt state.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Protocol

from rag_agentic.models.api import TokenUsage


class UsageObserver(Protocol):
    """Observe usage and admit each paid retry before it reaches a provider."""

    def observe(self, usage: TokenUsage) -> None: ...

    def retry(self, error: BaseException) -> None: ...


_observer: ContextVar[UsageObserver | None] = ContextVar(
    "rag_agentic_model_usage_observer", default=None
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
