"""Retry classification and backoff for agent level LLM calls."""

from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError as FutureCancelledError
import http.client
import re
import socket
from datetime import timedelta

from rag_agentic.models.endpoint import TransportError
from rag_agentic.models.http_transport import HTTPError

MAX_LLM_RETRIES = 2
MAX_LLM_RETRY_AFTER = timedelta(seconds=30)


class RoutedStreamError(RuntimeError):
    """A routed stream failed after visible output and must not be replayed."""


_TRANSIENT_ERROR_MARKERS = (
    "rate limit",
    "overloaded",
    "timeout",
    "timed out",
    "connection",
    "server error",
    "temporarily unavailable",
    "deadline exceeded",
    "stalled",
    "unexpected eof",
    "the model's response ended before it finished (connection interrupted)",
)
_TRANSIENT_STATUS_PATTERN = re.compile(r"\b(408|429|500|502|503|504|529)\b")


def _exception_chain(error: BaseException):
    """Yield wrapped exceptions once, following Python's cause/context links."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def is_transient_llm_error(error: BaseException | None) -> bool:
    """Classify retryable provider failures, preserving typed HTTP semantics.

    Typed HTTP errors use their status code alone, so an invalid request whose
    body mentions ``timeout`` or ``500`` never becomes retryable by accident.
    Wrapped exceptions are inspected like Go's ``errors.As``/``errors.Is``.
    """
    if error is None:
        return False
    chain = tuple(_exception_chain(error))
    if any(isinstance(item, RoutedStreamError) for item in chain):
        return False
    if any(
        isinstance(item, (asyncio.CancelledError, FutureCancelledError))
        or (isinstance(item, RuntimeError) and "request canceled" in str(item).lower())
        for item in chain
    ):
        return False

    http_error = next((item for item in chain if isinstance(item, HTTPError)), None)
    if http_error is not None:
        return http_error.status in (408, 429) or http_error.status >= 500
    if any(
        isinstance(item, (TransportError, TimeoutError, socket.timeout, ConnectionError,
                          EOFError, http.client.IncompleteRead))
        for item in chain
    ):
        return True

    message = " ".join(str(item).lower() for item in chain)
    if _TRANSIENT_STATUS_PATTERN.search(message):
        return True
    return any(marker in message for marker in _TRANSIENT_ERROR_MARKERS)


def llm_retry_delay(error: BaseException | None, attempt: int) -> timedelta:
    """Return linear backoff, raised to a capped provider Retry-After value."""
    delay = timedelta(seconds=max(0, attempt))
    http_error = next(
        (item for item in _exception_chain(error) if isinstance(item, HTTPError)),
        None,
    ) if error is not None else None
    if http_error is not None:
        retry_after = min(http_error.retry_after(), MAX_LLM_RETRY_AFTER)
        delay = max(delay, retry_after)
    return delay
