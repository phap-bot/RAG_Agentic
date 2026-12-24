"""Detect provider context-window errors that should trigger compaction."""

from __future__ import annotations

import re

from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import ChatResponse


_OVERFLOW_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"prompt is too long",
        r"request_too_large",
        r"input is too long for requested model",
        r"exceeds the context window",
        r"exceeds (the )?(model'?s )?maximum context length",
        r"input token count.*exceeds the maximum",
        r"maximum prompt length is \d+",
        r"reduce the length of the messages",
        r"maximum context length is \d+ tokens",
        r"exceeds (the )?maximum allowed input length",
        r"is longer than the model'?s context length",
        r"exceeds the limit of \d+",
        r"exceeds the available context size",
        r"greater than the context length",
        r"context window exceeds limit",
        r"exceeded model token limit",
        r"too large for model with \d+ maximum context length",
        r"but the configured context size is",
        r"model_context_window_exceeded",
        r"prompt too long; exceeded (max )?context length",
        r"range of input length should be",
        r"context[_ ]length[_ ]exceeded",
        r"too many tokens",
        r"token limit exceeded",
    )
)

_NON_OVERFLOW_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"throttling",
        r"service unavailable",
        r"rate limit",
        r"too many requests",
    )
)

_LENGTH_STOP_REASONS = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "model_context_window_exceeded",
}


def is_overflow_error(error: BaseException | str | None) -> bool:
    """Return true for context overflow while excluding throttling and outages."""
    if error is None:
        return False
    message = str(error)
    if any(pattern.search(message) for pattern in _NON_OVERFLOW_PATTERNS):
        return False
    return any(pattern.search(message) for pattern in _OVERFLOW_PATTERNS)


def is_length_stop(finish_reason: str) -> bool:
    return _trim_go_space(finish_reason).lower() in _LENGTH_STOP_REASONS


def response_hit_context_limit(
    response: ChatResponse | None, context_window: int, completion_budget: int
) -> bool:
    """Detect silent oversize prompts and context-caused completion truncation."""
    if response is None:
        return False
    usage = response.usage
    prompt_tokens = usage.prompt_tokens
    completion_tokens = usage.completion_tokens
    length_stop = is_length_stop(response.finish_reason)

    if context_window > 0 and prompt_tokens > context_window:
        return True
    if (
        context_window > 0
        and length_stop
        and completion_tokens == 0
        and prompt_tokens > 0
        and prompt_tokens >= context_window * 99 // 100
    ):
        return True
    return (
        length_stop
        and completion_budget > 0
        and completion_tokens > 0
        and completion_tokens < completion_budget
    )
