"""Shared LLM usage log formatting for Python provider adapters."""

from __future__ import annotations

import logging

from rag_agentic.models.api import TokenUsage


logger = logging.getLogger("rag_agentic.models.api")


def log_usage(model: str, usage: TokenUsage | None) -> None:
    if usage is None:
        return
    hit_rate = usage.cache_read_tokens / usage.prompt_tokens * 100 if usage.prompt_tokens > 0 else 0.0
    logger.info(
        "[LLM Usage] model=%s, purpose=, prompt_prefix=, prompt_tokens=%d, completion_tokens=%d, "
        "total_tokens=%d, cached_tokens=%d, cache_read_tokens=%d, cache_write_tokens=%d, "
        "cache_miss_tokens=%d, cache_hit_rate=%.1f%%, cache_reported=%s, cache_status=%s",
        model,
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
        usage.cached_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.cache_miss_tokens,
        hit_rate,
        str(usage.cache_reported).lower(),
        usage.cache_status,
    )
