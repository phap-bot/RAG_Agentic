"""Shared LLM usage log formatting for Python provider adapters."""

from __future__ import annotations

import logging

from rag_agentic.models.api import TokenUsage
from rag_agentic.models.chat_langfuse import (
    current_llm_call_metadata,
    current_llm_usage_attribution,
)
from rag_agentic.models.usage_observer import observe_usage


logger = logging.getLogger("rag_agentic.models.api")


def log_usage(model: str, usage: TokenUsage | None) -> None:
    if usage is None:
        return
    observe_usage(usage)
    purpose, prefix_fingerprint = current_llm_call_metadata()
    session_id, principal_type, principal_id = current_llm_usage_attribution()
    attribution = ""
    if session_id:
        attribution += f", session_id={session_id}"
    if principal_type and principal_id:
        attribution += f", principal={principal_type}:{principal_id}"
    hit_rate = usage.cache_read_tokens / usage.prompt_tokens * 100 if usage.prompt_tokens > 0 else 0.0
    logger.info(
        "[LLM Usage] model=%s, purpose=%s, prompt_prefix=%s, prompt_tokens=%d, completion_tokens=%d, "
        "total_tokens=%d, cached_tokens=%d, cache_read_tokens=%d, cache_write_tokens=%d, "
        "cache_miss_tokens=%d, cache_hit_rate=%.1f%%, cache_reported=%s, cache_status=%s%s",
        model,
        purpose,
        prefix_fingerprint,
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
        attribution,
    )
