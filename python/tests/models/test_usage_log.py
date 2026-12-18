import logging

from rag_agentic.models.chat_langfuse import (
    current_llm_usage_attribution,
    llm_call_metadata,
    llm_usage_attribution,
)
from rag_agentic.models.api import TokenUsage
from rag_agentic.models.usage_log import log_usage


def test_usage_log_includes_current_call_attribution(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")
    usage = TokenUsage(
        prompt_tokens=100,
        completion_tokens=25,
        total_tokens=125,
        cache_read_tokens=40,
        cache_reported=True,
        cache_status="hit",
    )

    with llm_call_metadata("knowledge_qa", "sha256:abc123"):
        log_usage("test-model", usage)

    assert (
        "[LLM Usage] model=test-model, purpose=knowledge_qa, "
        "prompt_prefix=sha256:abc123, prompt_tokens=100, completion_tokens=25, "
        "total_tokens=125, cached_tokens=0, cache_read_tokens=40, cache_write_tokens=0, "
        "cache_miss_tokens=0, cache_hit_rate=40.0%, cache_reported=true, cache_status=hit"
    ) in caplog.text


def test_usage_log_preserves_empty_attribution_outside_orchestration(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")
    log_usage("background-model", TokenUsage(prompt_tokens=10))

    assert "model=background-model, purpose=, prompt_prefix=, prompt_tokens=10" in caplog.text


def test_usage_log_ignores_missing_usage(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")
    log_usage("test-model", None)

    assert caplog.text == ""


def test_usage_log_includes_session_and_principal_attribution(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")

    with llm_usage_attribution(
        session_id="sess-123",
        principal_type="api_external_user",
        principal_id="10000:42",
    ):
        log_usage("session-model", TokenUsage(prompt_tokens=3))

    assert (
        "cache_status=, session_id=sess-123, "
        "principal=api_external_user:10000:42"
    ) in caplog.text
    assert current_llm_usage_attribution() == ("", "", "")


def test_usage_log_supports_session_without_resolved_principal(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")

    with llm_usage_attribution(session_id="sess-9"):
        log_usage("session-model", TokenUsage())

    assert "cache_status=, session_id=sess-9" in caplog.text
