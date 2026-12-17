from datetime import datetime, timezone

import pytest

from rag_agentic.application.knowledge_processing_state import (
    ENABLE_STATUS_ENABLED,
    PARSE_STATUS_COMPLETED,
    PARSE_STATUS_PROCESSING,
    SUMMARY_STATUS_NONE,
    KnowledgeProcessingState,
    finalize_indexed_knowledge_state,
    mark_knowledge_processing,
    update_tenant_storage_usage,
)


NOW = datetime(2026, 5, 20, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("text_chunks", "pending_multimodal", "parse_status", "error"),
    [
        (2, False, PARSE_STATUS_PROCESSING, "previous attempt failed"),
        (0, False, PARSE_STATUS_COMPLETED, ""),
        (0, True, PARSE_STATUS_PROCESSING, "previous attempt failed"),
    ],
)
def test_finalize_indexed_state_matches_go_enrichment_gate(
    text_chunks, pending_multimodal, parse_status, error
):
    initial = KnowledgeProcessingState(
        parse_status=PARSE_STATUS_PROCESSING,
        summary_status="completed",
        error_message="previous attempt failed",
    )

    result = finalize_indexed_knowledge_state(
        initial,
        total_storage_size=4096,
        text_chunk_count=text_chunks,
        has_pending_multimodal=pending_multimodal,
        now=NOW,
    )

    assert result.parse_status == parse_status
    assert result.summary_status == SUMMARY_STATUS_NONE
    assert result.error_message == error
    assert result.enable_status == ENABLE_STATUS_ENABLED
    assert result.storage_size == 4096
    assert result.processed_at == result.updated_at == NOW
    assert initial.summary_status == "completed"  # reducer does not mutate input


def test_mark_processing_clears_only_stale_error_and_updates_attempt_time():
    initial = KnowledgeProcessingState(
        parse_status="failed",
        error_message="Task interrupted due to application restart",
        storage_size=512,
        enable_status="enabled",
    )

    result = mark_knowledge_processing(initial, NOW)

    assert result.parse_status == PARSE_STATUS_PROCESSING
    assert result.error_message == ""
    assert result.updated_at == NOW
    assert result.storage_size == initial.storage_size
    assert result.enable_status == initial.enable_status


@pytest.mark.parametrize(
    ("used", "previous", "new", "want_used", "want_delta"),
    [
        (100, 25, 40, 115, 15),
        (100, 25, 5, 80, -20),
        (5, 10, 0, 0, -10),
        (100, -5, 20, 120, 20),
    ],
)
def test_tenant_usage_applies_document_replacement_delta(
    used, previous, new, want_used, want_delta
):
    result = update_tenant_storage_usage(used, previous, new)

    assert (result.storage_used, result.delta) == (want_used, want_delta)


def test_finalize_rejects_negative_index_storage():
    with pytest.raises(ValueError, match="cannot be negative"):
        finalize_indexed_knowledge_state(
            KnowledgeProcessingState(),
            total_storage_size=-1,
            text_chunk_count=0,
            has_pending_multimodal=False,
            now=NOW,
        )
