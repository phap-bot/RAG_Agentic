"""Knowledge processing state transitions and tenant storage accounting.

Pure application rules ported from Go ``knowledge_process.go``. Keeping these
transitions free of repository calls makes retry/cancellation policy explicit
at the worker boundary and easy to compare with the Go implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime


PARSE_STATUS_PROCESSING = "processing"
PARSE_STATUS_COMPLETED = "completed"
SUMMARY_STATUS_NONE = "none"
ENABLE_STATUS_ENABLED = "enabled"


@dataclass(frozen=True)
class KnowledgeProcessingState:
    parse_status: str = ""
    summary_status: str = SUMMARY_STATUS_NONE
    enable_status: str = ""
    storage_size: int = 0
    processed_at: datetime | None = None
    updated_at: datetime | None = None
    error_message: str = ""


@dataclass(frozen=True)
class TenantStorageUpdate:
    storage_used: int
    delta: int


def mark_knowledge_processing(
    state: KnowledgeProcessingState, now: datetime
) -> KnowledgeProcessingState:
    """Begin a new parse attempt and clear only the previous attempt's error."""
    return replace(
        state,
        parse_status=PARSE_STATUS_PROCESSING,
        error_message="",
        updated_at=now,
    )


def finalize_indexed_knowledge_state(
    state: KnowledgeProcessingState,
    *,
    total_storage_size: int,
    text_chunk_count: int,
    has_pending_multimodal: bool,
    now: datetime,
) -> KnowledgeProcessingState:
    """Mark indexing ready while leaving enrichment to post-processing.

    A document with text chunks or pending multimodal work remains processing
    so the post-process worker can own the transition to completed. Empty
    documents complete immediately and clear a stale error message.
    """
    if total_storage_size < 0:
        raise ValueError("storage size cannot be negative")
    if text_chunk_count < 0:
        raise ValueError("text chunk count cannot be negative")

    has_enrichment_work = has_pending_multimodal or text_chunk_count > 0
    return replace(
        state,
        parse_status=(
            PARSE_STATUS_PROCESSING
            if has_enrichment_work
            else PARSE_STATUS_COMPLETED
        ),
        summary_status=SUMMARY_STATUS_NONE,
        error_message=state.error_message if has_enrichment_work else "",
        enable_status=ENABLE_STATUS_ENABLED,
        storage_size=total_storage_size,
        processed_at=now,
        updated_at=now,
    )


def update_tenant_storage_usage(
    current_storage_used: int,
    previous_document_storage: int,
    new_document_storage: int,
) -> TenantStorageUpdate:
    """Apply one document's replacement delta without allowing negative use.

    The previous size is clamped at zero before computing the delta, matching
    Go ``processChunks``. The returned delta is what the repository should
    persist atomically; ``storage_used`` is the in-memory tenant value.
    """
    if new_document_storage < 0:
        raise ValueError("document storage cannot be negative")
    delta = new_document_storage - max(0, previous_document_storage)
    return TenantStorageUpdate(
        storage_used=max(0, current_storage_used + delta),
        delta=delta,
    )


__all__ = [
    "ENABLE_STATUS_ENABLED",
    "PARSE_STATUS_COMPLETED",
    "PARSE_STATUS_PROCESSING",
    "SUMMARY_STATUS_NONE",
    "KnowledgeProcessingState",
    "TenantStorageUpdate",
    "finalize_indexed_knowledge_state",
    "mark_knowledge_processing",
    "update_tenant_storage_usage",
]
