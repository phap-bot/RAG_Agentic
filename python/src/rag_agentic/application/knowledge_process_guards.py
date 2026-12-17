"""Pure entry guards for the permanent knowledge-processing worker."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from enum import Enum
from typing import Any

from rag_agentic.application.image_task_lifecycle import SkipRetryError
from rag_agentic.application.knowledge_post_process_state import (
    PARSE_STATUS_CANCELLED,
    PARSE_STATUS_DELETING,
)
from rag_agentic.application.knowledge_processing_state import PARSE_STATUS_COMPLETED
from rag_agentic.application.knowledge_transfer_state import (
    validate_document_processing_transfer_state,
)

class ProcessingGate(str, Enum):
    CONTINUE = "continue"
    ABORTED = "aborted"
    ALREADY_COMPLETED = "already_completed"


def validate_document_processing_binding(
    knowledge: MutableMapping[str, Any] | None,
    *,
    tenant_id: int,
    knowledge_base_id: str,
    knowledge_id: str,
) -> None:
    """Reject stale or cross-tenant parse tasks before any row mutation."""
    if (
        knowledge is None
        or type(tenant_id) is not int
        or tenant_id <= 0
        or not knowledge_base_id
        or knowledge.get("id") != knowledge_id
        or type(knowledge.get("tenant_id")) is not int
        or knowledge.get("tenant_id") != tenant_id
        or knowledge.get("knowledge_base_id") != knowledge_base_id
    ):
        raise SkipRetryError("processing task binding changed")
    try:
        validate_document_processing_transfer_state(knowledge, knowledge_base_id)
    except SkipRetryError as error:
        if "metadata" in str(error) or "transfer" in str(error):
            raise SkipRetryError(f"invalid processing metadata: {error}") from error
        raise


def document_processing_gate(parse_status: str) -> ProcessingGate:
    """Match ProcessDocument's idempotent cancellation/completion checks."""
    if parse_status in {PARSE_STATUS_DELETING, PARSE_STATUS_CANCELLED}:
        return ProcessingGate.ABORTED
    if parse_status == PARSE_STATUS_COMPLETED:
        return ProcessingGate.ALREADY_COMPLETED
    # Failed and unrecognized states are allowed to retry, as in Go.
    return ProcessingGate.CONTINUE


def document_attempt_superseded(
    knowledge_id: str,
    attempt: int,
    latest_attempt: Callable[[str], int],
) -> bool:
    """Report whether this queued parse belongs to an older attempt."""
    if attempt <= 0 or not knowledge_id:
        return False
    return latest_attempt(knowledge_id) > attempt


__all__ = [
    "PARSE_STATUS_COMPLETED",
    "ProcessingGate",
    "document_attempt_superseded",
    "document_processing_gate",
    "validate_document_processing_binding",
]
