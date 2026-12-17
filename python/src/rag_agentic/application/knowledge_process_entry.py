"""Load and guard one queued permanent-knowledge processing attempt."""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any, Protocol

from rag_agentic.application.image_task_lifecycle import (
    KnowledgeNotFoundError,
    RetryMetadata,
)
from rag_agentic.application.knowledge_process_guards import (
    ProcessingGate,
    document_attempt_superseded,
    document_processing_gate,
    validate_document_processing_binding,
)
from rag_agentic.models.document_process import DocumentProcessPayload

logger = logging.getLogger(__name__)


class TenantRepository(Protocol):
    def get_tenant_by_id(self, tenant_id: int) -> Any: ...


class KnowledgeRepository(Protocol):
    def get_knowledge_by_id(
        self, tenant_id: int, knowledge_id: str
    ) -> MutableMapping[str, Any] | None: ...


class LatestAttempt(Protocol):
    def __call__(self, knowledge_id: str) -> int: ...


class EntryAction(str, Enum):
    READY = "ready"
    INVALID_PAYLOAD = "invalid_payload"
    KNOWLEDGE_MISSING = "knowledge_missing"
    ATTEMPT_SUPERSEDED = "attempt_superseded"
    KNOWLEDGE_ABORTED = "knowledge_aborted"
    ALREADY_COMPLETED = "already_completed"


@dataclass(frozen=True, slots=True)
class DocumentProcessEntry:
    action: EntryAction
    payload: DocumentProcessPayload | None = None
    tenant: Any = None
    knowledge: MutableMapping[str, Any] | None = None
    retry: RetryMetadata = RetryMetadata(0, 0)
    is_last_retry: bool = False


def prepare_document_process_entry(
    raw_payload: bytes | str,
    *,
    retry: RetryMetadata,
    tenant_repository: TenantRepository,
    knowledge_repository: KnowledgeRepository,
    latest_attempt: LatestAttempt | None = None,
) -> DocumentProcessEntry:
    """Decode a task and perform its pre-KB-load idempotency checks.

    Invalid JSON and missing knowledge rows are acknowledged, matching Go's
    worker. Tenant and knowledge repository failures remain retryable. Scope,
    transfer, attempt, and status checks run before returning a writable row.
    """
    is_last_retry = retry.retried >= retry.max_retry
    try:
        payload = DocumentProcessPayload.from_json(raw_payload)
    except ValueError as error:
        logger.error("failed to unmarshal document process task payload: %s", error)
        return DocumentProcessEntry(
            action=EntryAction.INVALID_PAYLOAD,
            retry=retry,
            is_last_retry=is_last_retry,
        )

    try:
        tenant = tenant_repository.get_tenant_by_id(payload.tenant_id)
    except Exception as error:
        logger.exception("failed to get tenant %s", payload.tenant_id)
        raise RuntimeError(f"get tenant {payload.tenant_id}: {error}") from error

    try:
        knowledge = knowledge_repository.get_knowledge_by_id(
            payload.tenant_id, payload.knowledge_id
        )
    except KnowledgeNotFoundError:
        return DocumentProcessEntry(
            action=EntryAction.KNOWLEDGE_MISSING,
            payload=payload,
            tenant=tenant,
            retry=retry,
            is_last_retry=is_last_retry,
        )
    except Exception as error:
        logger.exception("failed to get knowledge %s", payload.knowledge_id)
        raise RuntimeError(f"get knowledge {payload.knowledge_id}: {error}") from error

    if knowledge is None:
        return DocumentProcessEntry(
            action=EntryAction.KNOWLEDGE_MISSING,
            payload=payload,
            tenant=tenant,
            retry=retry,
            is_last_retry=is_last_retry,
        )

    validate_document_processing_binding(
        knowledge,
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
        knowledge_id=payload.knowledge_id,
    )

    if document_attempt_superseded(
        payload.knowledge_id,
        payload.attempt,
        latest_attempt or (lambda _knowledge_id: 0),
    ):
        logger.info(
            "Parse attempt %s superseded, skipping stale process task: %s",
            payload.attempt,
            payload.knowledge_id,
        )
        return DocumentProcessEntry(
            action=EntryAction.ATTEMPT_SUPERSEDED,
            payload=payload,
            tenant=tenant,
            knowledge=knowledge,
            retry=retry,
            is_last_retry=is_last_retry,
        )

    status = str(knowledge.get("parse_status") or "")
    gate = document_processing_gate(status)
    if gate is ProcessingGate.ABORTED:
        return DocumentProcessEntry(
            action=EntryAction.KNOWLEDGE_ABORTED,
            payload=payload,
            tenant=tenant,
            knowledge=knowledge,
            retry=retry,
            is_last_retry=is_last_retry,
        )
    if gate is ProcessingGate.ALREADY_COMPLETED:
        return DocumentProcessEntry(
            action=EntryAction.ALREADY_COMPLETED,
            payload=payload,
            tenant=tenant,
            knowledge=knowledge,
            retry=retry,
            is_last_retry=is_last_retry,
        )
    if status == "failed":
        logger.warning(
            "Document processing previously failed: %s, error: %s",
            payload.knowledge_id,
            knowledge.get("error_message", ""),
        )
    if status not in {"completed", "pending", "processing"}:
        logger.warning(
            "Unexpected parse status: %s for knowledge: %s",
            status,
            payload.knowledge_id,
        )

    return DocumentProcessEntry(
        action=EntryAction.READY,
        payload=payload,
        tenant=tenant,
        knowledge=knowledge,
        retry=retry,
        is_last_retry=is_last_retry,
    )


__all__ = [
    "DocumentProcessEntry",
    "EntryAction",
    "KnowledgeRepository",
    "TenantRepository",
    "prepare_document_process_entry",
]
