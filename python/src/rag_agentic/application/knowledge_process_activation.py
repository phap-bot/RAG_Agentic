"""Activate a permanent-knowledge parse attempt after scoped safety checks.

This ports the pre-processing boundary in Go ``ProcessDocument``: bind the
worker to one KB, reread cancellation and source state, then persist the
``processing`` transition without restoring a replaced source path.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Protocol

from rag_agentic.application.image_task_lifecycle import (
    KnowledgeBaseNotFoundError,
    KnowledgeNotFoundError,
    SkipRetryError,
)
from rag_agentic.application.knowledge_process_entry import DocumentProcessEntry
from rag_agentic.application.knowledge_post_process_state import (
    PARSE_STATUS_CANCELLED,
    PARSE_STATUS_DELETING,
)
from rag_agentic.application.knowledge_processing_state import (
    PARSE_STATUS_PROCESSING,
)


class KnowledgeBaseRepository(Protocol):
    def get_knowledge_base_by_id(
        self, knowledge_base_id: str
    ) -> MutableMapping[str, Any] | None: ...


class KnowledgeRepository(Protocol):
    def get_knowledge_by_id(
        self, tenant_id: int, knowledge_id: str
    ) -> MutableMapping[str, Any] | None: ...

    def update_knowledge(self, knowledge: MutableMapping[str, Any]) -> None: ...


@dataclass(frozen=True, slots=True)
class KnowledgeTaskWriteScope:
    """A trusted worker grant bounded to exactly one tenant and knowledge base."""

    tenant_id: int
    knowledge_base_id: str

    def require_write(self, tenant_id: int, knowledge_base_id: str) -> None:
        if tenant_id != self.tenant_id or knowledge_base_id != self.knowledge_base_id:
            raise SkipRetryError("invalid processing scope")


class ActivationAction(str, Enum):
    READY = "ready"
    KNOWLEDGE_BASE_MISSING = "knowledge_base_missing"
    KNOWLEDGE_ABORTED = "knowledge_aborted"
    SOURCE_REPLACED = "source_replaced"


@dataclass(frozen=True, slots=True)
class KnowledgeProcessActivation:
    action: ActivationAction
    knowledge: MutableMapping[str, Any]
    write_scope: KnowledgeTaskWriteScope | None = None
    knowledge_base: MutableMapping[str, Any] | None = None


def activate_document_processing(
    entry: DocumentProcessEntry,
    *,
    knowledge_base_repository: KnowledgeBaseRepository,
    knowledge_repository: KnowledgeRepository,
    now: datetime | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> KnowledgeProcessActivation:
    """Load the KB, fence stale work, and mark the row ``processing``.

    Repository read failures remain retryable. A deleted KB settles the row as
    failed, while cancellation/deletion and stale source tasks are acked.
    Source reread errors intentionally match Go and do not by themselves stop
    processing; cancellation reread errors always stop to avoid overwriting a
    state change that the worker could not observe.
    """
    payload = entry.payload
    knowledge = entry.knowledge
    if entry.action.value != "ready" or payload is None or knowledge is None:
        raise ValueError("document process entry is not ready")

    tenant_id = payload.tenant_id
    knowledge_base_id = payload.knowledge_base_id
    knowledge_id = payload.knowledge_id
    try:
        kb = knowledge_base_repository.get_knowledge_base_by_id(knowledge_base_id)
    except KnowledgeBaseNotFoundError as error:
        return _settle_missing_knowledge_base(
            knowledge, error, knowledge_repository, now
        )
    except Exception as error:
        raise RuntimeError(f"read knowledge base {knowledge_base_id}: {error}") from error

    if (
        kb is None
        or _value(kb, "id") != knowledge_base_id
        or _value(kb, "tenant_id") != tenant_id
        or type(_value(kb, "tenant_id")) is not int
    ):
        raise SkipRetryError("processing task KB owner changed")

    scope = KnowledgeTaskWriteScope(tenant_id, knowledge_base_id)
    scope.require_write(tenant_id, knowledge_base_id)

    aborted, status = _read_abort_status(
        tenant_id,
        knowledge_id,
        knowledge_repository,
        is_cancelled=is_cancelled or (lambda: False),
    )
    if aborted:
        if status in {PARSE_STATUS_DELETING, PARSE_STATUS_CANCELLED}:
            return KnowledgeProcessActivation(
                ActivationAction.KNOWLEDGE_ABORTED, knowledge, scope
            )
        if status == "interrupted":
            raise RuntimeError(f"knowledge {knowledge_id}: interrupted")
        raise RuntimeError(f"knowledge {knowledge_id}: abort check could not read the row")

    payload_file_path = payload.file_path
    knowledge_file_path = str(_value(knowledge, "file_path") or "")
    if payload_file_path and knowledge_file_path and payload_file_path != knowledge_file_path:
        return KnowledgeProcessActivation(ActivationAction.SOURCE_REPLACED, knowledge, scope)
    if _source_replaced(knowledge, knowledge_repository):
        return KnowledgeProcessActivation(ActivationAction.SOURCE_REPLACED, knowledge, scope)

    knowledge["parse_status"] = PARSE_STATUS_PROCESSING
    knowledge["error_message"] = ""
    knowledge["updated_at"] = now or datetime.now(timezone.utc)
    scope.require_write(tenant_id, knowledge_base_id)
    if not _update_unless_source_replaced(knowledge, knowledge_repository):
        return KnowledgeProcessActivation(ActivationAction.SOURCE_REPLACED, knowledge, scope)
    if _source_replaced(knowledge, knowledge_repository):
        return KnowledgeProcessActivation(ActivationAction.SOURCE_REPLACED, knowledge, scope)
    return KnowledgeProcessActivation(ActivationAction.READY, knowledge, scope, kb)


def _settle_missing_knowledge_base(
    knowledge: MutableMapping[str, Any],
    error: KnowledgeBaseNotFoundError,
    repository: KnowledgeRepository,
    now: datetime | None,
) -> KnowledgeProcessActivation:
    knowledge["parse_status"] = "failed"
    knowledge["error_message"] = f"failed to get knowledge base: {error}"
    knowledge["updated_at"] = now or datetime.now(timezone.utc)
    try:
        repository.update_knowledge(knowledge)
    except Exception as update_error:
        raise RuntimeError(
            f"mark knowledge {knowledge.get('id', '')} failed: {update_error}"
        ) from update_error
    return KnowledgeProcessActivation(ActivationAction.KNOWLEDGE_BASE_MISSING, knowledge)


def _read_abort_status(
    tenant_id: int,
    knowledge_id: str,
    repository: KnowledgeRepository,
    *,
    is_cancelled: Callable[[], bool],
) -> tuple[bool, str]:
    try:
        current = repository.get_knowledge_by_id(tenant_id, knowledge_id)
    except KnowledgeNotFoundError:
        return True, PARSE_STATUS_DELETING
    except Exception:
        if is_cancelled():
            return True, "interrupted"
        return True, "unreadable"
    if current is None:
        return True, PARSE_STATUS_DELETING
    status = str(_value(current, "parse_status") or "")
    return status in {PARSE_STATUS_DELETING, PARSE_STATUS_CANCELLED}, status


def _source_replaced(
    knowledge: MutableMapping[str, Any], repository: KnowledgeRepository
) -> bool:
    knowledge_id = str(_value(knowledge, "id") or "")
    source_path = str(_value(knowledge, "file_path") or "")
    if not knowledge_id or not source_path:
        return False
    try:
        current = repository.get_knowledge_by_id(
            int(_value(knowledge, "tenant_id")), knowledge_id
        )
    except Exception:
        return False
    if current is None:
        return False
    current_path = str(_value(current, "file_path") or "")
    return bool(current_path and current_path != source_path)


def _update_unless_source_replaced(
    knowledge: MutableMapping[str, Any], repository: KnowledgeRepository
) -> bool:
    if _source_replaced(knowledge, repository):
        return False
    try:
        repository.update_knowledge(knowledge)
    except Exception as error:
        raise RuntimeError(
            f"mark knowledge {knowledge.get('id', '')} processing: {error}"
        ) from error
    return True


def _value(source: MutableMapping[str, Any] | Any, key: str) -> Any:
    if isinstance(source, MutableMapping):
        return source.get(key)
    return getattr(source, key, None)


__all__ = [
    "ActivationAction",
    "KnowledgeProcessActivation",
    "KnowledgeTaskWriteScope",
    "activate_document_processing",
]
