"""Resolve the chat model used by a knowledge QA request.

Ports ``sessionService.selectChatModelID``. Request overrides and custom-agent
policy belong to the outer resolver; this unit owns only KB-derived and
workspace fallback selection. Access checks are explicit ports so a shared KB
can never choose a model before viewer access has been confirmed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any, Protocol

from rag_agentic.models.default_settings import pick_chat_model


_logger = logging.getLogger(__name__)


class KnowledgeQASelectionAccess(Protocol):
    """Caller-scoped access used to inspect KB and document model settings."""

    def get_knowledge_batch_with_shared_access(
        self, tenant_id: int, knowledge_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...

    def get_knowledge_base_by_id(self, knowledge_base_id: str) -> Mapping[str, Any] | None: ...

    def can_read_knowledge_base(
        self, knowledge_base_id: str, owner_tenant_id: int
    ) -> bool: ...


class KnowledgeQASelectionModelService(Protocol):
    """Tenant-scoped catalog operations needed by chat model selection."""

    def get_model_by_id(
        self, tenant_id: int, model_id: str
    ) -> Mapping[str, Any] | None: ...

    def list_models(self, tenant_id: int) -> Sequence[Mapping[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class ChatModelSelection:
    model_id: str
    tenant_id: int


class NoChatModelAvailableError(LookupError):
    """No accessible KB or active workspace KnowledgeQA model was found."""


def _unique_nonempty(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            unique.append(value)
    return unique


def _value(record: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return record.get(key, default)


def select_chat_model_for_scope(
    tenant_id: int,
    knowledge_base_ids: Sequence[str],
    knowledge_ids: Sequence[str],
    *,
    access: KnowledgeQASelectionAccess,
    model_service: KnowledgeQASelectionModelService,
) -> ChatModelSelection:
    """Prefer a remote model from a readable KB, then its configured model.

    For document-only mentions, derive candidate KBs through the caller's
    shared-access query. Inaccessible or missing KBs cannot influence model
    selection. The final workspace choice uses the shared ``pick_chat_model``
    policy (active preferred/default/first), matching Go's ``PickChatModel``.
    """
    candidate_kb_ids = list(knowledge_base_ids or ())
    candidate_knowledge_ids = knowledge_ids or ()
    if not candidate_kb_ids and candidate_knowledge_ids:
        try:
            knowledge_rows = access.get_knowledge_batch_with_shared_access(
                tenant_id, candidate_knowledge_ids
            )
        except Exception as exc:
            raise RuntimeError("resolve knowledge bases for chat model") from exc
        candidate_kb_ids = _unique_nonempty(
            [str(_value(row, "knowledge_base_id", "") or "") for row in knowledge_rows]
        )

    first_accessible: tuple[str, int, str] | None = None
    for knowledge_base_id in candidate_kb_ids:
        try:
            knowledge_base = access.get_knowledge_base_by_id(knowledge_base_id)
        except Exception as exc:
            _logger.warning(
                "knowledge base lookup failed during chat model selection kb_id=%s: %s",
                knowledge_base_id,
                exc,
            )
            continue
        if knowledge_base is None:
            continue

        kb_id = str(_value(knowledge_base, "id", "") or "")
        owner_tenant_id = int(_value(knowledge_base, "tenant_id", 0) or 0)
        if not kb_id:
            continue
        try:
            allowed = access.can_read_knowledge_base(kb_id, owner_tenant_id)
        except Exception as exc:
            _logger.warning(
                "knowledge base permission check failed during chat model selection kb_id=%s: %s",
                kb_id,
                exc,
            )
            continue
        if not allowed:
            _logger.warning("chat model selection skipped unreadable knowledge base kb_id=%s", kb_id)
            continue

        summary_model_id = str(_value(knowledge_base, "summary_model_id", "") or "")
        if first_accessible is None:
            first_accessible = (summary_model_id, owner_tenant_id, kb_id)
        if not summary_model_id:
            continue
        try:
            model = model_service.get_model_by_id(owner_tenant_id, summary_model_id)
        except Exception:
            continue
        if model is not None and _value(model, "source") == "remote":
            return ChatModelSelection(summary_model_id, owner_tenant_id)

    # Go keeps the first readable KB's configured summary model as the next
    # fallback, even when it is local or its model lookup failed.
    if first_accessible is not None and first_accessible[0]:
        return ChatModelSelection(first_accessible[0], first_accessible[1])

    try:
        models = model_service.list_models(tenant_id)
    except Exception as exc:
        raise RuntimeError("failed to list models") from exc
    selected = pick_chat_model(models)
    if selected is not None:
        model_id = str(_value(selected, "id", "") or "")
        if model_id:
            return ChatModelSelection(model_id, tenant_id)
    raise NoChatModelAvailableError(
        "no chat model ID available: no accessible knowledge base model or available models"
    )


__all__ = [
    "ChatModelSelection",
    "KnowledgeQASelectionAccess",
    "KnowledgeQASelectionModelService",
    "NoChatModelAvailableError",
    "select_chat_model_for_scope",
]
