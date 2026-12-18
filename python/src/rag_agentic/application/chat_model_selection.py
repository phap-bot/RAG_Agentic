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


@dataclass(frozen=True, slots=True)
class ChatModelRequestPolicy:
    """Resolved agent/request inputs used before KB model fallback."""

    request_model_id: str = ""
    agent_id: str = ""
    agent_model_id: str = ""
    agent_is_builtin: bool = False
    shared_agent_read_only: bool = False


_WORKSPACE_MODEL_FALLBACK_AGENT_IDS = frozenset(
    {"builtin-wiki-fixer", "builtin-weknora-assistant"}
)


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


def resolve_chat_model_for_knowledge_qa(
    tenant_id: int,
    knowledge_base_ids: Sequence[str],
    knowledge_ids: Sequence[str],
    policy: ChatModelRequestPolicy,
    *,
    access: KnowledgeQASelectionAccess,
    model_service: KnowledgeQASelectionModelService,
) -> ChatModelSelection:
    """Resolve request override, custom-agent model, then KB/workspace model.

    This follows ``sessionService.resolveChatModelID`` ordering: validate a
    configured agent model first, ignore request overrides for shared read-only
    agent runs, then accept a valid request override, the configured agent
    model, or finally the KB/workspace selector.
    """
    configured_agent_model_id = policy.agent_model_id.strip()
    if policy.agent_id:
        can_use_workspace_fallback = (
            policy.agent_is_builtin
            and policy.agent_id in _WORKSPACE_MODEL_FALLBACK_AGENT_IDS
        )
        if not configured_agent_model_id and not can_use_workspace_fallback:
            raise ValueError(
                "chat model is not configured: please set model_id on agent "
                + policy.agent_id
            )
        if configured_agent_model_id:
            try:
                configured_model = model_service.get_model_by_id(
                    tenant_id, configured_agent_model_id
                )
            except Exception as exc:
                raise ValueError(
                    "configured chat model "
                    + configured_agent_model_id
                    + " is unavailable for agent "
                    + policy.agent_id
                ) from exc
            if (
                configured_model is None
                or _value(configured_model, "type") != "KnowledgeQA"
            ):
                raise ValueError(
                    "configured chat model "
                    + configured_agent_model_id
                    + " is unavailable for agent "
                    + policy.agent_id
                )

    request_model_id = "" if policy.shared_agent_read_only else policy.request_model_id.strip()
    if request_model_id:
        try:
            request_model = model_service.get_model_by_id(tenant_id, request_model_id)
        except Exception:
            request_model = None
        if request_model is not None and _value(request_model, "type") == "KnowledgeQA":
            return ChatModelSelection(request_model_id, tenant_id)

    if configured_agent_model_id:
        return ChatModelSelection(configured_agent_model_id, tenant_id)

    return select_chat_model_for_scope(
        tenant_id,
        knowledge_base_ids,
        knowledge_ids,
        access=access,
        model_service=model_service,
    )


__all__ = [
    "ChatModelSelection",
    "ChatModelRequestPolicy",
    "KnowledgeQASelectionAccess",
    "KnowledgeQASelectionModelService",
    "NoChatModelAvailableError",
    "resolve_chat_model_for_knowledge_qa",
    "select_chat_model_for_scope",
]
