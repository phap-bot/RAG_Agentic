"""Resolve request and agent knowledge scopes before QA model selection.

Ports ``sessionService.resolveKnowledgeBases`` and its shared-agent mention
filters. Agent KB discovery (selection mode, sharing, and tool-capability
filtering) stays behind a caller-aware adapter; this module enforces how that
resolved set constrains each request.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any, Protocol

from rag_agentic.application.knowledge_search_access import TenantAPIKeySearchScope


_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AgentKnowledgeScope:
    """Agent settings needed by KB selection and mention restriction."""

    tenant_id: int
    selection_mode: str = ""
    knowledge_base_ids: tuple[str, ...] = ()
    retrieve_only_when_mentioned: bool = False
    agent_mode: str = ""
    allowed_tools: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TagKnowledgeScope:
    knowledge_base_id: str
    tag_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class KnowledgeScopeRequest:
    knowledge_base_ids: tuple[str, ...] = ()
    knowledge_ids: tuple[str, ...] = ()
    tag_scopes: tuple[TagKnowledgeScope, ...] = ()
    agent: AgentKnowledgeScope | None = None
    session_tenant_id: int | None = None
    question_origin_knowledge_base_id: str = ""


@dataclass(frozen=True, slots=True)
class ResolvedKnowledgeScope:
    knowledge_base_ids: tuple[str, ...] = ()
    knowledge_ids: tuple[str, ...] = ()
    tag_scopes: tuple[TagKnowledgeScope, ...] = ()


class KnowledgeScopeAccess(Protocol):
    """Caller-aware data access required by request scope resolution."""

    def resolve_agent_knowledge_base_ids(
        self, agent: AgentKnowledgeScope, session_tenant_id: int
    ) -> Sequence[str]:
        """Apply selection mode, sharing rules, and agent capability filters."""
        ...

    def get_knowledge_batch(
        self, tenant_id: int, knowledge_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]:
        """Return only knowledge rows visible in this execution tenant."""
        ...


class KnowledgeTargetNotAllowedError(PermissionError):
    """A request target exceeds its tenant API-key KB allow-list."""


def _allowed_agent_kb_ids(
    access: KnowledgeScopeAccess,
    agent: AgentKnowledgeScope,
    session_tenant_id: int | None,
) -> tuple[str, ...]:
    return tuple(
        access.resolve_agent_knowledge_base_ids(
            agent, session_tenant_id if session_tenant_id is not None else 0
        )
    )


def _restrict_shared_agent_mentions(
    request: KnowledgeScopeRequest,
    access: KnowledgeScopeAccess,
) -> tuple[list[str], list[str], list[TagKnowledgeScope]]:
    agent = request.agent
    assert agent is not None
    allowed_kb_ids = _allowed_agent_kb_ids(access, agent, request.session_tenant_id)
    if not allowed_kb_ids:
        _logger.warning("shared agent has no allowed knowledge bases; blocking mentions")
        return [], [], []
    allowed = set(allowed_kb_ids)

    knowledge_base_ids = [
        kb_id for kb_id in request.knowledge_base_ids if kb_id in allowed
    ]
    for kb_id in request.knowledge_base_ids:
        if kb_id not in allowed:
            _logger.warning("blocking mentioned knowledge base outside shared agent scope kb_id=%s", kb_id)

    knowledge_ids: list[str] = []
    if request.knowledge_ids:
        try:
            knowledge_rows = access.get_knowledge_batch(
                agent.tenant_id, request.knowledge_ids
            )
        except Exception:
            _logger.warning(
                "knowledge mention validation failed; blocking all document mentions",
                exc_info=True,
            )
        else:
            for row in knowledge_rows:
                knowledge_id = str(row.get("id") or "")
                knowledge_base_id = str(row.get("knowledge_base_id") or "")
                if knowledge_id and knowledge_base_id in allowed:
                    knowledge_ids.append(knowledge_id)
                elif knowledge_id:
                    _logger.warning(
                        "blocking mentioned document outside shared agent scope "
                        "knowledge_id=%s kb_id=%s",
                        knowledge_id,
                        knowledge_base_id,
                    )

    tag_scopes = [
        scope
        for scope in request.tag_scopes
        if scope.knowledge_base_id in allowed
    ]
    for scope in request.tag_scopes:
        if scope.knowledge_base_id not in allowed:
            _logger.warning(
                "blocking mentioned tag scope outside shared agent scope kb_id=%s",
                scope.knowledge_base_id,
            )
    return knowledge_base_ids, knowledge_ids, tag_scopes


def _apply_api_key_scope(
    request: KnowledgeScopeRequest,
    resolved_knowledge_base_ids: Sequence[str],
    scope: TenantAPIKeySearchScope | None,
) -> tuple[str, ...]:
    if scope is None or not scope.is_restricted:
        return tuple(resolved_knowledge_base_ids)

    # Explicit targets are checked against the original request, before agent
    # filtering, so a shared-agent restriction cannot hide an API-key violation.
    if request.knowledge_ids:
        raise KnowledgeTargetNotAllowedError(
            "API key scope does not allow knowledge_ids without a verified knowledge base"
        )
    if request.knowledge_base_ids:
        if any(not scope.allows(kb_id.strip()) for kb_id in request.knowledge_base_ids):
            raise KnowledgeTargetNotAllowedError(
                "API key scope does not allow one or more knowledge bases"
            )
        return tuple(resolved_knowledge_base_ids)

    return tuple(
        kb_id for kb_id in resolved_knowledge_base_ids if scope.allows(kb_id.strip())
    )


def resolve_knowledge_scope(
    request: KnowledgeScopeRequest,
    *,
    access: KnowledgeScopeAccess,
    api_key_scope: TenantAPIKeySearchScope | None = None,
) -> ResolvedKnowledgeScope:
    """Apply mention precedence, agent restrictions, and API-key filtering."""
    knowledge_base_ids = list(request.knowledge_base_ids)
    knowledge_ids = list(request.knowledge_ids)
    tag_scopes = list(request.tag_scopes)
    has_explicit_mention = bool(knowledge_base_ids or knowledge_ids or tag_scopes)
    agent = request.agent

    if (
        has_explicit_mention
        and agent is not None
        and request.session_tenant_id is not None
        and request.session_tenant_id != agent.tenant_id
    ):
        knowledge_base_ids, knowledge_ids, tag_scopes = _restrict_shared_agent_mentions(
            request, access
        )
    elif not has_explicit_mention and agent is not None:
        if agent.retrieve_only_when_mentioned:
            knowledge_base_ids = []
            knowledge_ids = []
            origin_kb_id = request.question_origin_knowledge_base_id.strip()
            if origin_kb_id and request.session_tenant_id is not None:
                allowed = set(_allowed_agent_kb_ids(access, agent, request.session_tenant_id))
                if origin_kb_id in allowed:
                    knowledge_base_ids = [origin_kb_id]
        else:
            knowledge_base_ids = list(
                _allowed_agent_kb_ids(access, agent, request.session_tenant_id)
            )

    filtered_knowledge_base_ids = _apply_api_key_scope(
        request,
        knowledge_base_ids,
        api_key_scope,
    )
    return ResolvedKnowledgeScope(
        knowledge_base_ids=filtered_knowledge_base_ids,
        knowledge_ids=tuple(knowledge_ids),
        tag_scopes=tuple(tag_scopes),
    )


__all__ = [
    "AgentKnowledgeScope",
    "KnowledgeScopeAccess",
    "KnowledgeScopeRequest",
    "KnowledgeTargetNotAllowedError",
    "ResolvedKnowledgeScope",
    "TagKnowledgeScope",
    "resolve_knowledge_scope",
]
