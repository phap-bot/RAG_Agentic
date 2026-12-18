"""SQL adapters for caller-aware agent knowledge scope resolution.

The queries mirror the Go repositories used by session QA: own KBs are scoped
to the agent tenant, shared KBs require active organization membership for
both source and caller, and document mentions are validated in the agent
tenant only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sqlalchemy import and_, select
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.agent_knowledge_scope import AgentKnowledgeBaseResolver
from rag_agentic.application.knowledge_search_access import SearchCaller
from rag_agentic.application.repository.knowledge_search import (
    KnowledgeSearchStorageError,
    knowledge_bases,
    search_knowledges,
)
from rag_agentic.application.repository.knowledge_search_access import (
    SQLKnowledgeBaseSharePermissionLookup,
    kb_shares,
    organizations,
    organization_tenant_members,
)


class SQLAgentKnowledgeBaseCatalog:
    """Load active own and organization-shared KBs for an agent resolver."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        share_permissions: SQLKnowledgeBaseSharePermissionLookup,
    ) -> None:
        self._sessions = sessions
        self._share_permissions = share_permissions

    def list_knowledge_bases(self, tenant_id: int) -> Sequence[Mapping[str, object]]:
        statement = select(knowledge_bases).where(
            knowledge_bases.c.tenant_id == tenant_id,
            knowledge_bases.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                return tuple(dict(row) for row in session.execute(statement).mappings())
        except Exception as exc:
            raise KnowledgeSearchStorageError("list agent knowledge bases") from exc

    def list_shared_knowledge_bases(
        self, tenant_id: int, tenant_role: str
    ) -> Sequence[Mapping[str, object]]:
        if tenant_id <= 0 or tenant_role not in {"viewer", "contributor", "admin", "owner"}:
            return ()

        source_member = organization_tenant_members.alias("scope_source_member")
        caller_member = organization_tenant_members.alias("scope_caller_member")
        statement = (
            select(knowledge_bases)
            .select_from(
                kb_shares.join(
                    knowledge_bases,
                    and_(
                        knowledge_bases.c.id == kb_shares.c.knowledge_base_id,
                        knowledge_bases.c.deleted_at.is_(None),
                    ),
                )
                .join(
                    organizations,
                    and_(
                        organizations.c.id == kb_shares.c.organization_id,
                        organizations.c.deleted_at.is_(None),
                    ),
                )
                .join(
                    source_member,
                    and_(
                        source_member.c.organization_id == kb_shares.c.organization_id,
                        source_member.c.tenant_id == kb_shares.c.source_tenant_id,
                    ),
                )
                .join(
                    caller_member,
                    and_(
                        caller_member.c.organization_id == kb_shares.c.organization_id,
                        caller_member.c.tenant_id == tenant_id,
                    ),
                )
            )
            .where(
                kb_shares.c.deleted_at.is_(None),
                kb_shares.c.source_tenant_id != tenant_id,
            )
            .order_by(kb_shares.c.id)
        )
        try:
            with self._sessions() as session:
                rows = session.execute(statement).mappings().all()
        except Exception as exc:
            raise KnowledgeSearchStorageError("list shared agent knowledge bases") from exc

        # Go's service deduplicates a KB shared through multiple organizations.
        # Keep only rows for which the permission lookup computes a viewer-level
        # effective grant after the tenant role cap is applied.
        allowed: dict[str, Mapping[str, object]] = {}
        for row in rows:
            kb_id = str(row["id"])
            if kb_id in allowed:
                continue
            try:
                role = self._share_permissions.effective_role_for(
                    kb_id, tenant_id, tenant_role
                )
            except Exception:
                continue
            if role is not None:
                allowed[kb_id] = dict(row)
        return tuple(allowed.values())


class SQLKnowledgeScopeAccess:
    """Compose agent KB policy with tenant-scoped document validation."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        caller: SearchCaller,
        share_permissions: SQLKnowledgeBaseSharePermissionLookup | None = None,
    ) -> None:
        self._sessions = sessions
        permissions = share_permissions or SQLKnowledgeBaseSharePermissionLookup(sessions)
        catalog = SQLAgentKnowledgeBaseCatalog(sessions, permissions)
        self._agent_resolver = AgentKnowledgeBaseResolver(catalog, caller)

    def resolve_agent_knowledge_base_ids(self, agent, session_tenant_id: int) -> tuple[str, ...]:
        return self._agent_resolver.resolve_agent_knowledge_base_ids(agent, session_tenant_id)

    def get_knowledge_batch(
        self, tenant_id: int, knowledge_ids: Sequence[str]
    ) -> Sequence[Mapping[str, object]]:
        if not knowledge_ids:
            return ()
        statement = select(
            search_knowledges.c.id,
            search_knowledges.c.knowledge_base_id,
        ).where(
            search_knowledges.c.tenant_id == tenant_id,
            search_knowledges.c.id.in_(tuple(dict.fromkeys(knowledge_ids))),
            search_knowledges.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                return tuple(dict(row) for row in session.execute(statement).mappings())
        except Exception as exc:
            raise KnowledgeSearchStorageError("validate agent document mentions") from exc


__all__ = ["SQLAgentKnowledgeBaseCatalog", "SQLKnowledgeScopeAccess"]
