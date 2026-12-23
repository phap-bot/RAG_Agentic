"""Resolve and bind the database query tool for one authorized agent turn."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any, Protocol

from rag_agentic.agent.database_query_tool import (
    DatabaseQueryToolSet,
    TOOL_DATABASE_QUERY,
)
from rag_agentic.application.agent_knowledge_scope import KnowledgeBaseCapabilities
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget


logger = logging.getLogger(__name__)


class DatabaseQueryKnowledgeBaseRepository(Protocol):
    """Read KB capability metadata for already authorized search targets."""

    def get_knowledge_bases_by_ids_only(
        self, knowledge_base_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...


def bind_database_query_for_agent_turn(
    session_factory: Any,
    knowledge_bases: DatabaseQueryKnowledgeBaseRepository,
    *,
    tenant_id: int,
    allowed_tool_names: Sequence[str],
    search_targets: Sequence[KnowledgeSearchTarget | None],
) -> DatabaseQueryToolSet | None:
    """Bind database SQL only when allowlist and resolved KB capability permit it.

    ``search_targets`` must come from the server's tenant and share
    authorization flow. This function verifies each target against stored KB
    ownership before passing it to the SQL tool; model arguments never supply
    tenant, KB, or document scope.
    """
    if TOOL_DATABASE_QUERY not in allowed_tool_names:
        return None

    candidate_targets = tuple(
        target
        for target in search_targets
        if target is not None and target.has_retrieval_scope and target.tenant_id > 0
    )
    if not candidate_targets:
        return None

    knowledge_base_ids = tuple(
        dict.fromkeys(target.knowledge_base_id for target in candidate_targets)
    )
    try:
        rows = knowledge_bases.get_knowledge_bases_by_ids_only(knowledge_base_ids)
    except Exception:
        logger.warning("database query KB capability lookup failed", exc_info=True)
        return None

    records = {
        str(row.get("id") or ""): row
        for row in rows
        if isinstance(row, Mapping) and row.get("id")
    }
    authorized_targets: list[KnowledgeSearchTarget] = []
    vector = False
    keyword = False
    seen: set[tuple[Any, ...]] = set()
    for target in candidate_targets:
        record = records.get(target.knowledge_base_id)
        if record is None:
            continue
        record_tenant_id = record.get("tenant_id")
        if type(record_tenant_id) is not int or record_tenant_id != target.tenant_id:
            continue
        capabilities = KnowledgeBaseCapabilities.from_knowledge_base(record)
        vector = vector or capabilities.vector
        keyword = keyword or capabilities.keyword
        key = (
            target.knowledge_base_id,
            target.tenant_id,
            target.target_type,
            target.knowledge_ids,
            target.tag_ids,
            target.scope_tag_ids,
        )
        if key not in seen:
            seen.add(key)
            authorized_targets.append(target)

    if not authorized_targets or not (vector or keyword):
        return None
    return DatabaseQueryToolSet(
        session_factory,
        tenant_id=tenant_id,
        search_targets=authorized_targets,
    )


__all__ = [
    "DatabaseQueryKnowledgeBaseRepository",
    "bind_database_query_for_agent_turn",
]
