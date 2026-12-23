"""Resolve graph-capable agent targets before exposing graph tools."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any, Protocol

from rag_agentic.agent.knowledge_graph_tool import (
    GraphEvidenceScope,
    QueryKnowledgeGraphToolSet,
    TOOL_QUERY_KNOWLEDGE_GRAPH,
)
from rag_agentic.application.agent_knowledge_scope import KnowledgeBaseCapabilities
from rag_agentic.application.knowledge_graph_search import GraphSearchAuthorization, KnowledgeGraphSearchService
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_access import KnowledgeSearchAuthorizationContext
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService


logger = logging.getLogger(__name__)


class GraphToolKnowledgeBaseRepository(Protocol):
    """Look up KB metadata for targets already authorized by the host."""

    def get_knowledge_base(self, knowledge_base_id: str) -> Mapping[str, Any] | None: ...


def bind_knowledge_graph_for_agent_turn(
    knowledge_bases: GraphToolKnowledgeBaseRepository,
    graph_search: KnowledgeGraphSearchService,
    text_search: KnowledgeSearchService,
    graph_authorization: GraphSearchAuthorization,
    authorization_context: KnowledgeSearchAuthorizationContext,
    *,
    allowed_tool_names: Sequence[str],
    search_targets: Sequence[KnowledgeSearchTarget | None],
    graph_evidence_scope: GraphEvidenceScope | None = None,
) -> QueryKnowledgeGraphToolSet | None:
    """Expose graph queries only for allowlisted, verified graph KB scopes.

    Search targets are produced by the server's authorization flow. The KB
    lookup here confirms ownership and capability before any target is passed
    to the model-facing tool set.
    """
    if TOOL_QUERY_KNOWLEDGE_GRAPH not in allowed_tool_names:
        return None

    authorized_targets: list[KnowledgeSearchTarget] = []
    seen: set[tuple[Any, ...]] = set()
    for target in search_targets:
        if target is None or not target.has_retrieval_scope or target.tenant_id <= 0:
            continue
        try:
            record = knowledge_bases.get_knowledge_base(target.knowledge_base_id)
        except Exception:
            logger.warning(
                "knowledge graph KB capability lookup failed for %s",
                target.knowledge_base_id,
                exc_info=True,
            )
            continue
        if not isinstance(record, Mapping) or record.get("id") != target.knowledge_base_id:
            continue
        record_tenant_id = record.get("tenant_id")
        if type(record_tenant_id) is not int or record_tenant_id != target.tenant_id:
            continue
        if not KnowledgeBaseCapabilities.from_knowledge_base(record).graph:
            continue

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

    if not authorized_targets:
        return None
    return QueryKnowledgeGraphToolSet(
        knowledge_bases,
        graph_search,
        text_search,
        graph_authorization,
        authorization_context,
        search_targets=authorized_targets,
        graph_evidence_scope=graph_evidence_scope,
    )


__all__ = ["GraphToolKnowledgeBaseRepository", "bind_knowledge_graph_for_agent_turn"]
