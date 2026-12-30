"""Resolve agent KB selection and tool-compatible knowledge-base capabilities.

Ports the policy in ``internal/agent/tools/capabilities.go`` and
``sessionService.resolveKnowledgeBasesFromAgent``. Repository access remains a
small catalog protocol so authorization and tenant scoping stay in adapters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any, Protocol

from rag_agentic.application.knowledge_scope_resolution import AgentKnowledgeScope
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_access import SearchCaller


_logger = logging.getLogger(__name__)
CAP_VECTOR = "vector"
CAP_KEYWORD = "keyword"
CAP_WIKI = "wiki"
CAP_GRAPH = "graph"
CAP_FAQ = "faq"


@dataclass(frozen=True, slots=True)
class KnowledgeBaseCapabilities:
    vector: bool = False
    keyword: bool = False
    wiki: bool = False
    graph: bool = False
    faq: bool = False

    def exposes(self, capability: str) -> bool:
        return getattr(self, capability, False) is True

    @classmethod
    def from_knowledge_base(
        cls, knowledge_base: Mapping[str, Any]
    ) -> KnowledgeBaseCapabilities:
        """Compute flags using Go's ``KnowledgeBase.Capabilities`` defaults."""
        declared = knowledge_base.get("capabilities")
        if isinstance(declared, Mapping):
            return cls(
                vector=declared.get(CAP_VECTOR) is True,
                keyword=declared.get(CAP_KEYWORD) is True,
                wiki=declared.get(CAP_WIKI) is True,
                graph=declared.get(CAP_GRAPH) is True,
                faq=declared.get(CAP_FAQ) is True,
            )

        indexing = knowledge_base.get("indexing_strategy")
        if not isinstance(indexing, Mapping):
            indexing = {}
        strategy_keys = (
            "vector_enabled",
            "keyword_enabled",
            "wiki_enabled",
            "graph_enabled",
        )
        # Go's JSON scanner falls back to the legacy vector+keyword defaults
        # if the stored strategy is absent, invalid, or the all-zero struct.
        valid_strategy = all(
            key not in indexing or type(indexing[key]) is bool
            for key in strategy_keys
        )
        zero_strategy = not any(indexing.get(key) is True for key in strategy_keys)
        if not valid_strategy or zero_strategy:
            vector_enabled = keyword_enabled = True
            wiki_enabled = False
        else:
            vector_enabled = indexing.get("vector_enabled") is True
            keyword_enabled = indexing.get("keyword_enabled") is True
            wiki_enabled = indexing.get("wiki_enabled") is True

        extract = knowledge_base.get("extract_config")
        extract_enabled = isinstance(extract, Mapping) and extract.get("enabled") is True
        graph_enabled = extract_enabled and (
            indexing.get("graph_enabled") is True or "graph_enabled" not in indexing
        )
        return cls(
            vector=vector_enabled,
            keyword=keyword_enabled,
            wiki=wiki_enabled,
            graph=graph_enabled,
            faq=str(knowledge_base.get("type") or "") == "faq",
        )


@dataclass(frozen=True, slots=True)
class ToolCapabilityRequirement:
    any_of: tuple[str, ...] = ()
    all_of: tuple[str, ...] = ()
    consumes_files: bool = False
    auxiliary: bool = False


def agent_has_knowledge_scope(
    knowledge_base_ids: Sequence[str] | None,
    knowledge_ids: Sequence[str] | None,
    search_targets: Sequence[KnowledgeSearchTarget | None] | None,
) -> bool:
    """Match Go's agent retrieval-scope check, including tag-only targets."""
    if any(knowledge_base_ids or ()) or any(knowledge_ids or ()):
        return True
    return any(
        target is not None and target.has_retrieval_scope
        for target in search_targets or ()
    )


def knowledge_base_scopes_for_prompt(
    knowledge_base_ids: Sequence[str] | None,
    search_targets: Sequence[KnowledgeSearchTarget | None] | None,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Return prompt KB IDs and source tenants from resolved search targets."""
    targets = tuple(target for target in search_targets or () if target is not None)
    tenant_by_id: dict[str, int] = {}
    target_ids: list[str] = []
    seen: set[str] = set()
    for target in targets:
        if not target.knowledge_base_id:
            continue
        tenant_by_id[target.knowledge_base_id] = target.tenant_id
        if target.knowledge_base_id not in seen:
            seen.add(target.knowledge_base_id)
            target_ids.append(target.knowledge_base_id)

    explicit_ids = tuple(knowledge_base_ids or ())
    return (explicit_ids or tuple(target_ids)), tenant_by_id


def agent_knowledge_base_ids_for_engine(
    knowledge_base_ids: Sequence[str] | None,
    search_targets: Sequence[KnowledgeSearchTarget | None] | None,
) -> tuple[str, ...]:
    """Union prompt scope and all resolved targets in stable first-seen order."""
    prompt_ids, _ = knowledge_base_scopes_for_prompt(knowledge_base_ids, search_targets)
    target_ids = (
        target.knowledge_base_id
        for target in search_targets or ()
        if target is not None and target.knowledge_base_id
    )
    return tuple(dict.fromkeys((*prompt_ids, *target_ids)))


@dataclass(frozen=True, slots=True)
class KnowledgeBaseCapabilityFilter:
    """A Go-compatible any-of filter over the supported KB capabilities."""

    any_of: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.any_of

    def accepts(self, capabilities: KnowledgeBaseCapabilities) -> bool:
        return self.is_empty or any(capabilities.exposes(item) for item in self.any_of)


_DOCUMENT_READER_REQUIREMENT = ToolCapabilityRequirement(
    any_of=(CAP_VECTOR, CAP_KEYWORD, CAP_WIKI),
    consumes_files=True,
    auxiliary=True,
)

TOOL_CAPABILITY_REQUIREMENTS: Mapping[str, ToolCapabilityRequirement] = {
    "thinking": ToolCapabilityRequirement(),
    "todo_write": ToolCapabilityRequirement(),
    "ask_user": ToolCapabilityRequirement(),
    "search_knowledge": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "read_document": _DOCUMENT_READER_REQUIREMENT,
    "list_documents": _DOCUMENT_READER_REQUIREMENT,
    "query_knowledge_graph": ToolCapabilityRequirement(
        all_of=(CAP_GRAPH,), consumes_files=True
    ),
    "database_query": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "knowledge_search": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "grep_chunks": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "list_knowledge_chunks": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "get_document_info": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "wiki_search": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_read_page": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_read_source_doc": _DOCUMENT_READER_REQUIREMENT,
    "wiki_flag_issue": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_write_page": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_replace_text": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_rename_page": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_delete_page": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_read_issue": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "wiki_update_issue": ToolCapabilityRequirement(all_of=(CAP_WIKI,)),
    "data_analysis": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
    "data_schema": ToolCapabilityRequirement(
        any_of=(CAP_VECTOR, CAP_KEYWORD), consumes_files=True
    ),
}


def _ordered_union(*groups: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for group in groups for item in group))


def derive_kb_filter_from_tools(
    allowed_tools: Sequence[str],
) -> KnowledgeBaseCapabilityFilter:
    """Derive a filter, using auxiliary tools only when no primary applies."""
    primary: list[str] = []
    auxiliary: list[str] = []
    for tool_name in allowed_tools:
        requirement = TOOL_CAPABILITY_REQUIREMENTS.get(tool_name)
        if requirement is None:
            continue
        target = auxiliary if requirement.auxiliary else primary
        target.extend(requirement.any_of)
        target.extend(requirement.all_of)
    return KnowledgeBaseCapabilityFilter(_ordered_union(primary or auxiliary))


def derive_kb_filter_for_agent(
    agent_mode: str,
    allowed_tools: Sequence[str],
) -> KnowledgeBaseCapabilityFilter:
    """Combine implicit mode constraints with explicit tool requirements."""
    implicit = (CAP_VECTOR, CAP_KEYWORD) if agent_mode == "quick-answer" else ()
    tool_filter = derive_kb_filter_from_tools(allowed_tools)
    return KnowledgeBaseCapabilityFilter(_ordered_union(implicit, tool_filter.any_of))


def knowledge_base_satisfies_agent_requirements(
    knowledge_base: Mapping[str, Any],
    agent_mode: str,
    allowed_tools: Sequence[str],
) -> bool:
    capabilities = KnowledgeBaseCapabilities.from_knowledge_base(knowledge_base)
    return derive_kb_filter_for_agent(agent_mode, allowed_tools).accepts(capabilities)


class AgentKnowledgeBaseCatalog(Protocol):
    """Tenant-scoped catalog for own and organization-shared KBs."""

    def list_knowledge_bases(self, tenant_id: int) -> Sequence[Mapping[str, Any]]: ...

    def list_shared_knowledge_bases(
        self, tenant_id: int, tenant_role: str
    ) -> Sequence[Mapping[str, Any]]: ...


class AgentKnowledgeBaseResolver:
    """Resolve all/selected/none scopes with Go's capability and share rules."""

    def __init__(
        self,
        catalog: AgentKnowledgeBaseCatalog,
        caller: SearchCaller,
    ) -> None:
        self._catalog = catalog
        self._caller = caller

    def resolve(
        self,
        agent: AgentKnowledgeScope,
        session_tenant_id: int,
    ) -> tuple[str, ...]:
        mode = agent.selection_mode
        if mode == "none":
            return ()
        if mode != "all":
            # "selected" and the unset legacy mode both use configured IDs.
            return tuple(agent.knowledge_base_ids)

        capability_filter = derive_kb_filter_for_agent(
            agent.agent_mode, agent.allowed_tools
        )

        def accepts(row: Mapping[str, Any]) -> bool:
            return capability_filter.accepts(
                KnowledgeBaseCapabilities.from_knowledge_base(row)
            )

        selected: list[str] = []
        seen: set[str] = set()
        try:
            own_knowledge_bases = self._catalog.list_knowledge_bases(agent.tenant_id)
        except Exception:
            _logger.warning("agent knowledge-base listing failed agent_tenant=%s", agent.tenant_id, exc_info=True)
            own_knowledge_bases = ()
        for knowledge_base in own_knowledge_bases:
            knowledge_base_id = str(knowledge_base.get("id") or "")
            if not knowledge_base_id or not accepts(knowledge_base):
                continue
            selected.append(knowledge_base_id)
            seen.add(knowledge_base_id)

        is_shared_agent = session_tenant_id != 0 and session_tenant_id != agent.tenant_id
        if is_shared_agent:
            return tuple(selected)
        if not self._caller.user_id:
            return tuple(selected)

        try:
            shared_knowledge_bases = self._catalog.list_shared_knowledge_bases(
                self._caller.tenant_id, self._caller.tenant_role
            )
        except Exception:
            _logger.warning(
                "shared agent knowledge-base listing failed caller_tenant=%s",
                self._caller.tenant_id,
                exc_info=True,
            )
            return tuple(selected)
        for knowledge_base in shared_knowledge_bases:
            knowledge_base_id = str(knowledge_base.get("id") or "")
            if (
                not knowledge_base_id
                or knowledge_base_id in seen
                or not accepts(knowledge_base)
            ):
                continue
            selected.append(knowledge_base_id)
            seen.add(knowledge_base_id)
        return tuple(selected)

    def resolve_agent_knowledge_base_ids(
        self, agent: AgentKnowledgeScope, session_tenant_id: int
    ) -> tuple[str, ...]:
        """Adapter-shaped method for ``KnowledgeScopeAccess`` composition."""
        return self.resolve(agent, session_tenant_id)


__all__ = [
    "AgentKnowledgeBaseCatalog",
    "AgentKnowledgeBaseResolver",
    "CAP_FAQ",
    "CAP_GRAPH",
    "CAP_KEYWORD",
    "CAP_VECTOR",
    "CAP_WIKI",
    "KnowledgeBaseCapabilities",
    "KnowledgeBaseCapabilityFilter",
    "TOOL_CAPABILITY_REQUIREMENTS",
    "ToolCapabilityRequirement",
    "agent_has_knowledge_scope",
    "agent_knowledge_base_ids_for_engine",
    "derive_kb_filter_for_agent",
    "derive_kb_filter_from_tools",
    "knowledge_base_satisfies_agent_requirements",
    "knowledge_base_scopes_for_prompt",
]
