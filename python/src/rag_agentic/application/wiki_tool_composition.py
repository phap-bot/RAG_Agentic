"""Resolve server-owned Wiki capabilities and compose an agent turn's tools."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from typing import Protocol

from rag_agentic.agent.wiki_scope import (
    KnowledgeTagLookup,
    WikiScope,
    WikiSearchTarget,
    build_wiki_scopes_from_search_targets,
)
from rag_agentic.agent.wiki_issue_tools import WikiIssueService
from rag_agentic.agent.wiki_flag_issue import (
    WikiFlagIssueService,
    WikiKnowledgeSourceService,
)
from rag_agentic.agent.wiki_write_page import WikiWritePageService
from rag_agentic.agent.wiki_delete_page import WikiDeletePageService
from rag_agentic.agent.wiki_replace_text import WikiReplaceTextService
from rag_agentic.agent.wiki_rename_page import WikiRenamePageService
from rag_agentic.agent.wiki_update_issue import WikiUpdateIssueService
from rag_agentic.agent.wiki_search import WikiPageSearchService, WikiRouteResolver
from rag_agentic.agent.wiki_read_page import WikiReadPageService
from rag_agentic.agent.wiki_tools import WikiToolSet, bind_wiki_tools


logger = logging.getLogger(__name__)


class WikiKnowledgeBaseRepository(Protocol):
    """Tenant-scoped capability lookup for a previously authorized target."""

    def get_wiki_capability(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, object] | None: ...


@dataclass(frozen=True, slots=True)
class WikiToolCapabilities:
    wiki_knowledge_base_ids: tuple[str, ...]
    scopes: tuple[WikiScope, ...]


def resolve_wiki_tool_capabilities(
    search_targets: Sequence[WikiSearchTarget],
    knowledge_bases: WikiKnowledgeBaseRepository,
) -> WikiToolCapabilities:
    """Port AgentService's Wiki capability filter and SearchTarget scope merge.

    Search targets are expected to have passed the host's access checks. Each
    KB is still read through a tenant-scoped repository lookup, and unresolved,
    deleted, malformed, or non-Wiki KBs fail closed and expose no tools.
    """
    candidate_ids: list[str] = []
    seen: set[str] = set()
    for target in search_targets:
        if target is None or target.tenant_id <= 0 or not target.knowledge_base_id:
            continue
        kb_id = target.knowledge_base_id
        if kb_id in seen:
            continue
        seen.add(kb_id)
        try:
            record = knowledge_bases.get_wiki_capability(target.tenant_id, kb_id)
        except Exception:
            logger.debug("failed to resolve Wiki capability for knowledge base %s", kb_id, exc_info=True)
            continue
        if not isinstance(record, Mapping) or record.get("id") != kb_id:
            continue
        record_tenant_id = record.get("tenant_id")
        if type(record_tenant_id) is not int or record_tenant_id != target.tenant_id:
            continue
        indexing = _indexing_strategy(record.get("indexing_strategy"))
        if indexing is not None and indexing.get("wiki_enabled") is True:
            candidate_ids.append(kb_id)

    wiki_ids = tuple(candidate_ids)
    scopes = build_wiki_scopes_from_search_targets(search_targets, wiki_ids)
    scoped_ids = tuple(scope.knowledge_base_id for scope in scopes)
    return WikiToolCapabilities(scoped_ids, scopes)


def bind_wiki_tools_for_agent_turn(
    search_service: WikiPageSearchService,
    read_service: WikiReadPageService,
    search_targets: Sequence[WikiSearchTarget],
    knowledge_bases: WikiKnowledgeBaseRepository,
    *,
    allowed_tool_names: Sequence[str],
    issue_service: WikiIssueService | None = None,
    flag_issue_service: WikiFlagIssueService | None = None,
    write_page_service: WikiWritePageService | None = None,
    delete_page_service: WikiDeletePageService | None = None,
    replace_text_service: WikiReplaceTextService | None = None,
    rename_page_service: WikiRenamePageService | None = None,
    update_issue_service: WikiUpdateIssueService | None = None,
    knowledge_source_service: WikiKnowledgeSourceService | None = None,
    route_resolver: WikiRouteResolver | None = None,
    get_knowledge_tags: KnowledgeTagLookup | None = None,
    output_budget: int = 24_000,
) -> WikiToolSet:
    """Resolve KB capability and scope before exposing tools to the model."""
    capabilities = resolve_wiki_tool_capabilities(search_targets, knowledge_bases)
    return bind_wiki_tools(
        search_service,
        read_service,
        capabilities.scopes,
        issue_service=issue_service,
        flag_issue_service=flag_issue_service,
        write_page_service=write_page_service,
        delete_page_service=delete_page_service,
        replace_text_service=replace_text_service,
        rename_page_service=rename_page_service,
        update_issue_service=update_issue_service,
        knowledge_source_service=knowledge_source_service,
        search_targets=search_targets,
        allowed_tool_names=allowed_tool_names,
        route_resolver=route_resolver,
        get_knowledge_tags=get_knowledge_tags,
        output_budget=output_budget,
    )


def _indexing_strategy(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        strategy = value
    elif isinstance(value, bytes):
        try:
            decoded = json.loads(value.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        strategy = decoded if isinstance(decoded, Mapping) else None
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return None
        strategy = decoded if isinstance(decoded, Mapping) else None
    else:
        return None
    if strategy is None:
        return None
    enabled = strategy.get("wiki_enabled", False)
    return strategy if type(enabled) is bool else None


__all__ = [
    "WikiKnowledgeBaseRepository",
    "WikiToolCapabilities",
    "bind_wiki_tools_for_agent_turn",
    "resolve_wiki_tool_capabilities",
]
