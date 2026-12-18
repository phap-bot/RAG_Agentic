"""Compose the per-turn wiki tools around one authorized scope and route cache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from rag_agentic.agent.wiki_read_page import (
    DEFAULT_MAX_TOOL_OUTPUT,
    WikiReadPageService,
    WikiReadPageToolSet,
    bind_wiki_read_page_tools,
)
from rag_agentic.agent.wiki_scope import (
    KnowledgeTagLookup,
    WikiScope,
    WikiSearchTarget,
    build_wiki_scopes_from_search_targets,
)
from rag_agentic.agent.wiki_issue_tools import (
    WikiIssueService,
    WikiReadIssueToolSet,
)
from rag_agentic.agent.wiki_flag_issue import (
    WikiFlagIssueService,
    WikiFlagIssueToolSet,
    WikiKnowledgeSourceService,
)
from rag_agentic.agent.wiki_delete_page import WikiDeletePageService, WikiDeletePageToolSet
from rag_agentic.agent.wiki_replace_text import WikiReplaceTextService, WikiReplaceTextToolSet
from rag_agentic.agent.wiki_rename_page import WikiRenamePageService, WikiRenamePageToolSet
from rag_agentic.agent.wiki_update_issue import WikiUpdateIssueService, WikiUpdateIssueToolSet
from rag_agentic.agent.wiki_write_page import WikiWritePageService, WikiWritePageToolSet
from rag_agentic.agent.wiki_search import (
    WikiPageSearchService,
    WikiRouteResolver,
    WikiSearchToolSet,
    bind_wiki_search_tools,
)
from rag_agentic.models.api import Tool


class WikiAgentService(WikiPageSearchService, WikiReadPageService, Protocol):
    """Storage capabilities required by the Python wiki agent tools."""


class WikiToolSet:
    """One runtime registration for scoped wiki search and page reading."""

    def __init__(
        self,
        search_service: WikiPageSearchService,
        read_service: WikiReadPageService,
        scopes: Sequence[WikiScope],
        *,
        issue_service: WikiIssueService | None = None,
        flag_issue_service: WikiFlagIssueService | None = None,
        write_page_service: WikiWritePageService | None = None,
        delete_page_service: WikiDeletePageService | None = None,
        replace_text_service: WikiReplaceTextService | None = None,
        rename_page_service: WikiRenamePageService | None = None,
        update_issue_service: WikiUpdateIssueService | None = None,
        knowledge_source_service: WikiKnowledgeSourceService | None = None,
        search_targets: Sequence[WikiSearchTarget] = (),
        route_resolver: WikiRouteResolver | None = None,
        get_knowledge_tags: KnowledgeTagLookup | None = None,
        output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
        allowed_tool_names: Sequence[str] | None = None,
    ) -> None:
        self.scopes = tuple(scopes)
        self.routes = route_resolver or WikiRouteResolver()
        self.search_tools: WikiSearchToolSet = bind_wiki_search_tools(
            search_service,
            self.scopes,
            route_resolver=self.routes,
            get_knowledge_tags=get_knowledge_tags,
            output_budget=output_budget,
        )
        self.read_tools: WikiReadPageToolSet = bind_wiki_read_page_tools(
            read_service,
            self.scopes,
            route_resolver=self.routes,
            get_knowledge_tags=get_knowledge_tags,
            output_budget=output_budget,
        )
        self.issue_tools: WikiReadIssueToolSet | None = None
        if issue_service is not None:
            self.issue_tools = WikiReadIssueToolSet(issue_service, self.scopes)
        self.update_issue_tools: WikiUpdateIssueToolSet | None = None
        if update_issue_service is not None:
            self.update_issue_tools = WikiUpdateIssueToolSet(update_issue_service, self.scopes)
        self.flag_issue_tools: WikiFlagIssueToolSet | None = None
        if flag_issue_service is not None:
            self.flag_issue_tools = WikiFlagIssueToolSet(
                flag_issue_service,
                [scope.knowledge_base_id for scope in self.scopes],
                route_resolver=self.routes,
                knowledge_service=knowledge_source_service,
                search_targets=search_targets,
                get_knowledge_tags=get_knowledge_tags,
            )
        self.write_page_tools: WikiWritePageToolSet | None = None
        if write_page_service is not None:
            self.write_page_tools = WikiWritePageToolSet(
                write_page_service,
                [scope.knowledge_base_id for scope in self.scopes],
                route_resolver=self.routes,
                knowledge_service=knowledge_source_service,
                search_targets=search_targets,
                get_knowledge_tags=get_knowledge_tags,
            )
        self.delete_page_tools: WikiDeletePageToolSet | None = None
        if delete_page_service is not None:
            self.delete_page_tools = WikiDeletePageToolSet(
                delete_page_service,
                [scope.knowledge_base_id for scope in self.scopes],
                route_resolver=self.routes,
            )
        self.replace_text_tools: WikiReplaceTextToolSet | None = None
        if replace_text_service is not None:
            self.replace_text_tools = WikiReplaceTextToolSet(
                replace_text_service,
                [scope.knowledge_base_id for scope in self.scopes],
                route_resolver=self.routes,
                knowledge_service=knowledge_source_service,
                search_targets=search_targets,
                get_knowledge_tags=get_knowledge_tags,
            )
        self.rename_page_tools: WikiRenamePageToolSet | None = None
        if rename_page_service is not None:
            self.rename_page_tools = WikiRenamePageToolSet(
                rename_page_service,
                [scope.knowledge_base_id for scope in self.scopes],
                route_resolver=self.routes,
            )
        self.definitions: list[Tool] = [
            *self.search_tools.definitions,
            *self.read_tools.definitions,
        ]
        self.handlers: dict[str, Any] = {
            **self.search_tools.handlers,
            **self.read_tools.handlers,
        }
        if self.issue_tools is not None:
            self.definitions.extend(self.issue_tools.definitions)
            self.handlers.update(self.issue_tools.handlers)
        if self.update_issue_tools is not None:
            self.definitions.extend(self.update_issue_tools.definitions)
            self.handlers.update(self.update_issue_tools.handlers)
        if self.flag_issue_tools is not None:
            self.definitions.extend(self.flag_issue_tools.definitions)
            self.handlers.update(self.flag_issue_tools.handlers)
        if self.write_page_tools is not None:
            self.definitions.extend(self.write_page_tools.definitions)
            self.handlers.update(self.write_page_tools.handlers)
        if self.delete_page_tools is not None:
            self.definitions.extend(self.delete_page_tools.definitions)
            self.handlers.update(self.delete_page_tools.handlers)
        if self.replace_text_tools is not None:
            self.definitions.extend(self.replace_text_tools.definitions)
            self.handlers.update(self.replace_text_tools.handlers)
        if self.rename_page_tools is not None:
            self.definitions.extend(self.rename_page_tools.definitions)
            self.handlers.update(self.rename_page_tools.handlers)
        if allowed_tool_names is not None:
            allowed = set(allowed_tool_names)
            self.definitions = [
                tool for tool in self.definitions if tool.function.name in allowed
            ]
            self.handlers = {
                name: handler for name, handler in self.handlers.items() if name in allowed
            }


def bind_wiki_tools(
    search_service: WikiPageSearchService,
    read_service: WikiReadPageService,
    scopes: Sequence[WikiScope],
    *,
    issue_service: WikiIssueService | None = None,
    flag_issue_service: WikiFlagIssueService | None = None,
    write_page_service: WikiWritePageService | None = None,
    delete_page_service: WikiDeletePageService | None = None,
    replace_text_service: WikiReplaceTextService | None = None,
    rename_page_service: WikiRenamePageService | None = None,
    update_issue_service: WikiUpdateIssueService | None = None,
    knowledge_source_service: WikiKnowledgeSourceService | None = None,
    search_targets: Sequence[WikiSearchTarget] = (),
    route_resolver: WikiRouteResolver | None = None,
    get_knowledge_tags: KnowledgeTagLookup | None = None,
    output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
    allowed_tool_names: Sequence[str] | None = None,
) -> WikiToolSet:
    """Bind all current wiki agent tools to already resolved turn scopes."""
    return WikiToolSet(
        search_service,
        read_service,
        scopes,
        issue_service=issue_service,
        flag_issue_service=flag_issue_service,
        write_page_service=write_page_service,
        delete_page_service=delete_page_service,
        replace_text_service=replace_text_service,
        rename_page_service=rename_page_service,
        update_issue_service=update_issue_service,
        knowledge_source_service=knowledge_source_service,
        search_targets=search_targets,
        route_resolver=route_resolver,
        get_knowledge_tags=get_knowledge_tags,
        output_budget=output_budget,
        allowed_tool_names=allowed_tool_names,
    )


def bind_wiki_tools_from_targets(
    search_service: WikiPageSearchService,
    read_service: WikiReadPageService,
    search_targets: Sequence[WikiSearchTarget],
    wiki_knowledge_base_ids: Sequence[str],
    *,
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
    output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
    allowed_tool_names: Sequence[str] | None = None,
) -> WikiToolSet:
    """Resolve authorized per-turn wiki scopes once, then compose tool handlers."""
    scopes = build_wiki_scopes_from_search_targets(
        search_targets, wiki_knowledge_base_ids
    )
    return bind_wiki_tools(
        search_service,
        read_service,
        scopes,
        issue_service=issue_service,
        flag_issue_service=flag_issue_service,
        write_page_service=write_page_service,
        delete_page_service=delete_page_service,
        replace_text_service=replace_text_service,
        rename_page_service=rename_page_service,
        update_issue_service=update_issue_service,
        knowledge_source_service=knowledge_source_service,
        search_targets=search_targets,
        route_resolver=route_resolver,
        get_knowledge_tags=get_knowledge_tags,
        output_budget=output_budget,
        allowed_tool_names=allowed_tool_names,
    )


__all__ = [
    "WikiAgentService",
    "WikiToolSet",
    "bind_wiki_tools",
    "bind_wiki_tools_from_targets",
]
