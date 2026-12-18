"""Create scoped Wiki maintenance issues from agent reported evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import (
    WikiScope,
    WikiSearchTarget,
    build_wiki_scopes_from_search_targets,
    page_passes_wiki_scope,
)
from rag_agentic.agent.wiki_search import (
    KnowledgeTagLookup,
    WikiPageRouteService,
    WikiRouteResolver,
    resolve_unique_wiki_page,
)
from rag_agentic.agent.wiki_validation import normalize_and_validate_wiki_slug
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_FLAG_ISSUE = "wiki_flag_issue"
ISSUE_TYPES = ("mixed_entities", "contradictory_facts", "out_of_date", "other")
_DESCRIPTION = (
    "Flag a wiki page that contains errors, mixed entities, or outdated information. "
    "This creates a pending maintenance issue for human review. Use the page slug from "
    "wiki_search or wiki_read_page; optionally include suspected source document IDs "
    "from the page's sources block."
)
_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_base_id": {"type": "string", "description": "Optional in-scope KB ID to disambiguate a slug."},
        "slug": {"type": "string", "description": "Wiki page slug.", "minLength": 1},
        "issue_type": {"type": "string", "enum": list(ISSUE_TYPES)},
        "description": {"type": "string", "minLength": 1},
        "suspected_knowledge_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["slug", "issue_type", "description"],
    "additionalProperties": False,
}


class WikiFlagIssueService(WikiPageRouteService, Protocol):
    def create_issue(self, issue: Mapping[str, Any]) -> Any: ...


class WikiKnowledgeSourceService(Protocol):
    def get_knowledge_by_id_only(self, knowledge_id: str) -> Mapping[str, Any] | None: ...


class WikiFlagIssueTool:
    """Validate a page and source documents before recording a pending issue."""

    def __init__(
        self,
        wiki_service: WikiFlagIssueService,
        wiki_knowledge_base_ids: Sequence[str],
        *,
        route_resolver: WikiRouteResolver | None = None,
        knowledge_service: WikiKnowledgeSourceService | None = None,
        search_targets: Sequence[WikiSearchTarget] = (),
        get_knowledge_tags: KnowledgeTagLookup | None = None,
    ) -> None:
        self._wiki_service = wiki_service
        self._wiki_knowledge_base_ids = tuple(dict.fromkeys(
            kb_id for kb_id in wiki_knowledge_base_ids if kb_id
        ))
        self.routes = route_resolver or WikiRouteResolver()
        self._knowledge_service = knowledge_service
        self._search_targets = tuple(search_targets)
        self._get_knowledge_tags = get_knowledge_tags

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Invalid parameters: {exc}")
        try:
            requested_kb = _optional_string(params, "knowledge_base_id").strip()
            raw_slug = _required_string(params, "slug")
            issue_type = _required_string(params, "issue_type")
            description = _required_string(params, "description")
            raw_suspected = params.get("suspected_knowledge_ids", [])
            if raw_suspected is None:
                raw_suspected = []
            if not isinstance(raw_suspected, list) or any(not isinstance(item, str) for item in raw_suspected):
                raise ValueError("suspected_knowledge_ids must be an array of strings")
            if issue_type not in ISSUE_TYPES:
                raise ValueError("issue_type must be one of: " + ", ".join(ISSUE_TYPES))
            slug = normalize_and_validate_wiki_slug(raw_slug)
        except ValueError as exc:
            return ToolResult(success=False, error=str(exc))

        if not self._wiki_knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available for issue tracking")
        kb_ids = self._mutation_knowledge_bases(requested_kb)
        if isinstance(kb_ids, str):
            return ToolResult(success=False, error=kb_ids)

        try:
            page, kb_id = resolve_unique_wiki_page(
                self._wiki_service, slug, tuple(WikiScope(item) for item in kb_ids), self.routes
            )
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))

        try:
            suspected_ids = self._resolve_suspected_knowledge_ids(raw_suspected)
        except (RuntimeError, ValueError) as exc:
            return ToolResult(success=False, error=f"Invalid suspected_knowledge_ids: {exc}")

        issue = {
            "tenant_id": _integer(page.get("tenant_id")),
            "knowledge_base_id": kb_id,
            "slug": slug,
            "issue_type": issue_type,
            "description": description,
            "suspected_knowledge_ids": suspected_ids,
            "reported_by": "wiki-researcher-agent",
            "status": "pending",
        }
        try:
            self._wiki_service.create_issue(issue)
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to create issue: {exc}")
        return ToolResult(
            success=True,
            output=(
                f"Successfully flagged issue for {slug}. "
                "A maintenance ticket has been created for review."
            ),
        )

    def _mutation_knowledge_bases(self, requested_kb: str) -> tuple[str, ...] | str:
        if not requested_kb:
            return self._wiki_knowledge_base_ids
        if requested_kb not in self._wiki_knowledge_base_ids:
            return (
                f"knowledge base {requested_kb} is not within the current writable wiki scope"
            )
        return (requested_kb,)

    def _resolve_suspected_knowledge_ids(self, refs: Sequence[str]) -> list[str]:
        if not refs:
            return []
        if self._knowledge_service is None:
            raise RuntimeError("knowledge service is unavailable")
        target_kb_ids = tuple(dict.fromkeys(
            target.knowledge_base_id
            for target in self._search_targets
            if target is not None and target.knowledge_base_id
        ))
        scopes = build_wiki_scopes_from_search_targets(self._search_targets, target_kb_ids)
        scopes_by_kb = {scope.knowledge_base_id: scope for scope in scopes}
        resolved: list[str] = []
        seen: set[str] = set()
        for ref in refs:
            knowledge_id = ref.split("|", 1)[0].strip()
            if not knowledge_id or knowledge_id in seen:
                continue
            seen.add(knowledge_id)
            try:
                knowledge = self._knowledge_service.get_knowledge_by_id_only(knowledge_id)
            except Exception as exc:
                raise RuntimeError(f"document {knowledge_id} not found: {exc}") from exc
            if not isinstance(knowledge, Mapping) or not _string(knowledge.get("id")):
                raise RuntimeError(f"document {knowledge_id} not found: empty result")
            actual_id = _string(knowledge.get("id"))
            if actual_id != knowledge_id:
                raise RuntimeError(
                    f"document lookup for {knowledge_id} returned mismatched id {actual_id}"
                )
            kb_id = _string(knowledge.get("knowledge_base_id"))
            scope = scopes_by_kb.get(kb_id)
            if scope is None:
                raise RuntimeError(f"knowledge base {kb_id} is not within the current Agent scope")
            page = {"page_type": "concept", "source_refs": [actual_id]}
            try:
                allowed = page_passes_wiki_scope(page, scope, self._get_knowledge_tags)
            except Exception as exc:
                raise RuntimeError(f"failed to validate document scope: {exc}") from exc
            if not allowed:
                raise RuntimeError(f"document {actual_id} is not within the current @mention scope")
            resolved.append(actual_id)
        return resolved


def wiki_flag_issue_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_FLAG_ISSUE, _DESCRIPTION, _PARAMETERS))]


class WikiFlagIssueToolSet:
    def __init__(
        self,
        wiki_service: WikiFlagIssueService,
        wiki_knowledge_base_ids: Sequence[str],
        *,
        route_resolver: WikiRouteResolver | None = None,
        knowledge_service: WikiKnowledgeSourceService | None = None,
        search_targets: Sequence[WikiSearchTarget] = (),
        get_knowledge_tags: KnowledgeTagLookup | None = None,
    ) -> None:
        self.tool = WikiFlagIssueTool(
            wiki_service,
            wiki_knowledge_base_ids,
            route_resolver=route_resolver,
            knowledge_service=knowledge_service,
            search_targets=search_targets,
            get_knowledge_tags=get_knowledge_tags,
        )
        if wiki_knowledge_base_ids:
            self.definitions = wiki_flag_issue_tool_definitions()
            self.handlers = {TOOL_WIKI_FLAG_ISSUE: _WikiFlagIssueHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiFlagIssueHandler:
    def __init__(self, tool: WikiFlagIssueTool) -> None:
        self.tool = tool

    def execute_with_context(
        self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext
    ) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki issue creation cancelled")
        return self.tool.execute(arguments)


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("parameters must be an object")
    return arguments


def _required_string(params: Mapping[str, Any], name: str) -> str:
    value = params.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required")
    return value.strip()


def _optional_string(params: Mapping[str, Any], name: str) -> str:
    value = params.get(name, "")
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _integer(value: Any) -> int:
    return value if type(value) is int else 0


__all__ = [
    "ISSUE_TYPES",
    "TOOL_WIKI_FLAG_ISSUE",
    "WikiFlagIssueService",
    "WikiFlagIssueTool",
    "WikiFlagIssueToolSet",
    "WikiKnowledgeSourceService",
    "wiki_flag_issue_tool_definitions",
]
