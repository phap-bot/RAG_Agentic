"""Delete a scoped Wiki page and remove links that would become dangling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.agent.wiki_search import (
    WikiPageRouteService,
    WikiRouteResolver,
    resolve_unique_wiki_page,
)
from rag_agentic.agent.wiki_validation import normalize_and_validate_wiki_slug
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_DELETE_PAGE = "wiki_delete_page"
_DESCRIPTION = "Delete a Wiki page and clean up its incoming links to prevent dead links."
_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_base_id": {"type": "string", "description": "Optional in-scope KB ID to disambiguate the slug."},
        "slug": {"type": "string", "description": "Wiki page slug to delete."},
    },
    "required": ["slug"],
    "additionalProperties": False,
}


class WikiDeletePageService(WikiPageRouteService, Protocol):
    def update_auto_linked_content(self, page: Mapping[str, Any]) -> Any: ...
    def delete_page(self, knowledge_base_id: str, slug: str) -> Any: ...


class WikiDeletePageTool:
    """Apply an all-or-rollback mutation to a page and its incoming links."""

    def __init__(
        self,
        wiki_service: WikiDeletePageService,
        wiki_knowledge_base_ids: Sequence[str],
        *,
        route_resolver: WikiRouteResolver | None = None,
    ) -> None:
        self._wiki_service = wiki_service
        self._knowledge_base_ids = tuple(dict.fromkeys(kb for kb in wiki_knowledge_base_ids if kb))
        self.routes = route_resolver or WikiRouteResolver()

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
            requested_kb = _optional_string(params, "knowledge_base_id").strip()
            slug = normalize_and_validate_wiki_slug(_required_string(params, "slug"))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Failed to parse arguments: {exc}")

        if not self._knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available for editing")
        if requested_kb and requested_kb not in self._knowledge_base_ids:
            return ToolResult(
                success=False,
                error=f"knowledge base {requested_kb} is not within the current writable wiki scope",
            )
        kb_ids = (requested_kb,) if requested_kb else self._knowledge_base_ids

        try:
            page, kb_id = resolve_unique_wiki_page(
                self._wiki_service, slug, tuple(WikiScope(item) for item in kb_ids), self.routes
            )
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to fetch page to delete: {exc}")

        incoming_links = _string_sequence(page.get("in_links"))
        readable_name = slug.rsplit("/", 1)[-1].replace("-", " ")
        plain_link = f"[[{slug}]]"
        pipe_link = re.compile(r"\[\[" + re.escape(slug) + r"\|([^\]]+)\]\]")
        changes: list[tuple[dict[str, Any], str]] = []
        updated_slugs: list[str] = []
        for source_slug in dict.fromkeys(link for link in incoming_links if link):
            try:
                incoming_page = self._wiki_service.get_page_by_slug(kb_id, source_slug)
                if incoming_page is None:
                    raise RuntimeError("empty result")
            except Exception as exc:
                rollback_error = self._rollback(changes)
                return ToolResult(
                    success=False,
                    error="Delete aborted while cleaning incoming links: "
                    + _join_errors(f"load incoming page {source_slug}: {exc}", rollback_error),
                )
            if not isinstance(incoming_page, Mapping):
                rollback_error = self._rollback(changes)
                return ToolResult(
                    success=False,
                    error="Delete aborted while cleaning incoming links: "
                    + _join_errors(f"load incoming page {source_slug}: invalid page record", rollback_error),
                )
            original_content = _string(incoming_page.get("content"))
            updated_content = pipe_link.sub(r"\1", original_content).replace(plain_link, readable_name)
            if updated_content == original_content:
                continue
            mutable_page = dict(incoming_page)
            mutable_page["content"] = updated_content
            try:
                self._wiki_service.update_auto_linked_content(mutable_page)
            except Exception as exc:
                rollback_error = self._rollback(changes)
                return ToolResult(
                    success=False,
                    error="Delete aborted while cleaning incoming links: "
                    + _join_errors(f"update incoming page {source_slug}: {exc}", rollback_error),
                )
            changes.append((mutable_page, original_content))
            updated_slugs.append(source_slug)

        try:
            self._wiki_service.delete_page(kb_id, slug)
        except Exception as exc:
            rollback_error = self._rollback(changes)
            return ToolResult(
                success=False,
                error="Delete aborted because the page could not be removed: "
                + _join_errors(str(exc), rollback_error),
            )

        self.routes.forget(slug, kb_id)
        output = f"Successfully deleted page [[{slug}]] and cleaned up {len(updated_slugs)} incoming links."
        if updated_slugs:
            output += f"\n- Affected pages: {', '.join(updated_slugs)}"
        return ToolResult(
            success=True,
            output=output,
            data={
                "display_type": TOOL_WIKI_DELETE_PAGE,
                "data_change": {
                    "operation": "wiki.delete_page",
                    "area": "wiki",
                    "ids": {"knowledge_base_id": [kb_id]},
                },
                "slug": slug,
                "title": _string(page.get("title")),
                "updated_count": len(updated_slugs),
                "affected_pages": updated_slugs,
            },
        )

    def _rollback(self, changes: Sequence[tuple[Mapping[str, Any], str]]) -> str | None:
        failures: list[str] = []
        for page, original_content in reversed(changes):
            rollback_page = dict(page)
            rollback_page["content"] = original_content
            try:
                self._wiki_service.update_auto_linked_content(rollback_page)
            except Exception as exc:
                failures.append(f"{_string(rollback_page.get('slug'))}: {exc}")
        return f"failed to roll back incoming pages: {'; '.join(failures)}" if failures else None


class WikiDeletePageToolSet:
    def __init__(self, service: WikiDeletePageService, knowledge_base_ids: Sequence[str], **kwargs: Any) -> None:
        self.tool = WikiDeletePageTool(service, knowledge_base_ids, **kwargs)
        if knowledge_base_ids:
            self.definitions = [Tool(type="function", function=FunctionDef(TOOL_WIKI_DELETE_PAGE, _DESCRIPTION, _PARAMETERS))]
            self.handlers = {TOOL_WIKI_DELETE_PAGE: _WikiDeletePageHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiDeletePageHandler:
    def __init__(self, tool: WikiDeletePageTool) -> None:
        self.tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki page deletion cancelled")
        return self.tool.execute(arguments)


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("parameters must be an object")
    return arguments


def _required_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value.strip()


def _optional_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _string_sequence(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _join_errors(primary: str, rollback_error: str | None) -> str:
    return f"{primary}; {rollback_error}" if rollback_error else primary


def wiki_delete_page_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_DELETE_PAGE, _DESCRIPTION, _PARAMETERS))]


__all__ = [
    "TOOL_WIKI_DELETE_PAGE",
    "WikiDeletePageService",
    "WikiDeletePageTool",
    "WikiDeletePageToolSet",
    "wiki_delete_page_tool_definitions",
]
