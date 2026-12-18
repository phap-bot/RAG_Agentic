"""Rename one scoped Wiki page and cascade its slug through incoming links."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_link_mutations import (
    apply_incoming_wiki_content_rewrite,
    join_wiki_mutation_errors,
    rollback_wiki_content_changes,
)
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.agent.wiki_search import WikiPageRouteService, WikiRouteResolver, resolve_unique_wiki_page
from rag_agentic.agent.wiki_validation import normalize_and_validate_wiki_slug
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_RENAME_PAGE = "wiki_rename_page"
_DESCRIPTION = "Rename a Wiki page slug and update pages that link to its old slug."
_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_base_id": {"type": "string", "description": "Optional in-scope KB ID to disambiguate the slug."},
        "slug": {"type": "string", "description": "Current page slug."},
        "new_slug": {"type": "string", "description": "New page slug."},
    },
    "required": ["slug", "new_slug"],
    "additionalProperties": False,
}


class WikiRenamePageService(WikiPageRouteService, Protocol):
    def create_page(self, page: Mapping[str, Any]) -> Any: ...
    def delete_page(self, knowledge_base_id: str, slug: str) -> Any: ...
    def update_auto_linked_content(self, page: Mapping[str, Any]) -> Any: ...
    def inject_cross_links(self, knowledge_base_id: str, slugs: Sequence[str]) -> Any: ...
    def rebuild_index_page(self, knowledge_base_id: str) -> Any: ...


class WikiRenamePageTool:
    """Keep rename, incoming links, and route-cache ownership coherent."""

    def __init__(
        self,
        wiki_service: WikiRenamePageService,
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
            old_slug = normalize_and_validate_wiki_slug(_required_string(params, "slug"))
            new_slug = normalize_and_validate_wiki_slug(_required_string(params, "new_slug"))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Failed to parse arguments: {exc}")
        if new_slug == old_slug:
            return ToolResult(success=False, error="new_slug must be different from old slug")
        if not self._knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available for editing")
        if requested_kb and requested_kb not in self._knowledge_base_ids:
            return ToolResult(
                success=False,
                error=f"knowledge base {requested_kb} is not within the current writable wiki scope",
            )
        allowed_kbs = (requested_kb,) if requested_kb else self._knowledge_base_ids
        try:
            existing_page, kb_id = resolve_unique_wiki_page(
                self._wiki_service,
                old_slug,
                tuple(WikiScope(item) for item in allowed_kbs),
                self.routes,
            )
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to resolve page to rename: {exc}")

        in_links = _strings(existing_page.get("in_links"))
        new_page = _renamed_page_record(existing_page, kb_id, new_slug)
        try:
            self._wiki_service.create_page(new_page)
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to create renamed page: {exc}")

        changes, updated_slugs, rewrite_error = apply_incoming_wiki_content_rewrite(
            self._wiki_service,
            kb_id,
            in_links,
            lambda content: content.replace(f"[[{old_slug}]]", f"[[{new_slug}]]").replace(
                f"[[{old_slug}|", f"[[{new_slug}|"
            ),
        )
        if rewrite_error:
            rollback_error = rollback_wiki_content_changes(self._wiki_service, changes)
            cleanup_error = self._delete_new_page(kb_id, new_slug)
            return ToolResult(
                success=False,
                error="Rename aborted while updating incoming links: "
                + join_wiki_mutation_errors(rewrite_error, rollback_error, cleanup_error),
            )

        try:
            self._wiki_service.delete_page(kb_id, old_slug)
        except Exception as exc:
            rollback_error = rollback_wiki_content_changes(self._wiki_service, changes)
            cleanup_error = self._delete_new_page(kb_id, new_slug)
            return ToolResult(
                success=False,
                error="Rename aborted because the old page could not be deleted: "
                + join_wiki_mutation_errors(str(exc), rollback_error, cleanup_error),
            )

        self.routes.forget(old_slug, kb_id)
        self.routes.remember(new_slug, kb_id)
        self._best_effort_post_rename(kb_id, new_slug)
        output = f"Successfully renamed page [[{old_slug}]] → [[{new_slug}]] and updated {len(updated_slugs)} incoming links."
        if updated_slugs:
            output += f"\n- Affected pages: {', '.join(updated_slugs)}"
        return ToolResult(
            success=True,
            output=output,
            data={
                "display_type": TOOL_WIKI_RENAME_PAGE,
                "data_change": {
                    "operation": "wiki.rename_page",
                    "area": "wiki",
                    "ids": {"knowledge_base_id": [kb_id]},
                },
                "old_slug": old_slug,
                "new_slug": new_slug,
                "title": _string(existing_page.get("title")),
                "updated_count": len(updated_slugs),
                "affected_pages": updated_slugs,
            },
        )

    def _delete_new_page(self, kb_id: str, new_slug: str) -> str | None:
        try:
            self._wiki_service.delete_page(kb_id, new_slug)
            return None
        except Exception as exc:
            return str(exc)

    def _best_effort_post_rename(self, kb_id: str, slug: str) -> None:
        try:
            self._wiki_service.inject_cross_links(kb_id, [slug])
        except Exception:
            pass
        try:
            self._wiki_service.rebuild_index_page(kb_id)
        except Exception:
            pass


class WikiRenamePageToolSet:
    def __init__(self, service: WikiRenamePageService, knowledge_base_ids: Sequence[str], **kwargs: Any) -> None:
        self.tool = WikiRenamePageTool(service, knowledge_base_ids, **kwargs)
        if knowledge_base_ids:
            self.definitions = [Tool(type="function", function=FunctionDef(TOOL_WIKI_RENAME_PAGE, _DESCRIPTION, _PARAMETERS))]
            self.handlers = {TOOL_WIKI_RENAME_PAGE: _WikiRenamePageHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiRenamePageHandler:
    def __init__(self, tool: WikiRenamePageTool) -> None:
        self.tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki page rename cancelled")
        return self.tool.execute(arguments)


def _renamed_page_record(page: Mapping[str, Any], kb_id: str, new_slug: str) -> dict[str, Any]:
    fields = (
        "tenant_id", "title", "summary", "content", "page_type", "status", "aliases",
        "parent_slug", "folder_id", "sort_order", "source_refs", "chunk_refs", "in_links", "page_metadata",
    )
    result = {key: page[key] for key in fields if key in page}
    for key in ("aliases", "source_refs", "chunk_refs", "in_links", "page_metadata"):
        value = result.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            result[key] = list(value)
    result.update({"knowledge_base_id": kb_id, "slug": new_slug})
    return result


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


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def wiki_rename_page_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_RENAME_PAGE, _DESCRIPTION, _PARAMETERS))]


__all__ = [
    "TOOL_WIKI_RENAME_PAGE",
    "WikiRenamePageService",
    "WikiRenamePageTool",
    "WikiRenamePageToolSet",
    "wiki_rename_page_tool_definitions",
]
