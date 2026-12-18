"""Replace exact text on one scoped Wiki page and optionally revise sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import KnowledgeTagLookup, WikiScope, WikiSearchTarget
from rag_agentic.agent.wiki_search import WikiPageRouteService, WikiRouteResolver, resolve_unique_wiki_page
from rag_agentic.agent.wiki_source_refs import resolve_wiki_source_documents, wiki_source_refs
from rag_agentic.agent.wiki_validation import normalize_and_validate_wiki_slug
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_REPLACE_TEXT = "wiki_replace_text"
_DESCRIPTION = "Replace all occurrences of exact text on a Wiki page."
_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_base_id": {"type": "string", "description": "Optional in-scope KB ID to disambiguate the slug."},
        "slug": {"type": "string", "description": "Wiki page slug."},
        "old_text": {"type": "string", "description": "Exact text to find."},
        "new_text": {"type": "string", "description": "Replacement text; an empty string deletes matches."},
        "source_refs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["slug", "old_text", "new_text"],
    "additionalProperties": False,
}


class WikiReplaceTextService(WikiPageRouteService, Protocol):
    def update_page(self, page: Mapping[str, Any], *, allow_shrink: bool = False) -> Any: ...


class WikiReplaceTextTool:
    """Perform a deliberate exact replacement without broadening page scope."""

    def __init__(
        self,
        wiki_service: WikiReplaceTextService,
        wiki_knowledge_base_ids: Sequence[str],
        *,
        route_resolver: WikiRouteResolver | None = None,
        knowledge_service: Any = None,
        search_targets: Sequence[WikiSearchTarget] = (),
        get_knowledge_tags: KnowledgeTagLookup | None = None,
    ) -> None:
        self._wiki_service = wiki_service
        self._knowledge_base_ids = tuple(dict.fromkeys(kb for kb in wiki_knowledge_base_ids if kb))
        self.routes = route_resolver or WikiRouteResolver()
        self._knowledge_service = knowledge_service
        self._search_targets = tuple(search_targets)
        self._get_knowledge_tags = get_knowledge_tags

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
            requested_kb = _optional_string(params, "knowledge_base_id").strip()
            slug = normalize_and_validate_wiki_slug(_required_string(params, "slug"))
            old_text = _required_string(params, "old_text")
            new_text = _string(params.get("new_text"), "new_text", allow_empty=True)
            raw_source_refs = _optional_string_list(params, "source_refs")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Failed to parse arguments: {exc}")

        if not self._knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available for editing")
        if requested_kb and requested_kb not in self._knowledge_base_ids:
            return ToolResult(
                success=False,
                error=f"knowledge base {requested_kb} is not within the current writable wiki scope",
            )
        allowed_kbs = (requested_kb,) if requested_kb else self._knowledge_base_ids
        try:
            page, kb_id = resolve_unique_wiki_page(
                self._wiki_service,
                slug,
                tuple(WikiScope(item) for item in allowed_kbs),
                self.routes,
            )
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to fetch page {slug}: {exc}")

        content = _string(page.get("content"), "content", allow_empty=True)
        replacement_count = content.count(old_text)
        if replacement_count == 0:
            return ToolResult(
                success=False,
                error="old_text not found in the current page content. Ensure you copy it exactly as it appears.",
            )
        updated_page = dict(page)
        updated_page["content"] = content.replace(old_text, new_text)
        if raw_source_refs is not None:
            try:
                documents = resolve_wiki_source_documents(
                    raw_source_refs,
                    self._knowledge_service,
                    self._search_targets,
                    self._get_knowledge_tags,
                )
            except (RuntimeError, ValueError) as exc:
                return ToolResult(success=False, error=f"Invalid source_refs: {exc}")
            updated_page["source_refs"] = wiki_source_refs(documents)

        try:
            # This operation names the exact removed text; shrink guards may
            # therefore permit a shorter page while whole-page writes do not.
            self._wiki_service.update_page(updated_page, allow_shrink=True)
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to update page: {exc}")

        old_preview = _truncate_runes(old_text, 80)
        new_preview = _truncate_runes(new_text, 80)
        return ToolResult(
            success=True,
            output=(
                f"Successfully replaced {replacement_count} occurrence(s) on page [[{slug}]].\n"
                f"- Old: {old_preview}\n- New: {new_preview}"
            ),
            data={
                "display_type": TOOL_WIKI_REPLACE_TEXT,
                "data_change": {
                    "operation": "wiki.replace_text",
                    "area": "wiki",
                    "ids": {"knowledge_base_id": [kb_id]},
                },
                "slug": slug,
                "title": _string(page.get("title"), "title", allow_empty=True),
                "old_text": old_preview,
                "new_text": new_preview,
                "replacement_count": replacement_count,
            },
        )


class WikiReplaceTextToolSet:
    def __init__(self, service: WikiReplaceTextService, knowledge_base_ids: Sequence[str], **kwargs: Any) -> None:
        self.tool = WikiReplaceTextTool(service, knowledge_base_ids, **kwargs)
        if knowledge_base_ids:
            self.definitions = [Tool(type="function", function=FunctionDef(TOOL_WIKI_REPLACE_TEXT, _DESCRIPTION, _PARAMETERS))]
            self.handlers = {TOOL_WIKI_REPLACE_TEXT: _WikiReplaceTextHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiReplaceTextHandler:
    def __init__(self, tool: WikiReplaceTextTool) -> None:
        self.tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki text replacement cancelled")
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
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} is required")
    return value


def _optional_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _optional_string_list(params: Mapping[str, Any], key: str) -> list[str] | None:
    value = params.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be an array of strings")
    return value


def _string(value: Any, key: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ValueError(f"{key} must be a string")
    return value


def _truncate_runes(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit] + "..."


def wiki_replace_text_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_REPLACE_TEXT, _DESCRIPTION, _PARAMETERS))]


__all__ = [
    "TOOL_WIKI_REPLACE_TEXT",
    "WikiReplaceTextService",
    "WikiReplaceTextTool",
    "WikiReplaceTextToolSet",
    "wiki_replace_text_tool_definitions",
]
