"""Create or revise scoped Wiki pages from agent supplied Markdown."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import (
    KnowledgeTagLookup,
    WikiScope,
    WikiSearchTarget,
    build_wiki_scopes_from_search_targets,
    page_passes_wiki_scope,
)
from rag_agentic.agent.wiki_search import (
    WikiPageRouteService,
    WikiRouteResolver,
    WikiPageNotFoundInScopeError,
    resolve_unique_wiki_page,
)
from rag_agentic.agent.wiki_validation import normalize_and_validate_wiki_slug
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_WRITE_PAGE = "wiki_write_page"
_DESCRIPTION = (
    "Revise or consolidate a Wiki page after reading it. Search first before creating a missing page. "
    "This edits Wiki Markdown and links; it does not ingest documents or create document chunks or indexes."
)
_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_base_id": {"type": "string", "description": "Optional in-scope KB ID to disambiguate the slug."},
        "slug": {"type": "string", "description": "Wiki page slug."},
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "content": {"type": "string", "description": "Full Markdown page content."},
        "page_type": {"type": "string"},
        "aliases": {"type": "array", "items": {"type": "string"}},
        "source_refs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["slug", "title", "summary", "content", "page_type"],
    "additionalProperties": False,
}


class WikiWritePageService(WikiPageRouteService, Protocol):
    def repair_content_links(self, knowledge_base_id: str, slug: str, content: str) -> str | tuple[str, bool] | None: ...
    def update_page(self, page: Mapping[str, Any]) -> Any: ...
    def create_page(self, page: Mapping[str, Any]) -> Any: ...
    def inject_cross_links(self, knowledge_base_id: str, slugs: Sequence[str]) -> Any: ...
    def rebuild_index_page(self, knowledge_base_id: str) -> Any: ...


class WikiWritePageTool:
    """Apply a whole-page write after validating target and source provenance."""

    def __init__(
        self,
        wiki_service: WikiWritePageService,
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
            title = _required_string(params, "title")
            summary = _required_string(params, "summary")
            content = _required_string(params, "content")
            page_type = _required_string(params, "page_type")
            aliases = _optional_string_list(params, "aliases")
            raw_refs = _optional_string_list(params, "source_refs")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Failed to parse arguments: {exc}")

        if not self._knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available for editing")
        allowed_kbs = self._mutation_knowledge_bases(requested_kb)
        if isinstance(allowed_kbs, str):
            return ToolResult(success=False, error=allowed_kbs)

        # A missing source_refs key preserves the page's existing provenance;
        # an explicit empty list clears it. Source titles supplied by the model
        # are discarded and rebuilt from the server's knowledge record.
        source_docs: list[dict[str, str]] = []
        resolved_refs: list[str] | None = None
        if raw_refs is not None:
            try:
                source_docs = self._resolve_source_documents(raw_refs)
            except (RuntimeError, ValueError) as exc:
                return ToolResult(success=False, error=f"Invalid source_refs: {exc}")
            resolved_refs = [_format_source_ref(doc["id"], doc["title"]) for doc in source_docs]

        try:
            page, knowledge_base_id = resolve_unique_wiki_page(
                self._wiki_service,
                slug,
                tuple(WikiScope(kb) for kb in allowed_kbs),
                self.routes,
            )
            existing_page: Mapping[str, Any] | None = page
        except WikiPageNotFoundInScopeError:
            existing_page = None
            try:
                hints = self._source_knowledge_base_hints(source_docs)
                knowledge_base_id = self._resolve_create_knowledge_base(slug, allowed_kbs, hints)
            except ValueError as exc:
                return ToolResult(success=False, error=f"Failed to resolve wiki target: {exc}")
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to resolve wiki target: {exc}")

        if existing_page is None and (
            slug.startswith("summary/") or page_type.casefold() == "summary"
        ):
            return ToolResult(
                success=False,
                error=(
                    "summary pages are generated by document ingestion. "
                    "To edit one, target an existing summary page."
                ),
            )

        content = self._repair_content_links(knowledge_base_id, slug, content)
        if existing_page is None:
            page_record: dict[str, Any] = {
                "knowledge_base_id": knowledge_base_id,
                "slug": slug,
                "title": title,
                "summary": summary,
                "content": content,
                "page_type": page_type,
                "source_refs": resolved_refs or [],
                "aliases": aliases or [],
            }
            action = "created"
            persist = self._wiki_service.create_page
        else:
            page_record = dict(existing_page)
            page_record.update({
                "title": title,
                "summary": summary,
                "content": content,
                "page_type": page_type,
            })
            if aliases is not None:
                page_record["aliases"] = aliases
            if resolved_refs is not None:
                page_record["source_refs"] = resolved_refs
            action = "updated"
            persist = self._wiki_service.update_page

        try:
            persist(page_record)
        except Exception as exc:
            verb = "create" if action == "created" else "update"
            return ToolResult(success=False, error=f"Failed to {verb} page: {exc}")
        self.routes.remember(slug, knowledge_base_id)
        self._best_effort_post_write(knowledge_base_id, slug)

        output = (
            f"Successfully {action} page [[{slug}]].\n"
            f"- Title: {title}\n- Type: {page_type}\n- Summary: {summary}\n"
            f"- Content length: {len(content.encode('utf-8'))} chars"
        )
        if aliases:
            output += f"\n- Aliases: {', '.join(aliases)}"
        if raw_refs is not None:
            output += f"\n- Source refs: {len(resolved_refs or ())} document(s)"
        return ToolResult(
            success=True,
            output=output,
            data={
                "display_type": TOOL_WIKI_WRITE_PAGE,
                "data_change": {
                    "operation": "wiki.write_page",
                    "area": "wiki",
                    "ids": {"knowledge_base_id": [knowledge_base_id]},
                },
                "action": action,
                "slug": slug,
                "title": title,
                "page_type": page_type,
                "summary": summary,
            },
        )

    def _mutation_knowledge_bases(self, requested_kb: str) -> tuple[str, ...] | str:
        if not requested_kb:
            return self._knowledge_base_ids
        if requested_kb not in self._knowledge_base_ids:
            return f"knowledge base {requested_kb} is not within the current writable wiki scope"
        return (requested_kb,)

    def _resolve_source_documents(self, refs: Sequence[str]) -> list[dict[str, str]]:
        if not refs:
            return []
        if self._knowledge_service is None:
            raise RuntimeError("knowledge service is unavailable")
        target_kbs = tuple(dict.fromkeys(
            target.knowledge_base_id for target in self._search_targets
            if target is not None and target.knowledge_base_id
        ))
        scopes = build_wiki_scopes_from_search_targets(self._search_targets, target_kbs)
        scopes_by_kb = {scope.knowledge_base_id: scope for scope in scopes}
        resolved: list[dict[str, str]] = []
        seen: set[str] = set()
        for ref in refs:
            knowledge_id = ref.strip().split("|", 1)[0].strip()
            if not knowledge_id or knowledge_id in seen:
                continue
            seen.add(knowledge_id)
            try:
                record = self._knowledge_service.get_knowledge_by_id_only(knowledge_id)
            except Exception as exc:
                raise RuntimeError(f"document {knowledge_id} not found: {exc}") from exc
            if not isinstance(record, Mapping) or not isinstance(record.get("id"), str) or not record["id"]:
                raise RuntimeError(f"document {knowledge_id} not found: empty result")
            actual_id = record["id"]
            if actual_id != knowledge_id:
                raise RuntimeError(f"document lookup for {knowledge_id} returned mismatched id {actual_id}")
            kb_id = record.get("knowledge_base_id")
            scope = scopes_by_kb.get(kb_id) if isinstance(kb_id, str) else None
            if scope is None:
                raise RuntimeError(f"knowledge base {kb_id or ''} is not within the current Agent scope")
            try:
                allowed = page_passes_wiki_scope(
                    {"page_type": "concept", "source_refs": [actual_id]}, scope, self._get_knowledge_tags
                )
            except Exception as exc:
                raise RuntimeError(f"failed to validate document scope: {exc}") from exc
            if not allowed:
                raise RuntimeError(f"document {actual_id} is not within the current @mention scope")
            title = record.get("title")
            if not isinstance(title, str) or not title.strip():
                title = record.get("file_name")
            resolved.append({
                "id": actual_id,
                "title": title.strip() if isinstance(title, str) else "",
                "knowledge_base_id": kb_id,
            })
        return resolved

    def _source_knowledge_base_hints(self, source_docs: Sequence[Mapping[str, str]]) -> tuple[str, ...]:
        allowed = set(self._knowledge_base_ids)
        hints: list[str] = []
        for doc in source_docs:
            kb_id = doc.get("knowledge_base_id", "")
            if kb_id and kb_id not in allowed:
                raise ValueError(
                    f"source document {doc['id']} belongs to knowledge base {kb_id}, which is outside the Wiki scope"
                )
            if kb_id:
                hints.append(kb_id)
        return tuple(dict.fromkeys(hints))

    def _resolve_create_knowledge_base(
        self, slug: str, allowed_kbs: Sequence[str], source_hints: Sequence[str]
    ) -> str:
        scopes = tuple(WikiScope(kb) for kb in allowed_kbs)
        preferred = self.routes.scopes_for_slug(slug.strip(), scopes)
        allowed = set(allowed_kbs)
        candidates = list(dict.fromkeys(
            [scope.knowledge_base_id for scope in preferred]
            + [kb for kb in source_hints if kb in allowed]
        ))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(
                f"cannot choose a knowledge base for new wiki page {slug}: "
                f"server provenance conflicts across {', '.join(candidates)}"
            )
        if len(scopes) == 1:
            return scopes[0].knowledge_base_id
        raise ValueError(
            f"cannot choose a knowledge base for new wiki page {slug} from {len(scopes)} allowed scopes"
        )

    def _repair_content_links(self, kb_id: str, slug: str, content: str) -> str:
        repair = getattr(self._wiki_service, "repair_content_links", None)
        if repair is None:
            return content
        try:
            result = repair(kb_id, slug, content)
            if isinstance(result, tuple) and len(result) == 2:
                repaired, changed = result
                return repaired if changed and isinstance(repaired, str) else content
            return result if isinstance(result, str) else content
        except Exception:
            return content

    def _best_effort_post_write(self, kb_id: str, slug: str) -> None:
        try:
            self._wiki_service.inject_cross_links(kb_id, [slug])
        except Exception:
            pass
        try:
            self._wiki_service.rebuild_index_page(kb_id)
        except Exception:
            pass


class WikiWritePageToolSet:
    def __init__(self, service: WikiWritePageService, knowledge_base_ids: Sequence[str], **kwargs: Any) -> None:
        self.tool = WikiWritePageTool(service, knowledge_base_ids, **kwargs)
        if knowledge_base_ids:
            self.definitions = [Tool(type="function", function=FunctionDef(TOOL_WIKI_WRITE_PAGE, _DESCRIPTION, _PARAMETERS))]
            self.handlers = {TOOL_WIKI_WRITE_PAGE: _WikiWritePageHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiWritePageHandler:
    def __init__(self, tool: WikiWritePageTool) -> None:
        self.tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki page write cancelled")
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
    if key not in params:
        return None
    value = params[key]
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be an array of strings")
    return value


def _format_source_ref(knowledge_id: str, title: str) -> str:
    knowledge_id, title = knowledge_id.strip(), title.strip()
    return f"{knowledge_id}|{title}" if title else knowledge_id


def wiki_write_page_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_WRITE_PAGE, _DESCRIPTION, _PARAMETERS))]


__all__ = [
    "TOOL_WIKI_WRITE_PAGE",
    "WikiWritePageService",
    "WikiWritePageTool",
    "WikiWritePageToolSet",
    "wiki_write_page_tool_definitions",
]
