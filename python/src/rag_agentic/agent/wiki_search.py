"""Scoped wiki search tool for model turns.

Ported from Tencent/WeKnora's ``internal/agent/tools/wiki_tools.go`` and
``wiki_route_resolver.go``; see the repository LICENSE.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import logging
import regex
from threading import Lock
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import (
    KnowledgeTagLookup,
    WikiScope,
    WikiSearchTarget,
    build_wiki_scopes_from_search_targets,
    page_passes_wiki_scope,
)
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool
from rag_agentic.searchutil import extract_snippet


DEFAULT_MAX_TOOL_OUTPUT = 24_000
_SCOPED_SEARCH_OVERFETCH = 5
_SCOPED_SEARCH_MAX_FETCH = 100
_TRUNCATION_MARKER_RESERVE = 200
_RESOURCE_REFERENCE = regex.compile(r"resource://[A-Za-z0-9_-]{22}")
TOOL_WIKI_SEARCH = "wiki_search"
_WIKI_SEARCH_DESCRIPTION = (
    "Search wiki pages in the knowledge bases available to this turn. Query accepts a regular expression "
    "by default; set regex=false to search literally. Use queries as a legacy alias for query. Results "
    "include scoped page links, summaries, and matching snippets. knowledge_base_ids can narrow the "
    "search to IDs already in scope, never expand access."
)
_WIKI_SEARCH_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
        "queries": {"type": "array", "items": {"type": "string"}},
        "regex": {"type": "boolean"},
        "knowledge_base_ids": {"type": "array", "items": {"type": "string"}},
        "knowledge_base_id": {"type": "string"},
        "limit": {"type": "integer", "minimum": 0, "maximum": 50},
    },
    "required": ["query"],
    "additionalProperties": False,
}
logger = logging.getLogger(__name__)


class WikiPageSearchService(Protocol):
    def search_pages(self, knowledge_base_id: str, pattern: str, limit: int): ...

    def search_pages_literal(self, knowledge_base_id: str, query: str, limit: int): ...


class WikiPageRouteService(Protocol):
    def get_page_by_slug(self, knowledge_base_id: str, slug: str) -> Mapping[str, Any] | None: ...


class WikiPageRouteError(LookupError):
    """Base error for resolving a wiki slug inside the current turn scope."""


class WikiPageNotFoundInScopeError(WikiPageRouteError):
    """No allowed wiki knowledge base contains the requested slug."""


class WikiPageAmbiguousError(WikiPageRouteError):
    """The requested slug exists in more than one allowed knowledge base."""


class WikiRouteResolver:
    """Remember request-local wiki slug owners without expanding active scope."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._by_slug: dict[str, set[str]] = {}

    def remember(self, slug: str, knowledge_base_id: str) -> None:
        if not slug or not knowledge_base_id:
            return
        with self._lock:
            self._by_slug.setdefault(slug, set()).add(knowledge_base_id)

    def remember_page(self, page: Mapping[str, Any], knowledge_base_id: str) -> None:
        self.remember(_string(page.get("slug")), knowledge_base_id)
        for field in ("out_links", "in_links"):
            values = page.get(field) or ()
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                for slug in values:
                    if isinstance(slug, str):
                        self.remember(slug, knowledge_base_id)

    def forget(self, slug: str, knowledge_base_id: str) -> None:
        with self._lock:
            owners = self._by_slug.get(slug)
            if owners is None:
                return
            owners.discard(knowledge_base_id)
            if not owners:
                del self._by_slug[slug]

    def scopes_for_slug(
        self, slug: str, scopes: Sequence[WikiScope]
    ) -> tuple[WikiScope, ...]:
        with self._lock:
            owners = self._by_slug.get(slug, set()).copy()
        return tuple(scope for scope in scopes if scope.knowledge_base_id in owners)


def resolve_unique_wiki_page(
    wiki_service: WikiPageRouteService,
    slug: str,
    scopes: Sequence[WikiScope],
    routes: WikiRouteResolver,
) -> tuple[Mapping[str, Any], str]:
    """Resolve a slug across every allowed KB; cached provenance only orders lookups."""
    slug = slug.strip()
    if not slug:
        raise ValueError("slug is required")

    preferred = routes.scopes_for_slug(slug, scopes)
    preferred_ids = {scope.knowledge_base_id for scope in preferred}
    ordered = (*preferred, *(scope for scope in scopes if scope.knowledge_base_id not in preferred_ids))
    hits: list[tuple[Mapping[str, Any], str]] = []
    for scope in ordered:
        kb_id = scope.knowledge_base_id
        if not kb_id:
            continue
        page = wiki_service.get_page_by_slug(kb_id, slug)
        if page is None:
            continue
        page_kb_id = _string(page.get("knowledge_base_id"))
        if page_kb_id and page_kb_id != kb_id:
            raise RuntimeError(
                f"wiki page {slug} returned knowledge base {page_kb_id} "
                f"while resolving allowed scope {kb_id}"
            )
        hits.append((page, kb_id))
        routes.remember_page(page, kb_id)

    if not hits:
        raise WikiPageNotFoundInScopeError(f"wiki page not found in current scope: {slug}")
    if len(hits) > 1:
        owners = ", ".join(kb_id for _page, kb_id in hits)
        raise WikiPageAmbiguousError(
            f"slug {slug} exists in multiple knowledge bases: {owners}; "
            "specify knowledge_base_id to select the target"
        )
    return hits[0]


class WikiSearchTool:
    """Search pages inside an immutable per-turn scope and return bounded evidence."""

    def __init__(
        self,
        wiki_service: WikiPageSearchService,
        scopes: Sequence[WikiScope],
        *,
        route_resolver: WikiRouteResolver | None = None,
        get_knowledge_tags: KnowledgeTagLookup | None = None,
        output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
    ) -> None:
        self._wiki_service = wiki_service
        self._scopes = tuple(scopes)
        self.routes = route_resolver or WikiRouteResolver()
        self._get_knowledge_tags = get_knowledge_tags
        self._output_budget = output_budget
        self._seen_slugs: set[str] = set()
        self._seen_lock = Lock()

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Invalid parameters: {exc}")

        queries = _deduplicate(
            (*_parse_string_or_array(params.get("query")), *_parse_string_or_array(params.get("queries")))
        )
        if not queries:
            return ToolResult(success=False, error="Missing 'query' parameter")

        regex_mode = params.get("regex")
        if regex_mode is not None and type(regex_mode) is not bool:
            return ToolResult(success=False, error="Invalid parameters: regex must be a boolean")
        try:
            limit = _integer(params.get("limit", 0), "limit")
            requested_ids = params.get("knowledge_base_ids")
            if requested_ids is None:
                requested_ids = []
            if not isinstance(requested_ids, list) or any(not isinstance(item, str) for item in requested_ids):
                raise ValueError("knowledge_base_ids must be an array of strings")
            requested_single = params.get("knowledge_base_id")
            if requested_single is None:
                requested_single = ""
            if not isinstance(requested_single, str):
                raise ValueError("knowledge_base_id must be a string")
        except ValueError as exc:
            return ToolResult(success=False, error=f"Invalid parameters: {exc}")

        limit = 10 if limit <= 0 else min(limit, 50)
        requested = _deduplicate((*requested_ids, requested_single))
        scopes = self._scopes
        if requested:
            wanted = set(requested)
            filtered = tuple(
                scope for scope in self._scopes if scope.knowledge_base_id in wanted
            )
            found = {scope.knowledge_base_id for scope in filtered}
            missing = sorted(wanted - found)
            if missing or not filtered:
                return ToolResult(
                    success=False,
                    error=(
                        "knowledge base "
                        + ", ".join(missing or requested)
                        + " is not within the current wiki scope"
                    ),
                )
            scopes = filtered

        output: list[str] = []
        hit_spans: list[tuple[str, str, int, int]] = []
        output_runes = 0
        search_errors: list[str] = []
        successful_searches = 0
        found_kbs: dict[str, list[str]] = {}

        def append(text: str) -> None:
            nonlocal output_runes
            output.append(text)
            output_runes += len(text)

        for query in queries:
            pattern, literal, pattern_error = _wiki_search_pattern(query, regex_mode)
            if pattern_error:
                return ToolResult(success=False, error=pattern_error)
            hits: list[tuple[Mapping[str, Any], str]] = []
            filtered_count = 0
            for scope in scopes:
                kb_id = scope.knowledge_base_id
                if not kb_id:
                    continue
                fetch_limit = limit
                if scope.knowledge_ids or scope.tag_ids:
                    fetch_limit = max(limit, min(limit * _SCOPED_SEARCH_OVERFETCH, _SCOPED_SEARCH_MAX_FETCH))
                try:
                    pages = (
                        self._wiki_service.search_pages_literal(kb_id, query, fetch_limit)
                        if literal
                        else self._wiki_service.search_pages(kb_id, pattern, fetch_limit)
                    )
                except Exception as exc:
                    search_errors.append(f'Wiki search "{query}" failed in KB {kb_id}: {exc}')
                    continue
                successful_searches += 1
                kept = 0
                for page in pages or ():
                    if not isinstance(page, Mapping) or kept >= limit:
                        continue
                    try:
                        passes_scope = page_passes_wiki_scope(
                            page, scope, self._get_knowledge_tags
                        )
                    except Exception as exc:
                        search_errors.append(
                            f'Failed to validate Wiki search result "{_string(page.get("slug"))}" '
                            f"in KB {kb_id}: {exc}"
                        )
                        continue
                    if not passes_scope:
                        filtered_count += 1
                        continue
                    page_kb_id = _string(page.get("knowledge_base_id"))
                    if page_kb_id and page_kb_id != kb_id:
                        search_errors.append(
                            f'Wiki search result "{_string(page.get("slug"))}" returned KB '
                            f"{page_kb_id} while resolving allowed KB {kb_id}"
                        )
                        continue
                    slug = _string(page.get("slug"))
                    kept += 1
                    hits.append((page, kb_id))
                    self.routes.remember_page(page, kb_id)
                    found_kbs.setdefault(slug, []).append(kb_id)
                    _register_linked_slugs(found_kbs, page, kb_id)

            if output:
                append("\n\n")
            if not hits:
                if filtered_count:
                    append(
                        f'<search_results count="0" query="{query}" '
                        f'filtered_out_of_scope="{filtered_count}" />'
                    )
                else:
                    append(f'<search_results count="0" query="{query}" />')
                continue

            append(f'<search_results count="{len(hits)}" query="{query}">\n')
            for page, kb_id in hits:
                slug = _string(page.get("slug"))
                seen_key = _seen_link_key(kb_id, slug)
                with self._seen_lock:
                    seen = seen_key in self._seen_slugs
                    self._seen_slugs.add(seen_key)

                snippet = extract_snippet(_string(page.get("content")), pattern)
                snippet_tag = f"\n<match_snippet>{snippet}</match_snippet>" if snippet else ""
                aliases = _string_values(page.get("aliases"))
                aliases_tag = f"\n<aliases>{', '.join(aliases)}</aliases>" if aliases else ""
                summary = "(summary omitted, already seen in previous search)" if seen else _string(page.get("summary"))
                entry = (
                    "<page>\n"
                    f"<knowledge_base_id>{kb_id}</knowledge_base_id>\n"
                    f"<link>[[{slug}|{_string(page.get('title'))}]]</link>\n"
                    f"<type>{_string(page.get('page_type'))}</type>{aliases_tag}\n"
                    f"<summary>{summary}</summary>{snippet_tag}\n</page>\n"
                )
                start = output_runes
                append(entry)
                hit_spans.append((kb_id, entry, start, output_runes))
            append("</search_results>")

        if successful_searches == 0 and search_errors:
            return ToolResult(success=False, error="; ".join(search_errors))
        if search_errors:
            append("\n\n<errors>\n" + "\n".join(search_errors) + "\n</errors>")

        output_text = "".join(output)
        kept_ranges = _kept_output_ranges(output_runes, self._output_budget)
        if self._output_budget > 0 and output_runes > self._output_budget:
            output_text = _truncate_output(output_text, self._output_budget)
        resource_refs = _collect_resource_refs(hit_spans, kept_ranges)
        data: dict[str, Any] = {"found_kbs": found_kbs}
        if resource_refs:
            data["resource_references"] = resource_refs
        return ToolResult(success=True, output=output_text, data=data)


def wiki_search_tool_definitions() -> list[Tool]:
    """Return the model-facing wiki search definition."""
    return [Tool(
        type="function",
        function=FunctionDef(TOOL_WIKI_SEARCH, _WIKI_SEARCH_DESCRIPTION, _WIKI_SEARCH_PARAMETERS),
    )]


class WikiSearchToolSet:
    """Bind wiki search to server-resolved scopes for one agent turn.

    The caller must resolve eligible wiki knowledge bases and their document/tag
    scope before constructing this set. An empty scope disables the tool.
    """

    def __init__(
        self,
        wiki_service: WikiPageSearchService,
        scopes: Sequence[WikiScope],
        *,
        route_resolver: WikiRouteResolver | None = None,
        get_knowledge_tags: KnowledgeTagLookup | None = None,
        output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
    ) -> None:
        self.tool = WikiSearchTool(
            wiki_service,
            scopes,
            route_resolver=route_resolver,
            get_knowledge_tags=get_knowledge_tags,
            output_budget=output_budget,
        )
        if scopes:
            self.definitions = wiki_search_tool_definitions()
            self.handlers = {TOOL_WIKI_SEARCH: _WikiSearchHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


def bind_wiki_search_tools(
    wiki_service: WikiPageSearchService,
    scopes: Sequence[WikiScope],
    *,
    route_resolver: WikiRouteResolver | None = None,
    get_knowledge_tags: KnowledgeTagLookup | None = None,
    output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
) -> WikiSearchToolSet:
    """Create definitions and handlers for a single scoped agent turn."""
    return WikiSearchToolSet(
        wiki_service,
        scopes,
        route_resolver=route_resolver,
        get_knowledge_tags=get_knowledge_tags,
        output_budget=output_budget,
    )


def bind_wiki_search_tools_from_targets(
    wiki_service: WikiPageSearchService,
    search_targets: Sequence[WikiSearchTarget],
    wiki_knowledge_base_ids: Sequence[str],
    *,
    route_resolver: WikiRouteResolver | None = None,
    get_knowledge_tags: KnowledgeTagLookup | None = None,
    output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
) -> WikiSearchToolSet:
    """Resolve per-turn scopes, then bind wiki search using server-owned targets."""
    scopes = build_wiki_scopes_from_search_targets(
        search_targets, wiki_knowledge_base_ids
    )
    return bind_wiki_search_tools(
        wiki_service,
        scopes,
        route_resolver=route_resolver,
        get_knowledge_tags=get_knowledge_tags,
        output_budget=output_budget,
    )


class _WikiSearchHandler:
    def __init__(self, tool: WikiSearchTool) -> None:
        self.tool = tool

    def execute_with_context(
        self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext
    ) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki search cancelled")
        return self.tool.execute(arguments)


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, (str, bytes)):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("parameters must be an object")
    return arguments


def _parse_string_or_array(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, list):
        return tuple(item for item in value if isinstance(item, str) and item)
    return ()


def _deduplicate(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return tuple(output)


def _integer(value: Any, name: str) -> int:
    if value is None:
        return 0
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _quote_regexp(value: str) -> str:
    metacharacters = frozenset("\\.+*?()|[]{}^$")
    return "".join("\\" + character if character in metacharacters else character for character in value)


def _wiki_search_pattern(query: str, regex_mode: bool | None) -> tuple[str, bool, str]:
    if regex_mode is False:
        return _quote_regexp(query), True, ""
    try:
        if _unsupported_go_regex_construct(query):
            raise regex.error("unsupported regular expression syntax")
        regex.compile("(?i)" + query)
    except regex.error as exc:
        if regex_mode is True:
            return "", False, f"invalid regular expression {query!r}: {exc}"
        return _quote_regexp(query), True, ""
    return query, False, ""


def _unsupported_go_regex_construct(pattern: str) -> bool:
    """Reject common ``regex`` extensions that Go's RE2 syntax does not accept."""
    escaped = False
    in_character_class = False
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if escaped:
            if character.isdigit() or character in "gkKCRNX":
                return True
            escaped = False
            index += 1
            continue
        if character == "\\":
            escaped = True
            index += 1
            continue
        if character == "[":
            in_character_class = True
        elif character == "]":
            in_character_class = False
        elif not in_character_class and pattern.startswith(("(?=", "(?!", "(?<=", "(?<!", "(?>", "(?(", "(?|", "(?P="), index):
            return True
        elif not in_character_class and character in "*+?}" and index + 1 < len(pattern) and pattern[index + 1] == "+":
            return True
        index += 1
    return escaped


def _register_linked_slugs(found_kbs: dict[str, list[str]], page: Mapping[str, Any], kb_id: str) -> None:
    for field in ("out_links", "in_links"):
        for slug in _string_values(page.get(field)):
            owners = found_kbs.setdefault(slug, [])
            if kb_id not in owners:
                owners.append(kb_id)


def _seen_link_key(kb_id: str, slug: str) -> str:
    return kb_id + "\x00" + slug


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _string_values(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _truncate_output(value: str, limit: int) -> str:
    if limit <= 0 or len(value) <= limit:
        return value
    usable = limit - _TRUNCATION_MARKER_RESERVE
    if usable <= 0:
        return value[:limit]
    head = int(usable * 0.7)
    tail = usable - head
    marker = (
        f"\n\n... [output truncated: {len(value)} → {limit} chars, "
        f"showing first {head} + last {tail}] ...\n\n"
    )
    if tail <= 0:
        return value[:head] + marker
    return value[:head] + marker + value[-tail:]


def _kept_output_ranges(length: int, limit: int) -> tuple[tuple[int, int], ...]:
    if limit <= 0 or length <= limit:
        return ((0, length),)
    usable = limit - _TRUNCATION_MARKER_RESERVE
    if usable <= 0:
        return ((0, limit),)
    head = int(usable * 0.7)
    tail = max(usable - head, 0)
    if tail == 0:
        return ((0, head),)
    return ((0, head), (length - tail, length))


def _collect_resource_refs(
    spans: Sequence[tuple[str, str, int, int]],
    kept_ranges: Sequence[tuple[int, int]],
) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    refs: list[dict[str, str]] = []
    for kb_id, text, span_start, span_end in spans:
        for range_start, range_end in kept_ranges:
            start, end = max(span_start, range_start), min(span_end, range_end)
            if start >= end:
                continue
            piece = text[start - span_start : end - span_start]
            for match in _RESOURCE_REFERENCE.finditer(piece):
                if match.end() < len(piece) and piece[match.end()] in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-":
                    continue
                ref = match.group(0)
                key = (kb_id.strip(), ref)
                if key in seen or not key[0]:
                    continue
                seen.add(key)
                refs.append({"knowledge_base_id": key[0], "url": ref})
    return refs


__all__ = [
    "TOOL_WIKI_SEARCH",
    "WikiPageSearchService",
    "WikiPageRouteService",
    "WikiPageRouteError",
    "WikiPageNotFoundInScopeError",
    "WikiPageAmbiguousError",
    "WikiRouteResolver",
    "WikiSearchTool",
    "WikiSearchToolSet",
    "bind_wiki_search_tools",
    "bind_wiki_search_tools_from_targets",
    "resolve_unique_wiki_page",
    "wiki_search_tool_definitions",
]
