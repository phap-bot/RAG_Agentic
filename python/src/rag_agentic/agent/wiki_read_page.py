"""Scoped wiki page reading with link context and budget-safe batch output.

Ported from Tencent/WeKnora's ``internal/agent/tools/wiki_tools.go``; see
the repository LICENSE.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from threading import Lock
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import KnowledgeTagLookup, WikiScope, page_passes_wiki_scope
from rag_agentic.agent.wiki_search import WikiRouteResolver
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


DEFAULT_MAX_TOOL_OUTPUT = 24_000
_INDEX_AGENT_TOP_K = 20
_MAX_LINK_SUMMARIES = 20
_LINK_SUMMARY_MAX_RUNES = 150
_MIN_PAGE_BODY = 400
_BUDGET_RESERVE = 600
_OMITTED_BODY_MARKER = "(body omitted: output budget exhausted)"
_COMPACT_TRAILER_MAX_LINES = 12
_COMPACT_ERROR_RUNES = 80
_RESOURCE_REFERENCE = re.compile(r"resource://[A-Za-z0-9_-]{22}")
TOOL_WIKI_READ_PAGE = "wiki_read_page"

_DESCRIPTION = (
    "Read wiki pages by slug. Returns page content, metadata, source references, and links. "
    "Knowledge base routing uses the current scope; known search provenance is tried first, "
    "then every allowed wiki knowledge base is checked. Ambiguous slugs return every match."
)
_PARAMETERS = {
    "type": "object",
    "properties": {
        "slugs": {"type": "array", "items": {"type": "string"}},
        "slug": {"type": "string", "description": "Legacy alias for one slug."},
    },
    "required": ["slugs"],
    "additionalProperties": False,
}


class WikiReadPageService(Protocol):
    def get_page_by_slug(self, knowledge_base_id: str, slug: str) -> Mapping[str, Any] | None: ...

    def get_index_view(self, knowledge_base_id: str, limit: int) -> Mapping[str, Any] | None: ...


class _PendingPage:
    def __init__(
        self,
        page: Mapping[str, Any],
        knowledge_base_id: str,
        out_links: Sequence[str],
        in_links: Sequence[str],
        sources: Sequence[str],
        body: str,
    ) -> None:
        self.page = page
        self.knowledge_base_id = knowledge_base_id
        self.out_links = tuple(out_links)
        self.in_links = tuple(in_links)
        self.sources = tuple(sources)
        self.body = body

    @property
    def slug(self) -> str:
        return _string(self.page.get("slug"))

    def render(self, body: str) -> str:
        sources = "\n".join(self.sources)
        return (
            "<wiki_page>\n"
            "<metadata>\n"
            f"<knowledge_base_id>{self.knowledge_base_id}</knowledge_base_id>\n"
            f"<link>[[{self.slug}|{_string(self.page.get('title'))}]]</link>\n"
            f"<type>{_string(self.page.get('page_type'))}</type>\n"
            f"<aliases>{', '.join(_string_values(self.page.get('aliases')))}</aliases>\n"
            "</metadata>\n"
            "<relationships>\n"
            f"<links_to>{', '.join(self.out_links)}</links_to>\n"
            f"<linked_from>{', '.join(self.in_links)}</linked_from>\n"
            "</relationships>\n"
            "<sources>\n"
            f"{sources}\n"
            "</sources>\n"
            "<summary>\n"
            f"{_string(self.page.get('summary'))}\n"
            "</summary>\n"
            "<content>\n"
            f"{body}\n"
            "</content>\n"
            "</wiki_page>"
        )


class WikiReadPageTool:
    """Read pages only from server supplied scopes and keep every page block whole."""

    def __init__(
        self,
        wiki_service: WikiReadPageService,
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
        self._output_budget = output_budget if output_budget > 0 else DEFAULT_MAX_TOOL_OUTPUT
        self._seen_links: set[str] = set()
        self._seen_lock = Lock()

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Invalid parameters: {exc}")

        slugs = _deduplicate((*_string_array(params.get("slugs")), *_string_array(params.get("slug"))))
        if not slugs:
            return ToolResult(success=False, error="Missing 'slugs' parameter")

        pending: list[_PendingPage] = []
        errors: list[str] = []
        found_kbs: dict[str, list[str]] = {}
        filtered_out: dict[str, list[str]] = {}
        lookup_failed: set[str] = set()

        def format_links(slugs_to_format: Sequence[str], kb_id: str) -> list[str]:
            descriptions: list[str] = []
            inlined = 0
            for linked_slug in slugs_to_format:
                if not linked_slug:
                    continue
                if inlined >= _MAX_LINK_SUMMARIES:
                    descriptions.append(f"[[{linked_slug}]]")
                    continue
                seen_key = _seen_link_key(kb_id, linked_slug)
                with self._seen_lock:
                    seen = seen_key in self._seen_links
                if seen:
                    descriptions.append(f"[[{linked_slug}]] (summary omitted, already seen)")
                    continue
                try:
                    linked_page = self._wiki_service.get_page_by_slug(kb_id, linked_slug)
                except Exception:
                    linked_page = None
                summary = _string(linked_page.get("summary")) if isinstance(linked_page, Mapping) else ""
                if not summary:
                    descriptions.append(f"[[{linked_slug}]]")
                    continue
                descriptions.append(f"[[{linked_slug}]] ({_truncate_runes(summary, _LINK_SUMMARY_MAX_RUNES)})")
                inlined += 1
                with self._seen_lock:
                    self._seen_links.add(seen_key)
            return descriptions or ["(none)"]

        def resolve_page(page: Mapping[str, Any], kb_id: str) -> _PendingPage:
            body = _string(page.get("content"))
            if page.get("page_type") == "index":
                try:
                    overview = self._wiki_service.get_index_view(kb_id, _INDEX_AGENT_TOP_K)
                except Exception:
                    overview = None
                if isinstance(overview, Mapping):
                    body = render_index_overview_for_agent(overview)
                    for group in overview.get("groups") or ():
                        if not isinstance(group, Mapping):
                            continue
                        for item in group.get("items") or ():
                            if isinstance(item, Mapping):
                                self.routes.remember(_string(item.get("slug")), kb_id)

            sources = []
            for ref in _string_values(page.get("source_refs")):
                knowledge_id, title = _parse_source_ref(ref)
                if not knowledge_id:
                    continue
                if title:
                    sources.append(f'<source knowledge_id="{knowledge_id}">{title}</source>')
                else:
                    sources.append(f'<source knowledge_id="{knowledge_id}"/>')
            return _PendingPage(
                page,
                kb_id,
                format_links(_string_values(page.get("out_links")), kb_id),
                format_links(_string_values(page.get("in_links")), kb_id),
                sources,
                body,
            )

        for slug in slugs:
            cached_scopes = self.routes.scopes_for_slug(slug, self._scopes)
            cached_ids = {scope.knowledge_base_id for scope in cached_scopes}
            lookup_scopes = (*cached_scopes, *(
                scope for scope in self._scopes if scope.knowledge_base_id not in cached_ids
            ))
            hits: list[tuple[Mapping[str, Any], str]] = []
            for scope in lookup_scopes:
                kb_id = scope.knowledge_base_id
                if not kb_id:
                    continue
                try:
                    page = self._wiki_service.get_page_by_slug(kb_id, slug)
                except Exception as exc:
                    lookup_failed.add(slug)
                    errors.append(f"Failed to read Wiki page '{slug}' in KB {kb_id}: {exc}")
                    continue
                if page is None:
                    continue
                if not isinstance(page, Mapping):
                    lookup_failed.add(slug)
                    errors.append(f"Wiki page '{slug}' in KB {kb_id} returned an invalid record")
                    continue
                page_kb_id = _string(page.get("knowledge_base_id"))
                if page_kb_id and page_kb_id != kb_id:
                    lookup_failed.add(slug)
                    errors.append(
                        f"Wiki page '{slug}' returned KB {page_kb_id} while resolving allowed KB {kb_id}"
                    )
                    continue
                try:
                    in_scope = page_passes_wiki_scope(page, scope, self._get_knowledge_tags)
                except Exception as exc:
                    errors.append(f"Failed to validate wiki scope for '{slug}' in KB {kb_id}: {exc}")
                    continue
                if not in_scope:
                    filtered_out.setdefault(slug, []).append(kb_id)
                    continue
                hits.append((page, kb_id))
                self.routes.remember_page(page, kb_id)
                found_kbs.setdefault(slug, []).append(kb_id)
                _register_linked_slugs(found_kbs, page, kb_id)
                with self._seen_lock:
                    self._seen_links.add(_seen_link_key(kb_id, slug))

            if not hits:
                if filtered_out.get(slug):
                    errors.append(
                        f"Wiki page '{slug}' exists in {filtered_out[slug]} but none of its source documents "
                        "are within the scope pinned by the user"
                    )
                elif slug not in lookup_failed:
                    errors.append(f"Wiki page '{slug}' not found")
                continue
            pending.extend(resolve_page(page, kb_id) for page, kb_id in hits)

        if not pending:
            return ToolResult(success=False, error="; ".join(errors))

        output, truncated, omitted, resource_refs = render_wiki_read_page_output(
            pending, errors, self._output_budget
        )
        ambiguous = {slug: kbs for slug, kbs in found_kbs.items() if len(kbs) > 1}
        data: dict[str, Any] = {
            "found_kbs": found_kbs,
            "ambiguous_slugs": ambiguous,
            "truncated_slugs": truncated,
            "omitted_slugs": omitted,
        }
        if resource_refs:
            data["resource_references"] = resource_refs
        return ToolResult(success=True, output=output, data=data)


def wiki_read_page_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_READ_PAGE, _DESCRIPTION, _PARAMETERS))]


class WikiReadPageToolSet:
    def __init__(
        self,
        wiki_service: WikiReadPageService,
        scopes: Sequence[WikiScope],
        *,
        route_resolver: WikiRouteResolver | None = None,
        get_knowledge_tags: KnowledgeTagLookup | None = None,
        output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
    ) -> None:
        self.tool = WikiReadPageTool(
            wiki_service,
            scopes,
            route_resolver=route_resolver,
            get_knowledge_tags=get_knowledge_tags,
            output_budget=output_budget,
        )
        if scopes:
            self.definitions = wiki_read_page_tool_definitions()
            self.handlers = {TOOL_WIKI_READ_PAGE: _WikiReadPageHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


def bind_wiki_read_page_tools(
    wiki_service: WikiReadPageService,
    scopes: Sequence[WikiScope],
    *,
    route_resolver: WikiRouteResolver | None = None,
    get_knowledge_tags: KnowledgeTagLookup | None = None,
    output_budget: int = DEFAULT_MAX_TOOL_OUTPUT,
) -> WikiReadPageToolSet:
    return WikiReadPageToolSet(
        wiki_service,
        scopes,
        route_resolver=route_resolver,
        get_knowledge_tags=get_knowledge_tags,
        output_budget=output_budget,
    )


class _WikiReadPageHandler:
    def __init__(self, tool: WikiReadPageTool) -> None:
        self.tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki page read cancelled")
        return self.tool.execute(arguments)


def render_index_overview_for_agent(overview: Mapping[str, Any]) -> str:
    intro = _string(overview.get("intro")).strip()
    heading = intro.find("\n## ")
    if heading >= 0:
        intro = intro[:heading].strip()
    output = intro + "\n" if intro else ""
    labels = {
        "summary": "Summary",
        "entity": "Entity",
        "concept": "Concept",
        "synthesis": "Synthesis",
        "comparison": "Comparison",
    }
    nonempty = 0
    for group in overview.get("groups") or ():
        if not isinstance(group, Mapping):
            continue
        total = int(group.get("total") or 0)
        if total == 0:
            continue
        page_type = _string(group.get("type"))
        label = labels.get(page_type, page_type)
        items = [item for item in (group.get("items") or ()) if isinstance(item, Mapping)]
        if len(items) < total:
            output += f"\n## {label} ({total} total, showing top {len(items)})\n\n"
        else:
            output += f"\n## {label} ({total})\n\n"
        for item in items:
            slug = _string(item.get("slug"))
            title = _string(item.get("title")) or slug
            summary = _string(item.get("summary"))
            output += f"[[{slug}|{title}]] — {summary}\n" if summary else f"[[{slug}|{title}]]\n"
        nonempty += 1
    if nonempty == 0:
        output += "\n*No wiki pages yet. Upload documents to get started.*\n"
    else:
        output += "\n_To explore more pages under any category, use wiki_search with a query, or read a specific slug directly._\n"
    return output


def render_wiki_read_page_output(
    pages: Sequence[_PendingPage], errors: Sequence[str], budget: int
) -> tuple[str, list[str], list[str], list[dict[str, str]]]:
    first = _full_render(pages, errors, budget, _BUDGET_RESERVE)
    if first["ok"] and not first["omitted"]:
        return first["output"], first["truncated"], first["omitted"], first["refs"]

    best = first
    reserve = _trailer_bound(pages, errors)
    if reserve < budget:
        full = _full_render(pages, errors, budget, reserve)
        if full["ok"] and (not best["ok"] or len(full["omitted"]) < len(best["omitted"])):
            best = full

    if not best["ok"] or len(best["omitted"]) == len(pages):
        compact = _render_compact(pages, errors, budget)
        if not best["ok"] or len(compact["omitted"]) < len(pages):
            best = compact
    return best["output"], best["truncated"], best["omitted"], best["refs"]


def _render_pages_within_budget(
    pages: Sequence[_PendingPage], budget: int, reserve: int
) -> tuple[str, list[str], list[str], list[dict[str, str]]]:
    if not pages:
        return "", [], [], []
    separator = "\n\n"
    rendered = [page.render(page.body) for page in pages]
    body_sizes = [len(page.body) for page in pages]
    overheads = [len(text) - body_size for text, body_size in zip(rendered, body_sizes)]
    total = 2 * (len(pages) - 1) + sum(map(len, rendered))
    usable = budget - reserve
    if usable <= 0:
        return "", [], [page.slug for page in pages], []
    if total <= usable:
        return separator.join(rendered), [], [], _collect_resource_refs(pages, rendered)

    def fixed_cost(keep: int) -> int:
        return 2 * (keep - 1) + sum(overheads[:keep])

    keep = len(pages)
    while keep > 1 and fixed_cost(keep) + keep * _MIN_PAGE_BODY > usable:
        keep -= 1
    if fixed_cost(1) + len(_OMITTED_BODY_MARKER) > usable:
        keep = 0
    omitted = [page.slug for page in pages[keep:]]
    if keep == 0:
        return "", [], omitted, []

    caps = _split_budget_fairly(usable - fixed_cost(keep), body_sizes[:keep])
    outputs: list[str] = []
    truncated: list[str] = []
    refs: list[dict[str, str]] = []
    for page, size, cap in zip(pages[:keep], body_sizes[:keep], caps):
        if cap >= size:
            rendered_page = page.render(page.body)
        else:
            body = _truncate_tool_output(page.body, cap) if cap > 0 else _OMITTED_BODY_MARKER
            rendered_page = page.render(body)
            truncated.append(page.slug)
        outputs.append(rendered_page)
        refs.extend(_collect_resource_refs([page], [rendered_page]))
    return separator.join(outputs), truncated, omitted, _deduplicate_refs(refs)


def _full_render(
    pages: Sequence[_PendingPage], errors: Sequence[str], budget: int, reserve: int
) -> dict[str, Any]:
    output, truncated, omitted, refs = _render_pages_within_budget(pages, budget, reserve)
    trailers = _trailers(errors, truncated, omitted)
    return {
        "output": output + trailers,
        "truncated": truncated,
        "omitted": omitted,
        "refs": refs,
        "ok": len(output) + len(trailers) <= budget,
    }


def _render_compact(
    pages: Sequence[_PendingPage], errors: Sequence[str], budget: int
) -> dict[str, Any]:
    page_floor = len(pages[0].render(_OMITTED_BODY_MARKER))
    lines = _compact_lines(pages, errors, budget - page_floor)
    if lines == 0:
        lines = _compact_lines(pages, errors, budget)
    reserve = _compact_trailer_bound(pages, errors, lines)
    output, truncated, omitted, refs = _render_pages_within_budget(pages, budget, reserve)
    trailers = _compact_trailers(errors, truncated, omitted, lines)
    if len(output) + len(trailers) <= budget:
        return {"output": output + trailers, "truncated": truncated, "omitted": omitted, "refs": refs, "ok": True}
    note = f"wiki_read_page: {len(pages)} resolved page(s) not shown; the {budget} rune output budget is too small."
    return {"output": note[:budget], "truncated": truncated, "omitted": omitted, "refs": [], "ok": True}


def _split_budget_fairly(total: int, sizes: Sequence[int]) -> list[int]:
    caps = [0] * len(sizes)
    if not sizes or total <= 0:
        return caps
    settled = [False] * len(sizes)
    remaining = total
    unsettled = len(sizes)
    while unsettled:
        share = remaining // unsettled
        if share <= 0:
            break
        progressed = False
        for index, size in enumerate(sizes):
            if settled[index] or size > share:
                continue
            caps[index] = size
            settled[index] = True
            remaining -= size
            unsettled -= 1
            progressed = True
        if not progressed:
            for index in range(len(sizes)):
                if not settled[index]:
                    caps[index] = share
            break
    return caps


def _truncate_tool_output(value: str, limit: int) -> str:
    if limit <= 0 or len(value) <= limit:
        return value
    usable = limit - 200
    if usable <= 0:
        return value[:limit]
    head = int(usable * 0.7)
    tail = usable - head
    marker = f"\n\n... [output truncated: {len(value)} → {limit} chars, showing first {head} + last {tail}] ...\n\n"
    if tail <= 0:
        return value[:head] + marker
    return value[:head] + marker + value[-tail:]


def _trailer_bound(pages: Sequence[_PendingPage], errors: Sequence[str]) -> int:
    bound = len(_truncated_trailer([])) + len(_omitted_trailer([]))
    if errors:
        bound += len(_errors_trailer(errors))
    return bound + sum(len(page.slug) + 1 for page in pages)


def _compact_trailer_bound(pages: Sequence[_PendingPage], errors: Sequence[str], max_lines: int) -> int:
    bound = len(_truncated_trailer([], compact=True)) + len(_omitted_trailer([], compact=True))
    if errors:
        bound += len(_errors_trailer(_compact_errors(errors, max_lines)))
    longest = max((len(page.slug) for page in pages), default=0)
    truncated_lines, omitted_lines = _compact_allowance(max_lines)
    bound += (truncated_lines + omitted_lines) * (longest + 1)
    more = len(f"... and {len(pages)} more") + 1
    if truncated_lines < len(pages):
        bound += more
    if omitted_lines < len(pages):
        bound += more
    return bound


def _compact_lines(pages: Sequence[_PendingPage], errors: Sequence[str], room: int) -> int:
    for lines in range(_COMPACT_TRAILER_MAX_LINES, 0, -1):
        if _compact_trailer_bound(pages, errors, lines) <= room:
            return lines
    return 0


def _compact_allowance(max_lines: int) -> tuple[int, int]:
    return (max_lines + 1) // 2, max_lines - (max_lines + 1) // 2


def _trailer_slug_block(items: Sequence[str], max_lines: int) -> str:
    if max_lines >= len(items):
        return "\n".join(items)
    more = f"... and {len(items) - max_lines} more"
    if max_lines <= 0:
        return more
    return "\n".join((*items[:max_lines], more))


def _compact_errors(errors: Sequence[str], max_lines: int) -> list[str]:
    lines = [_truncate_runes(error, _COMPACT_ERROR_RUNES) for error in errors]
    return [_trailer_slug_block(lines, max_lines)]


def _truncated_trailer(slugs: Sequence[str], *, compact: bool = False) -> str:
    return _format_truncated_trailer(slugs, compact)


def _format_truncated_trailer(slugs: Sequence[str], compact: bool) -> str:
    hint = (
        "Only the head and tail of these pages are shown; read each one on its own before rewriting it with wiki_write_page."
        if compact else
        "Only the head and tail of these pages are shown; the middle was cut to fit the output budget. "
        "Read each slug on its own before rewriting it with wiki_write_page, which replaces the whole page."
    )
    names = "\n".join(slugs)
    return f"\n\n<truncated_pages reason=\"output budget exceeded\">\n{names}\n</truncated_pages>\n<hint>{hint}</hint>"


def _omitted_trailer(slugs: Sequence[str], *, compact: bool = False) -> str:
    names = "\n".join(slugs)
    hint = (
        "These pages were not rendered; read them with fewer slugs at a time."
        if compact else
        "These pages were resolved but not rendered. Call wiki_read_page again with fewer slugs to read them."
    )
    return f"\n\n<omitted_pages reason=\"output budget exceeded\">\n{names}\n</omitted_pages>\n<hint>{hint}</hint>"


def _errors_trailer(errors: Sequence[str]) -> str:
    return "\n\n<errors>\n" + "\n".join(errors) + "\n</errors>"


def _trailers(errors: Sequence[str], truncated: Sequence[str], omitted: Sequence[str]) -> str:
    result = ""
    if truncated:
        result += _format_truncated_trailer(truncated, False)
    if omitted:
        result += _omitted_trailer(omitted)
    if errors:
        result += _errors_trailer(errors)
    return result


def _compact_trailers(
    errors: Sequence[str], truncated: Sequence[str], omitted: Sequence[str], max_lines: int
) -> str:
    truncated_allowance, omitted_allowance = _compact_allowance(max_lines)
    result = ""
    if truncated:
        result += _format_truncated_trailer([_trailer_slug_block(truncated, truncated_allowance)], True)
    if omitted:
        result += _omitted_trailer([_trailer_slug_block(omitted, omitted_allowance)], compact=True)
    if errors:
        result += _errors_trailer(_compact_errors(errors, max_lines))
    return result


def _collect_resource_refs(
    pages: Sequence[_PendingPage], rendered: Sequence[str]
) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    for page, text in zip(pages, rendered):
        for match in _RESOURCE_REFERENCE.finditer(text):
            end = match.end()
            if end < len(text) and (text[end].isalnum() or text[end] in "_-"):
                continue
            refs.append({"knowledge_base_id": page.knowledge_base_id.strip(), "url": match.group(0)})
    return _deduplicate_refs(refs)


def _deduplicate_refs(refs: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    unique: dict[tuple[str, str], dict[str, str]] = {}
    for ref in refs:
        key = (ref["knowledge_base_id"], ref["url"])
        if key[0]:
            unique.setdefault(key, ref)
    return list(unique.values())


def _parse_source_ref(ref: str) -> tuple[str, str]:
    knowledge_id, separator, title = ref.partition("|")
    return knowledge_id.strip(), title.strip() if separator else ""


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _string_values(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _seen_link_key(kb_id: str, slug: str) -> str:
    return f"{kb_id}\0{slug}"


def _register_linked_slugs(found: dict[str, list[str]], page: Mapping[str, Any], kb_id: str) -> None:
    for field in ("out_links", "in_links"):
        for slug in _string_values(page.get(field)):
            if not slug:
                continue
            owners = found.setdefault(slug, [])
            if kb_id not in owners:
                owners.append(kb_id)


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("parameters must be an object")
    return arguments


def _string_array(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return tuple(item for item in value if isinstance(item, str) and item)
    return ()


def _deduplicate(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _truncate_runes(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit]


__all__ = [
    "DEFAULT_MAX_TOOL_OUTPUT",
    "TOOL_WIKI_READ_PAGE",
    "WikiReadPageService",
    "WikiReadPageTool",
    "WikiReadPageToolSet",
    "bind_wiki_read_page_tools",
    "render_index_overview_for_agent",
    "render_wiki_read_page_output",
    "wiki_read_page_tool_definitions",
]
