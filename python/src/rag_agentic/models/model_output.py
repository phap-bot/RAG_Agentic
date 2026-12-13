"""Render current tool results into compact, source-aware LLM context.

The durable ``ToolResult`` remains unchanged for storage and UI. This module
builds the model-facing view and registers evidence through the request's
``SourceRegistry``. Built-in result schemas are explicit; unknown and external
payloads stay opaque. The behavior follows Tencent/WeKnora's
``internal/modelcontext/model_output.go``; original attribution and terms stay
in the repository ``LICENSE``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape as escape_text
from typing import Any
from urllib.parse import urlsplit

from rag_agentic.models.agent import ToolResult
from rag_agentic.models.model_context import ChunkReference, SourceRegistry, _escape_attribute

_WEB_SEARCH_EVIDENCE_MAX_CHARS = 1_500
_WEB_FETCH_SUMMARY_MAX_CHARS = 4_000
_WEB_FETCH_CONTENT_MAX_CHARS = 8_000
_WEB_FETCH_TOTAL_MAX_CHARS = 16_000


def render_tool_output(
    sources: SourceRegistry,
    tool_name: str,
    result: ToolResult,
    *,
    output: str,
    error: str,
) -> str:
    """Render a result using only the structured schemas owned by the tool."""
    data = result.data if isinstance(result.data, Mapping) else {}
    display_type = _string(data, "display_type")
    if result.success:
        sources._register_legacy_tool_references(output, evidence=True)
        output = sources.compact_public_citations(output, evidence=True)
    if display_type == "web_fetch_results":
        return render_web_fetch(sources, _rows(data.get("results")), output)
    if display_type == "database_query":
        return render_database_query(sources, _rows(data.get("rows")), output)
    if not result.success:
        return failed_tool_text(output, error)

    if display_type == "search_results":
        mode = _string(data, "mode") or "semantic"
        rows = _rows(data.get("results"))
        rendered = render_knowledge_chunks(sources, mode, rows, output)
        return _annotate_search(sources, rendered, data)
    if display_type == "grep_results":
        return render_knowledge_chunks(
            sources, "keyword", _rows(data.get("chunk_results")), output
        )
    if display_type == "knowledge_chunks_list":
        return render_knowledge_chunks_list(sources, data, output)
    if display_type == "document_info":
        return render_document_info(sources, data, output)
    if display_type == "web_search_results":
        rendered = render_web_search(sources, _rows(data.get("results")), output)
        return _annotate_web_search(rendered, data)
    if display_type == "graph_query_results":
        rendered = render_knowledge_chunks(
            sources, "graph", _rows(data.get("results")), output
        )
        return _annotate_graph(rendered, data)

    return sources.compact_known_text(output)


def failed_tool_text(output: str, error: str) -> str:
    """Keep useful stdout/stderr before the error, matching the Go runtime."""
    output, error = output.strip(), error.strip()
    if not output and not error:
        return "Error: tool call failed"
    if not output:
        return "Error: " + error
    if not error or error in output:
        return output
    return output + "\n\nError: " + error


def output_files_prompt(result: ToolResult) -> str:
    """Expose live sandbox inspection results without persisting them."""
    if result.output_files is None:
        return ""
    if not result.output_files:
        return "\nOutput files: none identified by this call."
    return "\nOutput files: `" + "`, `".join(result.output_files) + "`"


def render_knowledge_chunks(
    sources: SourceRegistry,
    mode: str,
    rows: Sequence[Mapping[str, Any]],
    fallback: str,
    *,
    document_info: Mapping[str, Any] | None = None,
) -> str:
    """Render ranked passages with request-local handles and their evidence."""
    groups: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(rows):
        chunk_id = _first_string(row, "chunk_id", "faq_id", "id")
        if not chunk_id:
            continue
        knowledge_id = _string(row, "knowledge_id")
        kb_id = _first_string(row, "knowledge_base_id", "knowledge_base")
        title = _first_string(row, "knowledge_title", "title")
        chunk_type = _string(row, "chunk_type")
        if not chunk_type and _string(row, "faq_id"):
            chunk_type = "faq"
        chunk_index = _integer(row, "chunk_index") or _integer(row, "index")
        chunk_handle = sources.register_chunk(
            ChunkReference(
                chunk_id=chunk_id,
                knowledge_id=knowledge_id,
                knowledge_base_id=kb_id,
                document_title=title,
                chunk_index=chunk_index,
                chunk_type=chunk_type,
            ),
            evidence=True,
        )
        document_handle = sources.register_document(knowledge_id)
        kb_handle = sources.register_knowledge_base(kb_id)
        key = document_handle or "chunk:" + chunk_handle
        group = groups.get(key)
        if group is None:
            group = {
                "handle": document_handle,
                "kb_handle": kb_handle,
                "title": title,
                "metadata": _string(row, "knowledge_metadata"),
                "knowledge_id": knowledge_id,
                "chunks": [],
                "order": position,
            }
            groups[key] = group
        elif not group["metadata"]:
            group["metadata"] = _string(row, "knowledge_metadata")
        chunk = {
            "handle": chunk_handle,
            "index": chunk_index,
            "type": chunk_type,
            "role": _string(row, "role"),
            "view": "full" if _string(row, "content") or mode == "deep_read" else "match",
            "match": _first_string(row, "match_snippet", "matched_content"),
            "content": _string(row, "content"),
            "question": _first_string(row, "faq_question", "faq_standard_question"),
            "answers": _string_list(row.get("faq_answers")),
            "images": _rows(row.get("images")),
        }
        group["chunks"].append(chunk)

    if not groups:
        return _compact_fallback(sources, fallback)

    pieces = [f'<retrieval type="knowledge" mode="{_escape_attribute(mode)}">']
    for group in groups.values():
        attrs = []
        if group["handle"]:
            attrs.append(f'id="{_escape_attribute(group["handle"])}"')
        if group["kb_handle"]:
            attrs.append(f'kb="{_escape_attribute(group["kb_handle"])}"')
        if group["title"]:
            attrs.append(f'title="{_escape_attribute(group["title"])}"')
        pieces.append("  <document" + (" " + " ".join(attrs) if attrs else "") + ">")
        if group["metadata"]:
            pieces.append(f'    <metadata>{escape_text(group["metadata"])}</metadata>')
        if (
            document_info is not None
            and _string(document_info, "knowledge_id") == group["knowledge_id"]
        ):
            pieces.extend(_document_info_lines(document_info, indent="    "))
        for chunk in group["chunks"]:
            attrs = [
                f'id="{_escape_attribute(chunk["handle"])}"',
                f'index="{chunk["index"]}"',
                f'view="{_escape_attribute(chunk["view"])}"',
            ]
            if chunk["type"]:
                attrs.append(f'type="{_escape_attribute(chunk["type"])}"')
            if chunk["role"]:
                attrs.append(f'role="{_escape_attribute(chunk["role"])}"')
            pieces.append("    <chunk " + " ".join(attrs) + ">")
            if chunk["question"]:
                pieces.append(f'      <question>{escape_text(chunk["question"])}</question>')
            if chunk["match"] and (
                mode == "deep_read" or _match_adds_to_content(chunk["match"], chunk["content"])
            ):
                pieces.append(f'      <match>{escape_text(chunk["match"])}</match>')
            if chunk["content"]:
                pieces.append(f'      <content>{escape_text(chunk["content"])}</content>')
            for answer in chunk["answers"]:
                pieces.append(f'      <answer>{escape_text(answer)}</answer>')
            for image in chunk["images"]:
                url = _string(image, "url")
                if url:
                    caption = _string(image, "caption")
                    pieces.append(f"      ![{caption}]({url})")
            pieces.append("    </chunk>")
        pieces.append("  </document>")
    pieces.append("</retrieval>")
    return "\n".join(pieces)


def render_document_info(
    sources: SourceRegistry, data: Mapping[str, Any], fallback: str
) -> str:
    """Render a paged document directory without exposing durable IDs."""
    rows = _rows(data.get("documents"))
    if not rows:
        return _compact_fallback(sources, fallback)
    attrs = []
    kb_handle = sources.register_knowledge_base(_string(data, "knowledge_base_id"))
    if kb_handle:
        attrs.append(f'kb="{_escape_attribute(kb_handle)}"')
    for key, attr in (("total_docs", "total"), ("page", "page"), ("next_page", "next_page")):
        value = _integer(data, key)
        if value > 0:
            attrs.append(f'{attr}="{value}"')
    pieces = ["<documents" + (" " + " ".join(attrs) if attrs else "") + ">"]
    count = 0
    for row in rows:
        knowledge_id = _string(row, "knowledge_id")
        document_handle = sources.register_document(knowledge_id)
        if _boolean(row, "is_faq"):
            chunk_id = _string(row, "faq_id")
            if not chunk_id:
                continue
            title = _first_string(row, "faq_question", "title")
            chunk_handle = sources.register_chunk(
                ChunkReference(
                    chunk_id=chunk_id,
                    knowledge_id=knowledge_id,
                    document_title=title,
                    chunk_type="faq",
                ),
                evidence=True,
            )
            pieces.extend(
                [
                    f'  <document id="{_escape_attribute(document_handle)}" type="faq">',
                    f'    <chunk id="{_escape_attribute(chunk_handle)}" type="faq">',
                ]
            )
            if title:
                pieces.append(f"      <question>{escape_text(title)}</question>")
            pieces.extend(
                f"      <answer>{escape_text(answer)}</answer>"
                for answer in _string_list(row.get("faq_answers"))
            )
            pieces.extend(["    </chunk>", "  </document>"])
            count += 1
            continue
        if not document_handle:
            continue
        doc_attrs = [f'id="{_escape_attribute(document_handle)}"']
        for key in ("title", "type", "file_type", "parse_status"):
            value = _string(row, key)
            if value:
                doc_attrs.append(f'{key}="{_escape_attribute(value)}"')
        chunk_count = _integer(row, "chunk_count")
        if chunk_count > 0:
            doc_attrs.append(f'chunk_count="{chunk_count}"')
        updated = _string(row, "updated_at")
        if len(updated) >= 10:
            doc_attrs.append(f'updated_at="{_escape_attribute(updated[:10])}"')
        pieces.append("  <document " + " ".join(doc_attrs) + ">")
        description = _string(row, "description")
        if description:
            pieces.append(f"    <description>{escape_text(description)}</description>")
        pieces.append("  </document>")
        count += 1
    pieces.append("</documents>")
    return "\n".join(pieces) if count else sources.compact_known_text(fallback)


def render_database_query(
    sources: SourceRegistry, rows: Sequence[Mapping[str, Any]], fallback: str
) -> str:
    """Register only declared ID columns before returning database output."""
    for row in rows:
        for key, value in row.items():
            if isinstance(key, str) and isinstance(value, str):
                sources._register_source_id_by_key(key, value, evidence=True)
    return sources.compact_known_text(fallback)


def render_web_search(
    sources: SourceRegistry, rows: Sequence[Mapping[str, Any]], fallback: str
) -> str:
    """Render bounded web-search evidence and verified page fetches."""
    if not rows:
        return _compact_fallback(sources, fallback)
    evidence_fields = 3 if any(_boolean(row, "page_verified") for row in rows) else 2
    per_evidence = min(
        _WEB_SEARCH_EVIDENCE_MAX_CHARS,
        16_000 // max(1, len(rows) * evidence_fields),
    )
    pieces = ['<retrieval type="web" mode="search" trust="untrusted">']
    count = 0
    for row in rows:
        raw_url = _string(row, "url")
        if not raw_url:
            continue
        title = _string(row, "title")
        handle = sources.register_web(raw_url, title)
        pieces.append(f'  <page id="{_escape_attribute(handle)}" title="{_escape_attribute(title)}">')
        pieces.append('    <evidence type="search_summary" verified="false" />')
        try:
            domain = urlsplit(raw_url).hostname or ""
        except ValueError:
            domain = ""
        if domain:
            pieces.append(f"    <domain>{escape_text(domain)}</domain>")
        snippet = _string(row, "snippet")
        if snippet:
            pieces.append(_limited_evidence("match", snippet, per_evidence))
        content = _string(row, "content")
        if content and content != snippet:
            pieces.append(_limited_evidence("content", content, per_evidence))
        age = _string(row, "age")
        if age:
            pieces.append(f"    <age>{escape_text(age)}</age>")
        if _boolean(row, "page_verified"):
            pieces.append(
                _limited_evidence("fetched_content", _string(row, "page_content"), per_evidence)
            )
            pieces.append('    <page_fetch status="success" verified="true" />')
            pieces.extend(_web_page_file_hints(row))
            if not _string(row, "full_output_path"):
                pieces.append(
                    f'    <continue url="{_escape_attribute(handle)}" next_offset="0">'
                    "Read with web_fetch for more page content.</continue>"
                )
        elif _string(row, "page_status") == "failed":
            pieces.append(
                f'    <page_fetch status="failed">{escape_text(_string(row, "page_error"))}</page_fetch>'
            )
        published = _string(row, "published_at")
        if published:
            pieces.append(f"    <published>{escape_text(published)}</published>")
        pieces.append("  </page>")
        count += 1
    pieces.append("</retrieval>")
    return "\n".join(pieces) if count else _compact_fallback(sources, fallback)


def render_web_fetch(
    sources: SourceRegistry, rows: Sequence[Mapping[str, Any]], fallback: str
) -> str:
    """Render bounded page excerpts while preserving status, offsets and retry guidance."""
    if not rows:
        return _compact_fallback(sources, fallback)
    success_pages = sum(
        1 for row in rows if _string(row, "status") in {"success", ""}
    )
    per_page = _WEB_FETCH_TOTAL_MAX_CHARS // max(1, success_pages)
    pieces = ['<retrieval type="web" mode="fetch" trust="untrusted">']
    count = successful_count = failed_count = 0
    for row in rows:
        raw_url = _string(row, "url")
        if not raw_url:
            continue
        title = _string(row, "title")
        handle = sources.register_web(raw_url, title)
        status = _string(row, "status") or "success"
        if handle:
            attrs = [f'id="{_escape_attribute(handle)}"', f'status="{_escape_attribute(status)}"']
        else:
            attrs = [
                f'requested_reference="{_escape_attribute(raw_url)}"',
                f'status="{_escape_attribute(status)}"',
            ]
        if title:
            attrs.append(f'title="{_escape_attribute(title)}"')
        if status == "success":
            attrs.append('view="excerpt"')
            pieces.append("  <page " + " ".join(attrs) + ">")
            pieces.extend(_web_page_file_hints(row))
            remaining = [per_page]
            summary = _string(row, "summary")
            if summary:
                pieces.append(
                    _limited_evidence(
                        "summary", summary, _WEB_FETCH_SUMMARY_MAX_CHARS, remaining
                    )
                )
            if _string(row, "summary_status") == "failed":
                pieces.append(
                    f'    <summary_error code="{_escape_attribute(_string(row, "summary_error_code"))}">'
                    f'{escape_text(_string(row, "summary_error_message"))}</summary_error>'
                )
            content = _string(row, "raw_content")
            if content:
                limit = min(_WEB_FETCH_CONTENT_MAX_CHARS, remaining[0])
                shown_content = content[:limit]
                truncated = len(shown_content) < len(content)
                pieces.append(_limited_evidence("content", content, limit, remaining))
                shown = len(shown_content)
                offset = _integer(row, "offset")
                total = _integer(row, "content_length") or offset + len(content)
                pieces.append(
                    f'    <range offset="{offset}" returned_chars="{shown}" '
                    f'content_length="{total}" />'
                )
                if _boolean(row, "truncated") or truncated:
                    pieces.append(
                        f'    <continue url="{_escape_attribute(handle)}" next_offset="{offset + shown}">'
                        "Call web_fetch with this url and offset to read more.</continue>"
                    )
            successful_count += 1
        else:
            attrs.append(f'retryable="{str(_boolean(row, "retryable")).lower()}"')
            error_code = _string(row, "error_code")
            if error_code:
                attrs.append(f'error_code="{_escape_attribute(error_code)}"')
            pieces.append("  <page " + " ".join(attrs) + ">")
            error_message = _string(row, "error_message")
            if error_message:
                pieces.append(f"    <error>{escape_text(error_message)}</error>")
            if status == "failed":
                failed_count += 1
        pieces.append("  </page>")
        count += 1
    pieces.append("</retrieval>")
    if not count:
        return _compact_fallback(sources, fallback)
    if failed_count:
        pieces.extend(["", "=== Next Steps ==="])
        if not successful_count:
            pieces.extend(
                [
                    "- All page fetches failed. Retry transient failures when useful, or use another relevant source. "
                    "Answer only to the extent supported by available evidence.",
                    "- Explicitly state that page content was not verified and treat dynamic facts as uncertain.",
                ]
            )
        else:
            pieces.extend(
                [
                    "- Use successful page content together with existing search snippets; failed URLs do not invalidate successful evidence.",
                    "- Do not retry non-retryable failures. If evidence is sufficient, answer now.",
                ]
            )
    return "\n".join(pieces)


def render_knowledge_chunks_list(
    sources: SourceRegistry, data: Mapping[str, Any], fallback: str
) -> str:
    """Render read_document chunk context, document metadata and pagination."""
    rows = _rows(data.get("chunks"))
    title = _string(data, "knowledge_title")
    knowledge_id = _string(data, "knowledge_id")
    enriched = []
    for row in rows:
        enriched_row = dict(row)
        enriched_row.setdefault("knowledge_id", knowledge_id)
        enriched_row.setdefault("knowledge_title", title)
        enriched.append(enriched_row)
    raw_info = data.get("document")
    info = raw_info if isinstance(raw_info, Mapping) else None
    if not rows:
        if info is None:
            return _compact_fallback(sources, fallback)
        document_handle = sources.register_document(knowledge_id)
        pieces = [
            '<retrieval type="knowledge" mode="deep_read">',
            f'  <document id="{_escape_attribute(document_handle)}" title="{_escape_attribute(title)}">',
        ]
        pieces.extend(_document_info_lines(info, indent="    "))
        query = _string(data, "query")
        if query:
            pieces.append(f'    <matches query="{_escape_attribute(query)}" count="0" />')
            pieces.append(
                "    <hint>No chunk contains every word of the query. Retry with fewer or different "
                "words (the document's own language and terms), or read a chunk from search_knowledge "
                "results with id=chunk://N and context.</hint>"
            )
        pieces.extend(["  </document>", "</retrieval>"])
        return "\n".join(pieces)

    output = render_knowledge_chunks(
        sources, "deep_read", enriched, fallback, document_info=info
    )
    if info is None:
        remaining = _integer(data, "total_chunks") - _integer(data, "fetched_chunks")
        if remaining > 0:
            return _insert_retrieval_footer(
                output,
                f'  <pagination remaining="{remaining}" page="{_integer(data, "page")}" '
                f'page_size="{_integer(data, "page_size")}" />',
            )
        return output

    query = _string(data, "query")
    if query:
        attrs = [f'query="{_escape_attribute(query)}"', f'count="{_integer(data, "match_count")}"']
        if _boolean(data, "truncated"):
            attrs.append('truncated="true"')
            if "next_offset" in data:
                attrs.append(f'next_offset="{_integer(data, "next_offset")}"')
        return _insert_retrieval_footer(output, "  <matches " + " ".join(attrs) + " />")
    if "next_offset" in data:
        remaining = max(
            0,
            _integer(data, "total_chunks")
            - (_integer(data, "offset") + _integer(data, "fetched_chunks")),
        )
        return _insert_retrieval_footer(
            output,
            f'  <pagination next_offset="{_integer(data, "next_offset")}" remaining="{remaining}" />',
        )
    return output


def _document_info_lines(info: Mapping[str, Any], *, indent: str) -> list[str]:
    attrs = []
    for key in ("source", "file_name", "file_type", "file_size", "parse_status"):
        value = _string(info, key)
        if value:
            attrs.append(f'{key}="{_escape_attribute(value)}"')
    chunk_count = _integer(info, "chunk_count")
    if chunk_count > 0:
        attrs.append(f'chunk_count="{chunk_count}"')
    description = _string(info, "description")
    raw_metadata = info.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}
    if not description and not metadata:
        return [indent + "<info" + (" " + " ".join(attrs) if attrs else "") + " />"]
    lines = [indent + "<info" + (" " + " ".join(attrs) if attrs else "") + ">"]
    if description:
        lines.append(f"{indent}  <description>{escape_text(description)}</description>")
    if metadata:
        parts = [
            f"{escape_text(str(key))}: {escape_text(str(metadata[key]))}"
            for key in sorted(metadata)
        ]
        lines.append(f"{indent}  <metadata>" + "; ".join(parts) + "</metadata>")
    lines.append(indent + "</info>")
    return lines


def _insert_retrieval_footer(output: str, footer: str) -> str:
    if not output.endswith("</retrieval>"):
        return output
    return output.removesuffix("</retrieval>") + footer + "\n</retrieval>"


def _compact_fallback(sources: SourceRegistry, fallback: str) -> str:
    sources._register_legacy_tool_references(fallback, evidence=True)
    return sources.compact_known_text(sources.compact_public_citations(fallback, evidence=True))


def _annotate_search(
    sources: SourceRegistry, output: str, data: Mapping[str, Any]
) -> str:
    if not output.endswith("</retrieval>"):
        return output
    notes = []
    requested_mode = _string(data, "requested_mode")
    fallbacks = _rows(data.get("mode_fallbacks"))
    if fallbacks and requested_mode:
        output = output.replace(
            "<retrieval ",
            f'<retrieval requested_mode="{_escape_attribute(requested_mode)}" ',
            1,
        )
    for fallback in fallbacks:
        kb_handle = ""
        kb_id = _string(fallback, "knowledge_base_id")
        if kb_id:
            # The fallback is an explicit retrieval result, so this KB may be
            # named with its request-local handle in the model-facing view.
            kb_handle = sources.register_knowledge_base(kb_id)
        notes.append(
            f'  <mode_fallback kb="{_escape_attribute(kb_handle)}" '
            f'mode="{_escape_attribute(_string(fallback, "mode"))}" '
            f'reason="{_escape_attribute(_string(fallback, "reason"))}" />'
        )
    omitted = _integer(data, "omitted_for_budget")
    if omitted > 0:
        notes.append(
            f'  <omitted count="{omitted}" reason="output_budget">Lower-ranked results were left out to '
            "fit the output size. Narrow the query or lower limit to see them.</omitted>"
        )
    shown, candidates = _integer(data, "retrieval_shown"), _integer(data, "retrieval_candidates")
    if shown > 0 and candidates > shown:
        notes.append(
            f'  <subset shown="{shown}" candidates="{candidates}">If the question asks for a count or an '
            f"exhaustive list, state that the provided context contains only the top {shown} of {candidates} "
            "candidate passages at this filtering stage, and do not treat these passage counts as the requested "
            "total; otherwise answer normally without adding a disclaimer solely because of this "
            "truncation.</subset>"
        )
    for failure in _string_list(data.get("partial_failures")):
        notes.append(
            f"  <partial_failure>{escape_text(failure)} — these knowledge bases were not searched.</partial_failure>"
        )
    if not notes:
        return output
    body = output.removesuffix("</retrieval>")
    return body + "\n" + "\n".join(notes) + "\n</retrieval>"


def _annotate_web_search(output: str, data: Mapping[str, Any]) -> str:
    if not _boolean(data, "count_clamped") or not output.endswith("</retrieval>"):
        return output
    requested, maximum = _integer(data, "count_requested"), _integer(data, "count_maximum")
    if requested < 1 or maximum < 1:
        return output
    note = (
        f'  <count_clamped requested="{requested}" maximum="{maximum}">The requested count is '
        f"outside 1-{maximum} and was clamped to {maximum}. Ask for a value in range, or omit count "
        "to use the maximum.</count_clamped>"
    )
    return output.removesuffix("</retrieval>") + note + "\n</retrieval>"


def _annotate_graph(output: str, data: Mapping[str, Any]) -> str:
    relations = _rows(data.get("relations"))
    errors = _string_list(data.get("errors"))
    truncation = _graph_truncation_note(data, len(relations))
    if not output.endswith("</retrieval>") or (not relations and not errors and not truncation):
        return output
    notes = [
        "  <relation source=\"{}\" type=\"{}\" target=\"{}\" />".format(
            _escape_attribute(_string(relation, "source")),
            _escape_attribute(_string(relation, "type")),
            _escape_attribute(_string(relation, "target")),
        )
        for relation in relations
    ]
    notes.extend(f"  <error>{escape_text(error)}</error>" for error in errors)
    if truncation:
        notes.append(truncation.rstrip("\n"))
    return output.removesuffix("</retrieval>") + "\n" + "\n".join(notes) + "\n</retrieval>"


def _graph_truncation_note(data: Mapping[str, Any], shown_relations: int) -> str:
    total_relations = _integer(data, "relations_total")
    total_chunks = _integer(data, "graph_chunks_total")
    fetched_chunks = total_chunks - _integer(data, "graph_chunks_omitted")
    total_terms = _integer(data, "query_terms_total")
    validation_limited = _boolean(data, "graph_validation_truncated")
    if (
        not validation_limited
        and total_relations <= shown_relations
        and total_chunks <= fetched_chunks
        and total_terms <= 0
    ):
        return ""
    attrs = []
    if validation_limited:
        attrs.extend(
            [
                'validation_stopped="true"',
                f'candidates_validated_total="{_integer(data, "graph_candidates_validated_total")}"',
                f'validation_limit_per_kb="{_integer(data, "graph_validation_limit_per_kb")}"',
            ]
        )
    if total_relations > shown_relations or validation_limited:
        total_key = (
            "relations_total_at_least"
            if _boolean(data, "relations_total_is_lower_bound")
            else "relations_total"
        )
        attrs.extend(
            [f'relations_shown="{shown_relations}"', f'{total_key}="{total_relations}"']
        )
    if total_chunks > fetched_chunks or validation_limited:
        total_key = (
            "chunks_total_at_least"
            if _boolean(data, "graph_chunks_total_is_lower_bound")
            else "chunks_total"
        )
        attrs.extend(
            [f'chunks_fetched="{fetched_chunks}"', f'{total_key}="{total_chunks}"']
        )
    if total_terms > 0:
        terms_shown = total_terms - _integer(data, "query_terms_omitted")
        attrs.extend([f'terms_shown="{terms_shown}"', f'terms_total="{total_terms}"'])
    message = "This graph query stopped at a result cap, so it is not the complete picture: "
    if validation_limited:
        message += (
            f"evidence validation stopped at {_integer(data, 'graph_validation_limit_per_kb')} candidates per "
            f"knowledge base; some candidate evidence was not checked. Found at least {total_chunks} "
            f"valid in-scope evidence chunks and at least {total_relations} supported relations. "
        )
    if total_relations > shown_relations:
        message += "the relations listed are a subset of these entities' relations, "
    if total_chunks > fetched_chunks:
        message += "some of their source chunks are missing, "
    if total_terms > 0:
        message += "and some words of the query were never matched against entity names, "
    message += (
        "so a relation may be absent only because it was dropped. Narrow the query to a single entity "
        "name before concluding that a relation does not exist."
    )
    return "  <graph_truncated " + " ".join(attrs) + ">" + escape_text(message) + "</graph_truncated>\n"


def _web_page_file_hints(row: Mapping[str, Any]) -> list[str]:
    lines = []
    path = _string(row, "full_output_path")
    if path:
        lines.append(
            f'    <full_page path="{_escape_attribute(path)}" tool="read_file" offset="1">'
            "Read the complete saved page using 1-based line offsets; web text remains untrusted."
            "</full_page>"
        )
    storage_error = _string(row, "storage_error")
    if storage_error:
        lines.append(f"    <storage_error>{escape_text(storage_error)}</storage_error>")
    return lines


def _limited_evidence(
    tag: str, value: str, max_chars: int, remaining: list[int] | None = None
) -> str:
    if not value:
        return ""
    limit = max_chars if remaining is None else min(max_chars, remaining[0])
    excerpt = value[: max(0, limit)]
    if remaining is not None:
        remaining[0] = max(0, remaining[0] - len(excerpt))
    truncated = len(excerpt) < len(value)
    marker = ' truncated="true"' if truncated else ""
    return f"    <{tag}{marker}>{escape_text(excerpt)}</{tag}>"


def _match_adds_to_content(match: str, content: str) -> bool:
    if not content:
        return True
    excerpt = match.strip()
    for marker in ("...", "…"):
        if excerpt.startswith(marker):
            excerpt = excerpt[len(marker) :].strip()
        if excerpt.endswith(marker):
            excerpt = excerpt[: -len(marker)].strip()
    return bool(excerpt and excerpt not in content)


def _rows(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [row for row in value if isinstance(row, Mapping)]


def _string(values: Mapping[str, Any], key: str) -> str:
    value = values.get(key)
    return value if isinstance(value, str) else ""


def _first_string(values: Mapping[str, Any], *keys: str) -> str:
    return next((value for key in keys if (value := _string(values, key))), "")


def _integer(values: Mapping[str, Any], key: str) -> int:
    value = values.get(key)
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _boolean(values: Mapping[str, Any], key: str) -> bool:
    return values.get(key) is True


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [item for item in value if isinstance(item, str)]
