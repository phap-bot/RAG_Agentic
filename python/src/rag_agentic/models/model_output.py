"""Render current tool results into compact, source-aware LLM context.

The durable ``ToolResult`` remains unchanged for storage and UI. This module
builds the model-facing view and registers evidence through the request's
``SourceRegistry``. Built-in result schemas are explicit; unknown and external
payloads stay opaque.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape as escape_text
from typing import Any

from rag_agentic.models.agent import ToolResult
from rag_agentic.models.model_context import ChunkReference, SourceRegistry, _escape_attribute


def render_tool_output(
    sources: SourceRegistry,
    tool_name: str,
    result: ToolResult,
    *,
    output: str,
    error: str,
) -> str:
    """Render a result using only the structured schemas owned by the tool."""
    if not result.success:
        return failed_tool_text(output, error)

    data = result.data if isinstance(result.data, Mapping) else {}
    display_type = _string(data, "display_type")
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
    if display_type == "graph_query_results":
        rendered = render_knowledge_chunks(
            sources, "graph", _rows(data.get("results")), output
        )
        return _annotate_graph(rendered, data)

    sources._register_legacy_tool_references(output, evidence=True)
    output = sources.compact_public_citations(output, evidence=True)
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
        sources._register_legacy_tool_references(fallback, evidence=True)
        fallback = sources.compact_public_citations(fallback, evidence=True)
        return sources.compact_known_text(fallback)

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
        return sources.compact_known_text(fallback)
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
            return sources.compact_known_text(fallback)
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


def _annotate_graph(output: str, data: Mapping[str, Any]) -> str:
    relations = _rows(data.get("relations"))
    errors = _string_list(data.get("errors"))
    if not output.endswith("</retrieval>") or (not relations and not errors):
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
    return output.removesuffix("</retrieval>") + "\n" + "\n".join(notes) + "\n</retrieval>"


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
