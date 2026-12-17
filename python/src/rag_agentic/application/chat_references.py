"""Build the model-facing RAG context from ranked chat references.

This ports Tencent/WeKnora's ``prepareMessagesWithModelContext`` from
``internal/application/service/chat_pipeline/references.go`` (see LICENSE).
The merge stage remains responsible for fetching and validating expanded
citation sources; this module consumes those sources when supplied.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any

from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import Message
from rag_agentic.models.model_context_registry import ModelContextRegistry


_logger = logging.getLogger(__name__)
_WEB_CHUNK_TYPE = "web_search"
_IMAGE_OCR = "image_ocr"
_IMAGE_CAPTION = "image_caption"
_IMAGE_VECTOR = "image_vector"
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_IMAGE_SRC = re.compile(
    r"(?i)<img\b([^>]*?)\ssrc\s*=\s*(['\"])(.*?)\2([^>]*)>"
)
_RETRIEVED_BODY_UNAVAILABLE = (
    "Retrieved source bodies could not be verified. Do not cite or infer facts from "
    "unavailable retrieval evidence."
)


@dataclass(frozen=True, slots=True)
class ChatReference:
    """The retrieval fields consumed while preparing a knowledge-chat prompt."""

    id: str
    content: str = ""
    knowledge_id: str = ""
    knowledge_base_id: str = ""
    knowledge_title: str = ""
    knowledge_filename: str = ""
    knowledge_source: str = ""
    chunk_type: str = ""
    chunk_index: int = 0
    image_info_json: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    citation_sources: tuple[ChatReference, ...] = ()
    content_rewritten: bool = False
    content_revision: int = 0
    parent_chunk_id: str = ""
    start_at: int = 0
    end_at: int = 0
    context_header: str = ""
    matched_content: str = ""
    chunk_metadata_json: str = ""
    source_locators: tuple[Mapping[str, Any], ...] = ()
    evidence_handles: tuple[str, ...] = ()
    sub_chunk_ids: tuple[str, ...] = ()

    @classmethod
    def from_search_hit(cls, hit: SearchHit) -> ChatReference:
        """Adapt the canonical hydrated retrieval result to the chat contract."""
        return cls(
            id=hit.id,
            content=hit.passage.content,
            knowledge_id=hit.knowledge_id,
            knowledge_base_id=hit.knowledge_base_id,
            knowledge_title=hit.knowledge_title,
            knowledge_filename=hit.knowledge_filename,
            knowledge_source=hit.knowledge_source,
            chunk_type=hit.chunk_type,
            chunk_index=hit.chunk_index,
            image_info_json=hit.image_info_json or str(hit.passage.image_info_json or ""),
            metadata=hit.metadata or {},
            content_revision=hit.content_revision,
            parent_chunk_id=hit.parent_chunk_id,
            start_at=hit.start_at,
            end_at=hit.end_at,
            context_header=hit.context_header,
            matched_content=hit.matched_content,
            chunk_metadata_json=hit.chunk_metadata_json,
            source_locators=hit.source_locators,
            evidence_handles=hit.evidence_handles,
            sub_chunk_ids=hit.sub_chunk_ids,
            content_rewritten=hit.content_rewritten,
            citation_sources=tuple(
                cls.from_search_hit(source) for source in hit.citation_sources
            ),
        )


@dataclass(frozen=True, slots=True)
class ChatDataAnalysisFailure:
    file_name: str = ""
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ChatReferenceInput:
    """Prepared prompt plus retrieval state consumed by Go's reference stage."""

    messages: Sequence[Message]
    rendered_contexts: str = ""
    merge_results: Sequence[ChatReference | None] = ()
    citations_enabled: bool | None = None
    faq_priority_enabled: bool = False
    truncation_candidates: int | None = None
    data_analysis_failure: ChatDataAnalysisFailure | None = None
    model_supports_vision: bool = False
    context_images: Sequence[str] = ()
    context_image_chunk_ids: Sequence[str] = ()
    user_image_count: int = 0


@dataclass(frozen=True, slots=True)
class PreparedChatReferences:
    messages: list[Message]
    model_context: ModelContextRegistry


def prepare_chat_references(request: ChatReferenceInput) -> PreparedChatReferences:
    """Replace positional retrieval context with request-local model handles."""
    registry = ModelContextRegistry(
        citations_enabled=request.citations_enabled is not False
    )
    messages = deepcopy(list(request.messages))
    if messages:
        messages[0].content = (
            messages[0].content.rstrip(" \t\r\n") + registry.protocol_prompt()
        )
    if not messages:
        return PreparedChatReferences(messages, registry)

    if not request.merge_results:
        _append_data_analysis_failure_note(messages, request.data_analysis_failure)
        return PreparedChatReferences(messages, registry)

    ordered = _expand_citation_sources(
        _ordered_references(request.merge_results, request.faq_priority_enabled)
    )
    knowledge_rows: list[dict[str, Any]] = []
    web_rows: list[dict[str, Any]] = []
    for result in ordered:
        if _is_web_reference(result):
            web_rows.append(
                {
                    "url": result.id,
                    "title": _first_title(result),
                    "snippet": result.content,
                    "published_at": result.metadata.get("published_at"),
                }
            )
            continue
        knowledge_rows.append(
            {
                "chunk_id": result.id,
                "knowledge_id": result.knowledge_id,
                "knowledge_base_id": result.knowledge_base_id,
                "knowledge_title": _first_title(result),
                "chunk_index": result.chunk_index,
                "chunk_type": result.chunk_type,
                "content": enriched_chat_passage(result),
            }
        )

    context_parts: list[str] = []
    if knowledge_rows:
        result_data: dict[str, Any] = {
            "display_type": "search_results",
            "results": knowledge_rows,
        }
        if request.truncation_candidates is not None:
            result_data["retrieval_shown"] = len(knowledge_rows)
            result_data["retrieval_candidates"] = request.truncation_candidates
        context_parts.append(
            registry.model_tool_result_for_tool(
                "",
                ToolResult(success=True, data=result_data),
            )
        )
    if web_rows:
        context_parts.append(
            registry.model_tool_result_for_tool(
                "",
                ToolResult(
                    success=True,
                    data={"display_type": "web_search_results", "results": web_rows},
                ),
            )
        )

    model_context = "\n".join(context_parts)
    if not model_context.strip():
        model_context = _RETRIEVED_BODY_UNAVAILABLE
    _replace_rendered_context(messages, request.rendered_contexts, model_context)

    if request.model_supports_vision and request.context_images:
        count = min(len(request.context_image_chunk_ids), len(request.context_images))
        note = _image_sources_note(
            registry,
            request.context_image_chunk_ids[:count],
            request.user_image_count,
        )
        if note:
            messages[-1].content += note
    _append_data_analysis_failure_note(messages, request.data_analysis_failure)
    return PreparedChatReferences(messages, registry)


def _ordered_references(
    results: Sequence[ChatReference | None], faq_priority_enabled: bool
) -> list[ChatReference | None]:
    if not faq_priority_enabled:
        return list(results)
    return [
        *[result for result in results if result is not None and result.chunk_type == "faq"],
        *[result for result in results if result is None or result.chunk_type != "faq"],
    ]


def _expand_citation_sources(
    results: Sequence[ChatReference | None],
) -> list[ChatReference]:
    expanded: list[ChatReference] = []
    seen: set[str] = set()
    for result in results:
        if result is None:
            continue
        sources = result.citation_sources
        if not sources and result.content_rewritten:
            continue
        for source in sources or (result,):
            if source.id not in seen:
                seen.add(source.id)
                expanded.append(source)
    return expanded


def _is_web_reference(reference: ChatReference) -> bool:
    return (
        reference.chunk_type.casefold() == _WEB_CHUNK_TYPE
        or reference.knowledge_source.casefold() == _WEB_CHUNK_TYPE
    )


def _first_title(reference: ChatReference) -> str:
    return reference.knowledge_title or reference.knowledge_filename


def _replace_rendered_context(
    messages: list[Message], rendered_contexts: str, model_context: str
) -> None:
    last = len(messages) - 1
    replaced = False
    if rendered_contexts:
        for index in dict.fromkeys((0, last)):
            if rendered_contexts in messages[index].content:
                messages[index].content = messages[index].content.replace(
                    rendered_contexts, model_context
                )
                replaced = True
    if not replaced:
        messages[last].content = model_context + "\n\n" + messages[last].content


def _append_data_analysis_failure_note(
    messages: list[Message], failure: ChatDataAnalysisFailure | None
) -> None:
    if failure is None or not messages:
        return
    target = failure.file_name.strip() or "the tabular document"
    reason = failure.reason.strip() or "SQL data analysis failed"
    messages[-1].content += (
        f'\n\n[Data Analysis Notice: Automated SQL data analysis on "{target}" '
        f"failed ({reason}). Do not manually calculate or fabricate exact totals, aggregations, "
        "or percentage shares from partial text excerpts; if answering the user's question "
        "requires exact statistics over this table, explicitly state that structured data "
        "analysis failed.]"
    )


def _image_info(image_info_json: str) -> list[dict[str, Any]]:
    if not image_info_json:
        return []
    try:
        value = json.loads(image_info_json)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(value, list):
        return []
    infos: list[dict[str, Any]] = []
    for item in value:
        if item is None:
            item = {}
        if not isinstance(item, dict):
            return []
        for key in ("sha256", "url", "original_url", "caption", "ocr_text"):
            if item.get(key) is not None and not isinstance(item.get(key), str):
                return []
        for key in ("start_pos", "end_pos"):
            raw = item.get(key)
            if raw is not None and (type(raw) is not int or not -(1 << 63) <= raw < (1 << 63)):
                return []
        if item.get("attrs") is not None and not isinstance(item.get("attrs"), dict):
            return []
        infos.append(item)
    return infos


def _image_urls_in_content(content: str) -> set[str]:
    urls = {match.group(2) for match in _MARKDOWN_IMAGE.finditer(content) if match.group(2)}
    urls.update(
        match.group(3).strip()
        for match in _HTML_IMAGE_SRC.finditer(content)
        if match.group(3).strip()
    )
    return urls


def _clear_image_text(image_info_json: str, recognized: str, chunk_type: str) -> str:
    if not image_info_json or not recognized:
        return image_info_json
    infos = _image_info(image_info_json)
    changed = False
    field_name = {
        _IMAGE_OCR: "ocr_text",
        _IMAGE_CAPTION: "caption",
    }.get(chunk_type)
    if field_name:
        for info in infos:
            if info.get(field_name) == recognized:
                info[field_name] = ""
                changed = True
    elif chunk_type == _IMAGE_VECTOR:
        for info in infos:
            if info.get("caption") == recognized:
                info["caption"] = ""
                changed = True
            elif info.get("ocr_text") == recognized:
                info["ocr_text"] = ""
                changed = True
    return json.dumps(infos, ensure_ascii=False, separators=(",", ":")) if changed else image_info_json


def _image_metadata(info: Mapping[str, Any]) -> str:
    lines = []
    caption = info.get("caption")
    ocr = info.get("ocr_text")
    if isinstance(caption, str) and caption.strip():
        lines.append("**Image caption:** " + caption.strip())
    if isinstance(ocr, str) and ocr.strip():
        lines.append("**Image text (OCR):** " + ocr.strip())
    return "> " + "\n> ".join("\n\n".join(lines).split("\n")) if lines else ""


def _enrich_images_for_chat(content: str, image_info_json: str) -> str:
    infos = _image_info(image_info_json)
    if not infos:
        return content
    by_url: dict[str, Mapping[str, Any]] = {}
    for info in infos:
        for key in ("url", "original_url"):
            url = info.get(key)
            if isinstance(url, str) and url:
                by_url[url] = info
    insertions: list[tuple[int, str]] = []
    for pattern, url_group, trim in ((_MARKDOWN_IMAGE, 2, False), (_HTML_IMAGE_SRC, 3, True)):
        for match in pattern.finditer(content):
            url = match.group(url_group)
            url = url.strip() if trim else url
            info = by_url.get(url)
            metadata = _image_metadata(info) if info is not None else ""
            if metadata:
                insertions.append((match.end(), "\n\n" + metadata))
    for position, text in sorted(insertions, reverse=True):
        content = content[:position] + text + content[position:]
    return content


def _append_image_links(content: str, image_info_json: str) -> str:
    present = _image_urls_in_content(content)
    for info in _image_info(image_info_json):
        raw_url = info.get("url") or info.get("original_url") or ""
        url = raw_url.strip() if isinstance(raw_url, str) else ""
        if not url or url in present:
            continue
        if content:
            content += "\n\n"
        content += f"![image]({url})"
        present.add(url)
        for key in ("url", "original_url"):
            alias = info.get(key)
            if isinstance(alias, str) and alias:
                present.add(alias)
    return content


def enriched_chat_passage(reference: ChatReference) -> str:
    """Expose relevant image references and matching caption/OCR to chat."""
    content, image_info = reference.content, reference.image_info_json
    if not content and not image_info:
        return ""
    if not image_info:
        return content
    if reference.chunk_type in {_IMAGE_OCR, _IMAGE_CAPTION, _IMAGE_VECTOR}:
        image_info = _clear_image_text(image_info, content, reference.chunk_type)
        content = _append_image_links(content, image_info)
    return _enrich_images_for_chat(content, image_info)


def _image_sources_note(
    registry: ModelContextRegistry, chunk_ids: Sequence[str], offset: int
) -> str:
    if not chunk_ids:
        return ""
    lines = ["Retrieved image sources (image numbers are 1-based within this message):"]
    for index, chunk_id in enumerate(chunk_ids, start=offset + 1):
        handle, found = registry.sources.chunk_handle(chunk_id)
        if found:
            lines.append(f"Image {index}: chunk {handle}.")
        else:
            lines.append(f"Image {index}: source unavailable; do not invent a citation.")
    return "\n\n" + "\n".join(lines)


def prepare_messages_with_search_results(
    messages: Sequence[Message],
    search_results: Sequence[SearchHit | None],
    *,
    rendered_contexts: str = "",
    citations_enabled: bool | None = None,
    faq_priority_enabled: bool = False,
    truncation_candidates: int | None = None,
    model_supports_vision: bool = False,
    context_images: Sequence[str] = (),
    context_image_chunk_ids: Sequence[str] = (),
    user_image_count: int = 0,
) -> PreparedChatReferences:
    """Adapter from hydrated knowledge search results into chat reference rows."""
    references = [
        ChatReference.from_search_hit(result) if result is not None else None
        for result in search_results
    ]
    return prepare_chat_references(
        ChatReferenceInput(
            messages=messages,
            rendered_contexts=rendered_contexts,
            merge_results=references,
            citations_enabled=citations_enabled,
            faq_priority_enabled=faq_priority_enabled,
            truncation_candidates=truncation_candidates,
            model_supports_vision=model_supports_vision,
            context_images=context_images,
            context_image_chunk_ids=context_image_chunk_ids,
            user_image_count=user_image_count,
        )
    )


__all__ = [
    "ChatDataAnalysisFailure",
    "ChatReference",
    "ChatReferenceInput",
    "PreparedChatReferences",
    "enriched_chat_passage",
    "prepare_chat_references",
    "prepare_messages_with_search_results",
]
