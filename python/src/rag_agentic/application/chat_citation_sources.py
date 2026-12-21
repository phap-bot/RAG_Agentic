"""Recover citeable chunk bodies after chat merge expands retrieval context.

Ports ``PluginMerge.attachCitationSources`` from Tencent/WeKnora's
``internal/application/service/chat_pipeline/citation_sources.go`` (see LICENSE).
The caller supplies already-authorized retrieval hits; SQL adapters still apply
the caller's KB policy to every chunk read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import json
import re
from typing import Protocol

from rag_agentic.application.chat_references import ChatReference
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.models.rerank_passage import validate_image_info

_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_IMAGE_SRC = re.compile(r"(?i)<img\b([^>]*?)\ssrc\s*=\s*(['\"])(.*?)\2([^>]*)>")
_RESOURCE_REFERENCE = re.compile(r"resource://[A-Za-z0-9_-]{22}(?![A-Za-z0-9_-])")
_IMAGE_CHILD_TYPES = frozenset({"image_ocr", "image_caption"})


class CitationChunkStorage(Protocol):
    """Authorized batch reads required by citation-source expansion."""

    def fetch_chunks_by_ids(self, tenant_id: int, ids: Sequence[str]) -> Sequence[ChunkRecord]: ...

    def fetch_chunks_by_parent_ids(
        self, tenant_id: int, parent_ids: Sequence[str]
    ) -> Sequence[ChunkRecord]: ...


class ChatCitationSourceExpander:
    """Attach independently citeable source chunks to rewritten chat hits."""

    def __init__(self, storage: CitationChunkStorage) -> None:
        self._storage = storage

    def attach(
        self, tenant_id: int, results: Sequence[ChatReference | None]
    ) -> tuple[ChatReference | None, ...]:
        # Go marks sub-chunk results rewritten before the first repository call.
        # Preserve that state even when retrieval of source bodies then fails so
        # the model-facing stage can fail closed instead of citing merged text.
        normalized = tuple(
            replace(result, content_rewritten=True)
            if result is not None and result.sub_chunk_ids and not result.content_rewritten
            else result
            for result in results
        )
        ids: set[str] = set()
        for result in normalized:
            if result is None:
                continue
            rewritten = result.content_rewritten or bool(result.sub_chunk_ids)
            if rewritten:
                ids.add(result.id)
                ids.update(item for item in result.sub_chunk_ids if item)
        if not ids:
            return normalized

        try:
            chunks = self._storage.fetch_chunks_by_ids(tenant_id, sorted(ids))
        except Exception:
            # Go returns without attaching sources when the anchor lookup fails.
            return normalized

        by_id: dict[str, ChunkRecord] = {chunk.id: chunk for chunk in chunks}
        parent_ids = {chunk.parent_chunk_id for chunk in chunks if chunk.parent_chunk_id}
        if parent_ids:
            try:
                ancestors = self._storage.fetch_chunks_by_ids(tenant_id, sorted(parent_ids))
            except Exception:
                ancestors = ()
            for chunk in ancestors:
                by_id[chunk.id] = chunk
                if chunk.parent_chunk_id:
                    parent_ids.add(chunk.parent_chunk_id)

        if parent_ids:
            try:
                siblings = self._storage.fetch_chunks_by_parent_ids(
                    tenant_id, sorted(parent_ids)
                )
            except Exception:
                siblings = ()
            for chunk in siblings:
                by_id[chunk.id] = chunk

        text_ids = tuple(
            chunk.id for chunk in by_id.values() if chunk.chunk_type == "text"
        )
        if text_ids:
            try:
                image_children = self._storage.fetch_chunks_by_parent_ids(
                    tenant_id, sorted(text_ids)
                )
            except Exception:
                image_children = ()
            for chunk in image_children:
                if chunk.chunk_type in _IMAGE_CHILD_TYPES:
                    by_id[chunk.id] = chunk

        output: list[ChatReference | None] = []
        for result in normalized:
            if result is None:
                output.append(None)
                continue
            rewritten = result.content_rewritten or bool(result.sub_chunk_ids)
            if not rewritten:
                output.append(result)
                continue

            anchor = by_id.get(result.id)
            if anchor is not None and anchor.content_revision != result.content_revision:
                output.append(replace(result, citation_sources=()))
                continue

            allowed_parents: set[str] = set()
            for identifier in (result.id, *result.sub_chunk_ids):
                chunk = by_id.get(identifier)
                if chunk is None:
                    continue
                allowed_parents.add(chunk.parent_chunk_id)
                parent = by_id.get(chunk.parent_chunk_id)
                if parent is not None and parent.chunk_type == "text":
                    allowed_parents.add(parent.parent_chunk_id)

            candidates = []
            for chunk in by_id.values():
                if (
                    not chunk.enabled
                    or chunk.knowledge_id != result.knowledge_id
                    or chunk.knowledge_base_id != result.knowledge_base_id
                    or not chunk.content
                    or chunk.chunk_type == "parent_text"
                ):
                    continue
                related = (
                    chunk.id == result.id
                    or chunk.id in result.sub_chunk_ids
                    or chunk.parent_chunk_id in allowed_parents
                )
                parent = by_id.get(chunk.parent_chunk_id)
                if parent is not None and chunk.chunk_type in _IMAGE_CHILD_TYPES:
                    related = related or parent.parent_chunk_id in allowed_parents
                if not related:
                    continue

                body = _prune_markdown_images(chunk.content, chunk.image_info_json)
                image_hit = (
                    chunk.chunk_type in _IMAGE_CHILD_TYPES
                    and bool(_filter_image_info(result.content, chunk.image_info_json))
                )
                if (
                    chunk.id == result.id
                    or chunk.id in result.sub_chunk_ids
                    or image_hit
                    or (body.strip() and body in result.content)
                ):
                    candidates.append(chunk)

            candidates.sort(key=lambda chunk: (chunk.chunk_index, chunk.id))
            sources = tuple(_source_reference(result, chunk) for chunk in candidates)
            output.append(
                replace(
                    result,
                    citation_sources=sources,
                    evidence_handles=_record_evidence(result, sources),
                )
            )
        return tuple(output)


def _source_reference(parent: ChatReference, chunk: ChunkRecord) -> ChatReference:
    try:
        metadata = chunk.metadata_json
        if isinstance(metadata, bytes):
            chunk_metadata = metadata.decode("utf-8")
        elif isinstance(metadata, str):
            chunk_metadata = metadata
        elif metadata is None:
            chunk_metadata = ""
        else:
            chunk_metadata = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, UnicodeDecodeError):
        chunk_metadata = ""
    return replace(
        parent,
        id=chunk.id,
        content=chunk.content,
        chunk_index=chunk.chunk_index,
        chunk_type=chunk.chunk_type,
        parent_chunk_id=chunk.parent_chunk_id,
        image_info_json=chunk.image_info_json,
        start_at=chunk.start_at,
        end_at=chunk.end_at,
        content_revision=chunk.content_revision,
        context_header=chunk.context_header,
        chunk_metadata_json=chunk_metadata,
        source_locators=chunk.source_locators,
        matched_content="",
        content_rewritten=False,
        sub_chunk_ids=(),
        citation_sources=(),
        evidence_handles=(),
    )


def _image_urls(content: str) -> set[str]:
    urls = {match.group(2) for match in _MARKDOWN_IMAGE.finditer(content) if match.group(2)}
    urls.update(
        match.group(3).strip()
        for match in _HTML_IMAGE_SRC.finditer(content)
        if match.group(3).strip()
    )
    return urls


def _image_info(image_info_json: str) -> list[dict[str, object]]:
    try:
        value = json.loads(image_info_json)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(value, list):
        return []
    infos: list[dict[str, object]] = []
    for item in value:
        # Go's []types.ImageInfo decoder accepts null as a zero value. Any
        # other malformed element makes the entire payload unusable.
        if item is None:
            continue
        if not isinstance(item, dict):
            return []
        try:
            validate_image_info(item)
        except (TypeError, ValueError):
            return []
        infos.append(item)
    return infos


def _filter_image_info(content: str, image_info_json: str) -> str:
    urls = _image_urls(content)
    matched = [
        info
        for info in _image_info(image_info_json)
        if info.get("url") in urls or info.get("original_url") in urls
    ]
    return json.dumps(matched, ensure_ascii=False, separators=(",", ":")) if matched else ""


def _prune_markdown_images(content: str, image_info_json: str) -> str:
    allowed = {
        url
        for info in _image_info(image_info_json)
        for url in (info.get("url"), info.get("original_url"))
        if isinstance(url, str) and url
    }
    filtered = _MARKDOWN_IMAGE.sub(
        lambda match: match.group(0) if match.group(2) in allowed else "", content
    )
    while "\n\n\n" in filtered:
        filtered = filtered.replace("\n\n\n", "\n\n")
    return filtered.strip()


def _record_evidence(
    result: ChatReference, sources: Sequence[ChatReference]
) -> tuple[str, ...]:
    seen: set[str] = set()
    handles: list[str] = []
    for text in (result.content, result.matched_content, result.image_info_json):
        for reference in _RESOURCE_REFERENCE.findall(text):
            if reference not in seen:
                seen.add(reference)
    for reference in result.evidence_handles:
        if reference not in seen:
            seen.add(reference)
            handles.append(reference)
    for source in sources:
        for reference in _RESOURCE_REFERENCE.findall(source.content):
            if reference not in seen:
                seen.add(reference)
                handles.append(reference)
        if source.chunk_type in _IMAGE_CHILD_TYPES and source.image_info_json:
            for info in _image_info(source.image_info_json):
                raw = info.get("url") or info.get("original_url")
                if isinstance(raw, str):
                    match = re.fullmatch(r"resource://([A-Za-z0-9_-]{22})", raw.strip())
                    if match:
                        reference = "resource://" + match.group(1)
                        if reference not in seen:
                            seen.add(reference)
                            handles.append(reference)
    return tuple(handles)


__all__ = ["ChatCitationSourceExpander", "CitationChunkStorage"]
