"""Expand chat search hits with their current parent-text context.

Ports ``PluginMerge.resolveParentChunks`` from Tencent/WeKnora. Chunk reads
remain behind an authorized storage boundary so shared knowledge bases keep
their repository-level access checks.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
import json
import logging
import re
from typing import Protocol

from rag_agentic.application.chat_merge_deduplication import capture_image_evidence
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit

logger = logging.getLogger(__name__)

_IMAGE_CHILD_TYPES = frozenset({"image_ocr", "image_caption", "image_vector"})
_IMAGE_INFO_TYPES = frozenset({"image_ocr", "image_caption"})
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_IMAGE_SRC = re.compile(r"(?i)<img\b([^>]*?)\ssrc\s*=\s*(['\"])(.*?)\2([^>]*)>")
_MIN_OVERLAP_RUNES = 12
_SEARCH_SPAN = 400


class ParentChunkStorage(Protocol):
    """Authorized chunk batch reads required by parent expansion."""

    def fetch_chunks_by_ids(self, tenant_id: int, ids: Sequence[str]) -> Sequence[ChunkRecord]: ...

    def fetch_chunks_by_parent_ids(
        self, tenant_id: int, parent_ids: Sequence[str]
    ) -> Sequence[ChunkRecord]: ...


class ChatParentChunkExpander:
    """Restore current parent context while keeping image evidence scoped."""

    def __init__(self, storage: ParentChunkStorage) -> None:
        self._storage = storage

    def expand(
        self, tenant_id: int, results: Sequence[SearchHit]
    ) -> tuple[SearchHit, ...]:
        if not results:
            return ()
        parent_ids = _unique(
            result.parent_chunk_id for result in results if result.parent_chunk_id
        )
        if not parent_ids:
            return tuple(capture_image_evidence(result) or result for result in results)

        try:
            parents = self._storage.fetch_chunks_by_ids(tenant_id, parent_ids)
        except Exception:
            logger.warning("Chat parent chunk lookup failed", exc_info=True)
            return tuple(capture_image_evidence(result) or result for result in results)
        parent_map = {chunk.id: chunk for chunk in parents}

        image_text_parent_ids = {
            result.parent_chunk_id
            for result in results
            if result.chunk_type in _IMAGE_CHILD_TYPES and result.parent_chunk_id
        }
        grandparent_ids = _unique(
            parent.parent_chunk_id
            for parent in parents
            if parent.id in image_text_parent_ids
            and parent.parent_chunk_id
            and parent.chunk_type == "text"
            and parent.parent_chunk_id not in parent_map
        )
        if grandparent_ids:
            try:
                grandparents = self._storage.fetch_chunks_by_ids(tenant_id, grandparent_ids)
            except Exception:
                logger.warning("Chat grandparent chunk lookup failed", exc_info=True)
            else:
                parent_map.update({chunk.id: chunk for chunk in grandparents})

        text_child_ids = _scoped_text_child_ids(results, parent_map)
        scoped_image_info = _collect_scoped_image_info(self._storage, tenant_id, text_child_ids)

        expanded: list[SearchHit] = []
        for original in results:
            result = capture_image_evidence(original) or original
            parent_id = result.parent_chunk_id
            if not parent_id:
                expanded.append(result)
                continue

            if result.chunk_type == "text":
                parent = parent_map.get(parent_id)
                if (
                    parent is None
                    or not parent.content
                    or parent.chunk_type != "parent_text"
                ):
                    expanded.append(result)
                    continue
                image_info = _assign_scoped_image_info(
                    scoped_image_info, result.id, result.passage.content, result.image_info_json
                )
                parent_content = _prune_markdown_images(parent.content, image_info)
                content = join_chunk_content(parent_content, result.passage.content, "\n\n")
                expanded.append(
                    _rewrite_result(
                        result,
                        content=content,
                        image_info_json=image_info,
                        sub_chunk_ids=_append_once(result.sub_chunk_ids, result.id),
                    )
                )
                continue

            if result.chunk_type not in _IMAGE_CHILD_TYPES:
                expanded.append(result)
                continue

            text_parent = parent_map.get(parent_id)
            if text_parent is None or not text_parent.content or text_parent.chunk_type != "text":
                expanded.append(result)
                continue

            hit_image_info = result.image_info_json
            recognized_content = result.passage.content
            content_source = text_parent
            grandparent = parent_map.get(text_parent.parent_chunk_id)
            if (
                grandparent is not None
                and grandparent.chunk_type == "parent_text"
                and grandparent.content
            ):
                content_source = grandparent

            image_info = _assign_scoped_image_info(
                scoped_image_info, text_parent.id, recognized_content, hit_image_info
            )
            if not image_info and hit_image_info:
                image_info = _filter_image_info_by_content(text_parent.content, hit_image_info)
            text_content = _prune_markdown_images(text_parent.content, image_info)
            parent_content = _prune_markdown_images(content_source.content, image_info)
            content = join_chunk_content(parent_content, text_content, "\n\n")
            content = join_chunk_content(content, recognized_content, "\n\n")
            image_info = _clear_image_info_text(image_info, recognized_content, result.chunk_type)
            expanded.append(
                _rewrite_result(
                    result,
                    content=content,
                    image_info_json=image_info,
                    chunk_index=text_parent.chunk_index,
                    sub_chunk_ids=_append_once(result.sub_chunk_ids, result.id),
                )
            )
        return tuple(expanded)


def join_chunk_content(acc: str, next_content: str, separator: str) -> str:
    """Join current chunk bodies without trusting stale parser offsets."""
    if not acc:
        return next_content
    if not next_content:
        return acc
    if _contains_chunk_content(acc, next_content):
        return acc
    if _contains_chunk_content(next_content, acc):
        return next_content

    acc_window = list(acc[-_SEARCH_SPAN:])
    next_window = list(next_content[:_SEARCH_SPAN])
    max_overlap = min(len(acc_window), len(next_window))
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        if acc_window[-overlap:] == next_window[:overlap]:
            return acc + next_content[overlap:]
    return acc + separator + next_content


def _contains_chunk_content(container: str, contained: str) -> bool:
    return bool(
        container
        and contained
        and (container == contained or (len(contained) >= _MIN_OVERLAP_RUNES and contained in container))
    )


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _scoped_text_child_ids(
    results: Sequence[SearchHit], parent_map: Mapping[str, ChunkRecord]
) -> tuple[str, ...]:
    ids: list[str] = []
    for result in results:
        if not result.parent_chunk_id:
            continue
        if result.chunk_type == "text":
            parent = parent_map.get(result.parent_chunk_id)
            if parent is not None and parent.chunk_type == "parent_text":
                ids.append(result.id)
        elif result.chunk_type in _IMAGE_CHILD_TYPES:
            ids.append(result.parent_chunk_id)
    return _unique(ids)


def _collect_scoped_image_info(
    storage: ParentChunkStorage, tenant_id: int, chunk_ids: Sequence[str]
) -> dict[str, str]:
    if not chunk_ids:
        return {}
    try:
        children = storage.fetch_chunks_by_parent_ids(tenant_id, chunk_ids)
    except Exception:
        logger.warning("Chat child image metadata lookup failed", exc_info=True)
        return {}

    text_to_parent: dict[str, str] = {}
    text_children: list[str] = []
    aggregate: dict[str, dict[str, dict[str, object]]] = {}

    def add_info(target_id: str, child: ChunkRecord) -> None:
        if not child.image_info_json:
            return
        try:
            infos = json.loads(child.image_info_json)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(infos, list):
            return
        by_url = aggregate.setdefault(target_id, {})
        for raw in infos:
            if not isinstance(raw, dict):
                continue
            key = raw.get("url") or raw.get("original_url")
            if not isinstance(key, str) or not key:
                continue
            existing = by_url.get(key)
            if existing is None:
                by_url[key] = dict(raw)
            else:
                for field in ("ocr_text", "caption"):
                    if raw.get(field):
                        existing[field] = raw[field]

    for child in children:
        if not child.enabled:
            continue
        if child.chunk_type in _IMAGE_INFO_TYPES:
            add_info(child.parent_chunk_id, child)
        elif child.chunk_type == "text":
            text_children.append(child.id)
            text_to_parent[child.id] = child.parent_chunk_id

    if text_children:
        try:
            grandchildren = storage.fetch_chunks_by_parent_ids(tenant_id, text_children)
        except Exception:
            logger.warning("Chat image grandchild metadata lookup failed", exc_info=True)
        else:
            for child in grandchildren:
                target_id = text_to_parent.get(child.parent_chunk_id)
                if child.enabled and child.chunk_type in _IMAGE_INFO_TYPES and target_id:
                    add_info(target_id, child)

    result: dict[str, str] = {}
    for chunk_id, by_url in aggregate.items():
        if by_url:
            ordered = [by_url[key] for key in sorted(by_url)]
            result[chunk_id] = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    return result


def _assign_scoped_image_info(
    scoped: Mapping[str, str], chunk_id: str, content: str, fallback_json: str
) -> str:
    if scoped.get(chunk_id):
        return scoped[chunk_id]
    return _filter_image_info_by_content(content, fallback_json) if fallback_json else ""


def _image_urls(content: str) -> set[str]:
    urls = {match.group(2) for match in _MARKDOWN_IMAGE.finditer(content)}
    urls.update(
        match.group(3).strip()
        for match in _HTML_IMAGE_SRC.finditer(content)
        if match.group(3).strip()
    )
    return urls


def _image_info(raw: str) -> list[dict[str, object]]:
    try:
        values = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return [value for value in values if isinstance(value, dict)] if isinstance(values, list) else []


def _filter_image_info_by_content(content: str, raw: str) -> str:
    urls = _image_urls(content)
    infos = [
        info
        for info in _image_info(raw)
        if info.get("url") in urls or info.get("original_url") in urls
    ]
    return json.dumps(infos, ensure_ascii=False, separators=(",", ":")) if infos else ""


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
    filtered = re.sub(r"\n{3,}", "\n\n", filtered)
    return filtered.strip()


def _clear_image_info_text(raw: str, recognized: str, chunk_type: str) -> str:
    if not raw or not recognized:
        return raw
    infos = _image_info(raw)
    if not infos:
        return raw
    changed = False
    for info in infos:
        fields = (
            ("ocr_text",)
            if chunk_type == "image_ocr"
            else ("caption",)
            if chunk_type == "image_caption"
            else ("caption", "ocr_text")
            if chunk_type == "image_vector"
            else ()
        )
        for field in fields:
            if info.get(field) == recognized:
                info[field] = ""
                changed = True
                if chunk_type == "image_vector":
                    break
    return (
        json.dumps(infos, ensure_ascii=False, separators=(",", ":"))
        if changed
        else raw
    )


def _rewrite_result(
    result: SearchHit,
    *,
    content: str,
    image_info_json: str,
    chunk_index: int | None = None,
    sub_chunk_ids: tuple[str, ...],
) -> SearchHit:
    passage = replace(result.passage, content=content, image_info_json=image_info_json)
    return replace(
        result,
        passage=passage,
        image_info_json=image_info_json,
        chunk_index=result.chunk_index if chunk_index is None else chunk_index,
        content_rewritten=True,
        sub_chunk_ids=sub_chunk_ids,
    )


def _append_once(values: Sequence[str], value: str) -> tuple[str, ...]:
    return tuple(values) if value in values else (*values, value)


__all__ = ["ChatParentChunkExpander", "ParentChunkStorage", "join_chunk_content"]
