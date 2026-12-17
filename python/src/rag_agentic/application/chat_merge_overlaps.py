"""Merge sequential retrieval chunks without trusting stale edit offsets.

Ports the current-content grouping and sequential merge policy from
``internal/application/service/chat_pipeline/merge_overlap.go``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
import logging

from rag_agentic.application.chat_merge_deduplication import inherit_image_evidence
from rag_agentic.application.chat_parent_expansion import join_chunk_content
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import validate_image_info

logger = logging.getLogger(__name__)
MIN_OVERLAP_RUNES = 12
DEFAULT_SEARCH_SPAN = 400


def group_and_merge_current_content(results: Sequence[SearchHit]) -> tuple[SearchHit, ...]:
    """Group by knowledge and chunk type, merge, then restore stable relevance order."""
    groups: dict[tuple[str, str], list[SearchHit]] = defaultdict(list)
    for result in results:
        groups[(result.knowledge_id, result.chunk_type)].append(result)

    merged = [
        item
        for (knowledge_id, _chunk_type), chunks in groups.items()
        for item in merge_sequential_chunks(knowledge_id, chunks)
    ]
    return tuple(
        sorted(
            merged,
            key=lambda item: (
                -item.score,
                item.knowledge_id,
                item.chunk_type,
                item.chunk_index,
                item.id,
            ),
        )
    )


def merge_sequential_chunks(knowledge_id: str, chunks: Sequence[SearchHit]) -> tuple[SearchHit, ...]:
    """Join adjacent/overlapping current bodies in chunk-index order."""
    if not chunks:
        return ()

    ordered = sorted(chunks, key=lambda item: (item.chunk_index, item.id))
    groups: list[tuple[SearchHit, int]] = [(ordered[0], ordered[0].chunk_index)]
    for current in ordered[1:]:
        last_chunk, last_index = groups[-1]
        situation = _classify_merge(last_chunk, last_index, current)
        if situation == "separate":
            groups.append((current, current.chunk_index))
            continue

        if situation == "extend":
            content = _append_trusted_content(
                last_chunk.passage.content,
                current.passage.content,
                last_chunk.end_at - current.start_at,
            )
            last_chunk = replace(last_chunk, end_at=current.end_at)
            warn_key = "image_merge"
        elif situation == "subsume":
            content = last_chunk.passage.content
            warn_key = "image_merge_contained"
        else:
            content = join_chunk_content(
                last_chunk.passage.content, current.passage.content, "\n\n"
            )
            warn_key = "image_merge_contained" if situation == "join_distinct" else "image_merge"

        last_chunk = _record_merged_child(last_chunk, current, content, warn_key, knowledge_id)
        last_chunk = replace(
            last_chunk,
            source_locators=_merge_locators(last_chunk.source_locators, current.source_locators),
        )
        groups[-1] = (last_chunk, max(last_index, current.chunk_index))

    # Go's per-group sort is stable and score-only; input order above is deterministic.
    return tuple(sorted((result for result, _ in groups), key=lambda item: -item.score))


def _classify_merge(last: SearchHit, last_index: int, current: SearchHit) -> str:
    if _chunk_trusted(last) and _chunk_trusted(current) and current.start_at >= last.start_at:
        if current.start_at > last.end_at:
            return "separate"
        if current.end_at > last.end_at:
            return "extend"
        if _contains_chunk_content(last.passage.content, current.passage.content):
            return "subsume"
        return "join_distinct"

    text_contained = _contains_chunk_content(last.passage.content, current.passage.content) or (
        _contains_chunk_content(current.passage.content, last.passage.content)
    )
    if not text_contained and current.chunk_index != last_index + 1:
        return "separate"
    return "join_text"


def _chunk_trusted(chunk: SearchHit) -> bool:
    return (
        chunk.content_revision == 0
        and not chunk.content_rewritten
        and chunk.end_at > chunk.start_at
        and len(chunk.passage.content) == chunk.end_at - chunk.start_at
    )


def _contains_chunk_content(container: str, contained: str) -> bool:
    return bool(
        container
        and contained
        and (container == contained or (len(contained) >= MIN_OVERLAP_RUNES and contained in container))
    )


def _append_trusted_content(acc: str, next_content: str, position_overlap: int) -> str:
    merged = _append_exact_overlap(acc, next_content, position_overlap)
    if merged is not None:
        return merged
    return _append_with_overlap(acc, next_content, position_overlap)


def _append_exact_overlap(acc: str, next_content: str, overlap: int) -> str | None:
    if not acc:
        return next_content
    if not next_content:
        return acc
    if overlap < 0:
        return None
    if overlap == 0:
        return acc + next_content
    if overlap > len(acc) or overlap > len(next_content):
        return None
    if acc[-overlap:] != next_content[:overlap]:
        return None
    return acc + next_content[overlap:]


def _append_with_overlap(acc: str, next_content: str, position_overlap: int) -> str:
    if not acc:
        return next_content
    if not next_content:
        return acc
    if position_overlap <= 0:
        return acc + next_content
    acc_runes, next_runes = list(acc), list(next_content)
    max_overlap = min(len(acc_runes), len(next_runes), max(position_overlap * 3, DEFAULT_SEARCH_SPAN))
    head_slack = max(position_overlap * 2, 320)
    for overlap in range(max_overlap, MIN_OVERLAP_RUNES - 1, -1):
        needle = acc_runes[-overlap:]
        search_end = min(len(next_runes), head_slack + len(needle))
        for position in range(max(0, search_end - len(needle) + 1)):
            if next_runes[position : position + overlap] == needle:
                return acc + "".join(next_runes[position + overlap :])
    return acc + next_content


def _record_merged_child(
    target: SearchHit, source: SearchHit, content: str, warn_key: str, knowledge_id: str
) -> SearchHit:
    target = inherit_image_evidence(target, source)
    sub_chunk_ids = target.sub_chunk_ids
    if source.id not in sub_chunk_ids:
        sub_chunk_ids = (*sub_chunk_ids, source.id)
    image_info = _merge_image_info(target.image_info_json, source.image_info_json, warn_key, knowledge_id)
    return replace(
        target,
        passage=replace(target.passage, content=content, image_info_json=image_info),
        image_info_json=image_info,
        sub_chunk_ids=sub_chunk_ids,
        source_locators=target.source_locators,
        score=max(target.score, source.score),
    )


def _merge_image_info(target_raw: str, source_raw: str, warn_key: str, knowledge_id: str) -> str:
    if not source_raw:
        return target_raw
    source = _decode_image_info(source_raw)
    if source is None:
        logger.warning("Merge %s: malformed source image info for %s", warn_key, knowledge_id)
        return target_raw
    if not source:
        return target_raw
    target = _decode_image_info(target_raw) if target_raw else []
    if target is None:
        logger.warning("Merge %s: malformed target image info for %s", warn_key, knowledge_id)
        return source_raw
    seen: set[str] = set()
    merged: list[dict[str, object]] = []
    for item in (*target, *source):
        url = item.get("url")
        if isinstance(url, str) and url and url not in seen:
            seen.add(url)
            merged.append(item)
    return json.dumps(merged, ensure_ascii=False, separators=(",", ":"))


def _decode_image_info(raw: str) -> list[dict[str, object]] | None:
    try:
        value = json.loads(raw)
        if not isinstance(value, list):
            return None
        infos: list[dict[str, object]] = []
        for item in value:
            if not isinstance(item, dict):
                return None
            validate_image_info(item)
            infos.append(dict(item))
        return infos
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _merge_locators(
    first: Sequence[Mapping[str, object]], second: Sequence[Mapping[str, object]]
) -> tuple[Mapping[str, object], ...]:
    merged = list(first)
    for locator in second:
        if locator not in merged:
            merged.append(locator)
    return tuple(merged)


__all__ = ["group_and_merge_current_content", "merge_sequential_chunks"]
