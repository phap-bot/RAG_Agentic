"""Expand short chat passages with adjacent chunks from the same knowledge."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
import logging
from typing import Protocol

from rag_agentic.application.chat_parent_expansion import join_chunk_content
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit

logger = logging.getLogger(__name__)
MIN_CONTEXT_LENGTH = 350
MAX_CONTEXT_LENGTH = 850


class NeighborChunkStorage(Protocol):
    """Authorized batch reads for retrieval hits and their linked neighbors."""

    def fetch_chunks_by_ids(self, tenant_id: int, ids: Sequence[str]) -> Sequence[ChunkRecord]: ...


class ChatNeighborExpander:
    """Expand short text hits, keeping the matched chunk whole and centered."""

    def __init__(self, storage: NeighborChunkStorage) -> None:
        self._storage = storage

    def expand(self, tenant_id: int, results: Sequence[SearchHit]) -> tuple[SearchHit, ...]:
        if not results:
            return ()
        targets = [
            (index, result)
            for index, result in enumerate(results)
            if result.id
            and result.passage.content
            and result.chunk_type == "text"
            and len(result.passage.content) < MIN_CONTEXT_LENGTH
        ]
        if not targets:
            return tuple(results)

        base_ids = _unique(result.id for _, result in targets)
        try:
            bases = self._storage.fetch_chunks_by_ids(tenant_id, base_ids)
        except Exception:
            logger.warning("Chat base chunk lookup failed", exc_info=True)
            return tuple(results)
        chunks: dict[str, ChunkRecord | None] = {chunk.id: chunk for chunk in bases}

        initial_neighbor_ids = _unique(
            neighbor_id
            for chunk in bases
            for neighbor_id in (chunk.previous_chunk_id, chunk.next_chunk_id)
            if neighbor_id and neighbor_id not in chunks
        )
        if initial_neighbor_ids:
            # This batch is only a prefetch. Go's equivalent leaves failed or
            # absent IDs uncached so the per-hit fetch below gets one chance
            # to recover from a transient lookup failure or incomplete batch.
            try:
                prefetched = self._storage.fetch_chunks_by_ids(
                    tenant_id, initial_neighbor_ids
                )
            except Exception:
                logger.warning("Chat neighbor prefetch failed", exc_info=True)
            else:
                chunks.update({chunk.id: chunk for chunk in prefetched})

        output = list(results)
        for output_index, result in targets:
            base = chunks.get(result.id)
            if base is None or not base.content or base.chunk_type != "text":
                continue

            previous_content = ""
            next_content = ""
            previous_ids: list[str] = []
            next_ids: list[str] = []
            previous_cursor = base.previous_chunk_id
            next_cursor = base.next_chunk_id
            _fetch_missing(self._storage, tenant_id, chunks, (previous_cursor, next_cursor))

            previous = chunks.get(previous_cursor) if previous_cursor else None
            if previous is not None and previous.knowledge_id == base.knowledge_id:
                previous_content = previous.content
                previous_ids.append(previous.id)
                previous_cursor = previous.previous_chunk_id
            else:
                previous_cursor = ""

            following = chunks.get(next_cursor) if next_cursor else None
            if following is not None and following.knowledge_id == base.knowledge_id:
                next_content = following.content
                next_ids.append(following.id)
                next_cursor = following.next_chunk_id
            else:
                next_cursor = ""

            merged = merge_ordered_content(
                previous_content, base.content, next_content, MAX_CONTEXT_LENGTH
            )
            while merged and len(merged) < MIN_CONTEXT_LENGTH and (previous_cursor or next_cursor):
                expanded = False
                if previous_cursor:
                    _fetch_missing(self._storage, tenant_id, chunks, (previous_cursor,))
                    previous = chunks.get(previous_cursor)
                    if previous is not None and previous.knowledge_id == base.knowledge_id:
                        previous_content = join_chunk_content(previous.content, previous_content, "\n\n")
                        previous_ids.insert(0, previous.id)
                        previous_cursor = previous.previous_chunk_id
                        expanded = True
                    else:
                        previous_cursor = ""

                merged = merge_ordered_content(
                    previous_content, base.content, next_content, MAX_CONTEXT_LENGTH
                )
                if len(merged) >= MIN_CONTEXT_LENGTH:
                    break

                if next_cursor:
                    _fetch_missing(self._storage, tenant_id, chunks, (next_cursor,))
                    following = chunks.get(next_cursor)
                    if following is not None and following.knowledge_id == base.knowledge_id:
                        next_content = join_chunk_content(next_content, following.content, "\n\n")
                        next_ids.append(following.id)
                        next_cursor = following.next_chunk_id
                        expanded = True
                    else:
                        next_cursor = ""
                if not expanded:
                    break

            if not merged:
                continue
            sub_chunk_ids = list(result.sub_chunk_ids)
            for identifier in (*previous_ids, *next_ids):
                if identifier and identifier not in sub_chunk_ids:
                    sub_chunk_ids.append(identifier)
            output[output_index] = replace(
                result,
                passage=replace(result.passage, content=merged),
                content_rewritten=True,
                sub_chunk_ids=tuple(sub_chunk_ids),
            )
        return tuple(output)


def merge_ordered_content(previous: str, base: str, following: str, max_length: int) -> str:
    """Keep the entire hit and spend remaining codepoint budget beside it."""
    previous_runes, next_runes = list(previous), list(following)
    budget = max(max_length - len(base), 0)
    previous_keep = min(len(previous_runes), budget // 2)
    next_keep = min(len(next_runes), budget - previous_keep)
    previous_keep = min(len(previous_runes), budget - next_keep)

    content = base
    if previous_keep > 0:
        content = join_chunk_content(
            "".join(previous_runes[-previous_keep:]), content, "\n\n"
        )
    if next_keep > 0:
        content = join_chunk_content(content, "".join(next_runes[:next_keep]), "\n\n")
    return content


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            unique.append(value)
    return tuple(unique)


def _fetch_missing(
    storage: NeighborChunkStorage,
    tenant_id: int,
    chunks: dict[str, ChunkRecord | None],
    identifiers: Sequence[str],
) -> None:
    missing = _unique(identifier for identifier in identifiers if identifier and identifier not in chunks)
    if not missing:
        return
    try:
        fetched = storage.fetch_chunks_by_ids(tenant_id, missing)
    except Exception:
        logger.warning("Chat neighbor chunk lookup failed", exc_info=True)
        fetched = ()
    found = {chunk.id for chunk in fetched}
    chunks.update({chunk.id: chunk for chunk in fetched})
    for identifier in missing:
        if identifier not in found:
            chunks[identifier] = None


__all__ = ["ChatNeighborExpander", "NeighborChunkStorage", "merge_ordered_content"]
