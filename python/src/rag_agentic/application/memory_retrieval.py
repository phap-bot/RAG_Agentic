"""Orchestrate lexical and semantic rankings for a memory recall request.

Ports ``mergeVectorHits`` and ``selectRecallWithTrace`` from the Go memory
service. Repository access and vector model execution are injected by callers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from rag_agentic.application.memory_lexical import (
    LexicalMemoryItem,
    lexical_ranking,
)
from rag_agentic.application.memory_rank_fusion import fuse_lexical_and_vector


@dataclass(frozen=True, slots=True)
class MemoryRankingTrace:
    lexical_hits: int
    vector_hits: int
    vector_outside_pool: int
    fused_candidates: int
    matched: int
    mode: str
    vector_skip_reason: str = ""


@dataclass(frozen=True, slots=True)
class MemoryRecallSelection:
    items: tuple[LexicalMemoryItem, ...]
    trace: MemoryRankingTrace


def merge_vector_hits(
    candidates: Sequence[LexicalMemoryItem | None],
    hits: Iterable[LexicalMemoryItem | None],
    exclude_ids: Mapping[str, object] | set[str] | frozenset[str] = frozenset(),
) -> tuple[list[int], list[LexicalMemoryItem | None], int]:
    """Map vector hits to candidate indexes and append items outside the pool."""
    pool = list(candidates)
    index_by_id = {
        item.id: index
        for index, item in enumerate(pool)
        if item is not None and item.id
    }
    ranking: list[int] = []
    added = 0
    for item in hits:
        if item is None or not item.id or item.id in exclude_ids:
            continue
        index = index_by_id.get(item.id)
        if index is None:
            index = len(pool)
            pool.append(item)
            index_by_id[item.id] = index
            added += 1
        ranking.append(index)
    return ranking, pool, added


def select_hybrid_recall(
    query: str,
    candidates: Sequence[LexicalMemoryItem | None],
    vector_hits: Iterable[LexicalMemoryItem | None] = (),
    *,
    max_items: int,
    rune_budget: int,
    exclude_ids: Mapping[str, object] | set[str] | frozenset[str] = frozenset(),
    vector_skip_reason: str = "",
) -> MemoryRecallSelection:
    """Fuse lexical and vector hits, then apply count and rune limits."""
    lexical = lexical_ranking(query, candidates)
    vector, pool, outside_pool = merge_vector_hits(candidates, vector_hits, exclude_ids)
    if vector:
        fused = fuse_lexical_and_vector(lexical, vector)
        mode = "hybrid"
    else:
        fused = lexical
        mode = "lexical_only" if lexical else "no_matches"

    selected: list[LexicalMemoryItem] = []
    used = 0
    if max_items > 0 and rune_budget >= 0:
        for index in fused:
            if len(selected) >= max_items:
                break
            if index < 0 or index >= len(pool):
                continue
            item = pool[index]
            if item is None:
                continue
            cost = len(item.content) + 3
            if used + cost > rune_budget:
                continue
            selected.append(item)
            used += cost

    trace = MemoryRankingTrace(
        lexical_hits=len(lexical),
        vector_hits=len(vector),
        vector_outside_pool=outside_pool,
        fused_candidates=len(fused) if vector else 0,
        matched=len(selected),
        mode=mode,
        vector_skip_reason=vector_skip_reason if not vector else "",
    )
    return MemoryRecallSelection(tuple(selected), trace)


__all__ = [
    "MemoryRankingTrace",
    "MemoryRecallSelection",
    "merge_vector_hits",
    "select_hybrid_recall",
]
