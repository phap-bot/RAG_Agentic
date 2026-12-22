"""Merge lexical and semantic memory orderings with reciprocal rank fusion.

Ports the ranking helpers in ``internal/application/service/memory/vector.go``.
The source signals have incompatible score scales, so fusion uses only ranks.
"""

from __future__ import annotations

from collections.abc import Sequence

RRF_K = 60.0
MIN_VECTOR_FANOUT = 20
VECTOR_FANOUT_MULTIPLIER = 4


def vector_fanout(max_items: int) -> int:
    """Request enough semantic candidates to survive fusion and budget skips."""
    return max(MIN_VECTOR_FANOUT, max_items * VECTOR_FANOUT_MULTIPLIER)


def fuse_rankings(*rankings: Sequence[int]) -> list[int]:
    """Fuse ranked index lists, keeping first-seen order for equal RRF scores."""
    scores: dict[int, float] = {}
    first_seen: list[int] = []
    seen: set[int] = set()
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            scores[index] = scores.get(index, 0.0) + 1.0 / (RRF_K + rank)
            if index not in seen:
                seen.add(index)
                first_seen.append(index)
    first_seen.sort(key=scores.__getitem__, reverse=True)
    return first_seen


def fuse_lexical_and_vector(lexical: Sequence[int], vector: Sequence[int]) -> list[int]:
    """Named entry point for the two memory recall ranking sources."""
    return fuse_rankings(lexical, vector)


__all__ = [
    "MIN_VECTOR_FANOUT",
    "RRF_K",
    "VECTOR_FANOUT_MULTIPLIER",
    "fuse_lexical_and_vector",
    "fuse_rankings",
    "vector_fanout",
]
