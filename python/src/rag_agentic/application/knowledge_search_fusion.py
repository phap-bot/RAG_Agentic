"""Deterministic vector and keyword result fusion for knowledge search.

Ports the score normalization, per-list ranking, and weighted RRF policy from
``internal/application/service/knowledgebase_search_fusion.go``. Inputs are
immutable value objects, so fusion returns copies rather than mutating engine
responses that may also be used for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

from rag_agentic.application.knowledge_search import RetrievalConfig


VECTOR_RETRIEVER = "vector"
IMAGE_SOURCE_TYPE = 3  # Mirrors types.ImageSourceType (Chunk=0, Passage=1, Summary=2).


@dataclass(frozen=True, slots=True)
class SearchIndexHit:
    """A retrieval engine's scored chunk and the metadata needed downstream."""

    chunk_id: str
    knowledge_id: str
    knowledge_base_id: str
    score: float
    vector_score: float = 0.0
    match_type: int = 0
    content: str = ""
    source_type: int = 0


@dataclass(frozen=True, slots=True)
class RetrievalBatch:
    """One independently ranked list returned by one engine/parameter set."""

    retriever_type: str
    hits: tuple[SearchIndexHit, ...]


def classify_retrieval_results(
    batches: Sequence[RetrievalBatch],
) -> tuple[tuple[tuple[SearchIndexHit, ...], ...], tuple[tuple[SearchIndexHit, ...], ...]]:
    """Keep each engine's rank list separate and classify vector vs keyword."""
    vector_lists: list[tuple[SearchIndexHit, ...]] = []
    keyword_lists: list[tuple[SearchIndexHit, ...]] = []
    for batch in batches:
        if not batch.hits:
            continue
        target = vector_lists if batch.retriever_type == VECTOR_RETRIEVER else keyword_lists
        target.append(batch.hits)
    return tuple(vector_lists), tuple(keyword_lists)


def fuse_retrieval_results(
    batches: Sequence[RetrievalBatch],
    retrieval_config: RetrievalConfig | None = None,
) -> tuple[SearchIndexHit, ...]:
    """Classify and fuse batches with Go's vector-only, keyword-only, or RRF policy."""
    vectors, keywords = classify_retrieval_results(batches)
    return fuse_or_deduplicate(vectors, keywords, retrieval_config)


def fuse_or_deduplicate(
    vector_lists: Sequence[Sequence[SearchIndexHit]],
    keyword_lists: Sequence[Sequence[SearchIndexHit]],
    retrieval_config: RetrievalConfig | None = None,
) -> tuple[SearchIndexHit, ...]:
    """Fuse hybrid ranks, or normalize/deduplicate a single retriever family."""
    if not keyword_lists:
        return tuple(deduplicate_by_score(_flatten(vector_lists)))
    if not vector_lists:
        scaled = [
            rescale_unbounded_scores(hit_list) for hit_list in keyword_lists
        ]
        return tuple(deduplicate_by_score(_flatten(scaled)))
    return tuple(fuse_with_rrf(vector_lists, keyword_lists, retrieval_config))


def deduplicate_by_score(
    hits: Sequence[SearchIndexHit],
) -> list[SearchIndexHit]:
    """Keep each chunk's best score, then sort score descending and ID ascending."""
    best: dict[str, SearchIndexHit] = {}
    for hit in hits:
        current = best.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            best[hit.chunk_id] = hit
    return sorted(best.values(), key=_score_sort_key)


def rescale_unbounded_scores(
    hits: Sequence[SearchIndexHit],
) -> list[SearchIndexHit]:
    """Scale raw single-family BM25 scores to [0, 1] when the max exceeds 1."""
    finite_max = max(
        (
            hit.score
            for hit in hits
            if math.isfinite(hit.score) and hit.score > 0
        ),
        default=0.0,
    )
    if finite_max <= 1.0:
        return list(hits)

    scaled: list[SearchIndexHit] = []
    for hit in hits:
        score = hit.score
        if math.isnan(score) or score == -math.inf or score <= 0:
            score = 0.0
        elif score == math.inf:
            score = 1.0
        else:
            score /= finite_max
        scaled.append(replace(hit, score=score))
    return scaled


def best_ranks(
    rank_lists: Sequence[Sequence[SearchIndexHit]],
) -> dict[str, int]:
    """Get each chunk's best 1-based rank across independently sorted lists."""
    ranks: dict[str, int] = {}
    for rank_list in rank_lists:
        for position, hit in enumerate(deduplicate_by_score(rank_list), start=1):
            current = ranks.get(hit.chunk_id)
            if current is None or position < current:
                ranks[hit.chunk_id] = position
    return ranks


def fuse_with_rrf(
    vector_lists: Sequence[Sequence[SearchIndexHit]],
    keyword_lists: Sequence[Sequence[SearchIndexHit]],
    retrieval_config: RetrievalConfig | None = None,
) -> list[SearchIndexHit]:
    """Fuse independent rank lists using normalized weighted reciprocal rank."""
    config = retrieval_config or RetrievalConfig()
    k = config.effective_rrf_k()
    vector_weight, keyword_weight = config.effective_rrf_weights()
    max_score = (vector_weight + keyword_weight) / (k + 1)
    vector_ranks = best_ranks(vector_lists)
    keyword_ranks = best_ranks(keyword_lists)

    # Prefer vector metadata for shared chunks; keyword-only chunks keep their
    # own record. If several vector lists contain a chunk, retain the best score.
    info: dict[str, SearchIndexHit] = {}
    for hit in _flatten(vector_lists):
        current = info.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            info[hit.chunk_id] = hit
    for hit in _flatten(keyword_lists):
        info.setdefault(hit.chunk_id, hit)

    fused = []
    for chunk_id, hit in info.items():
        score = 0.0
        if chunk_id in vector_ranks:
            score += vector_weight / (k + vector_ranks[chunk_id])
        if chunk_id in keyword_ranks:
            score += keyword_weight / (k + keyword_ranks[chunk_id])
        fused.append(replace(hit, score=score / max_score))
    return sorted(fused, key=_score_sort_key)


def _flatten(
    rank_lists: Sequence[Sequence[SearchIndexHit]],
) -> list[SearchIndexHit]:
    return [hit for rank_list in rank_lists for hit in rank_list]


def _score_sort_key(hit: SearchIndexHit) -> tuple[float, str]:
    # Mirror Go's comparator: ordinary scores sort descending; ties (including
    # NaN comparisons) resolve by chunk ID to keep output stable.
    if math.isnan(hit.score):
        return (math.inf, hit.chunk_id)
    return (-hit.score, hit.chunk_id)


__all__ = [
    "RetrievalBatch",
    "IMAGE_SOURCE_TYPE",
    "SearchIndexHit",
    "best_ranks",
    "classify_retrieval_results",
    "deduplicate_by_score",
    "fuse_or_deduplicate",
    "fuse_retrieval_results",
    "fuse_with_rrf",
    "rescale_unbounded_scores",
]
