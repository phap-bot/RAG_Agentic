"""Normalize retrieval scores only when multiple store engines are mixed.

Ports ``EngineAwareNormalizer`` and the multi-engine guard from
``internal/application/service/retriever/normalizer.go`` and
``knowledgebase_search_fanout.go``. Vector drivers report cosine similarity;
keyword scores remain raw for rank-based RRF fusion.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_plan import VECTOR_RETRIEVER


@dataclass(frozen=True, slots=True)
class RetrieverResultBatch:
    """One engine/retriever result list, with its original engine identity."""

    engine_type: str
    retriever_type: str
    hits: tuple[SearchIndexHit, ...]


def clamp_similarity(score: float) -> float:
    """Clamp cosine similarity to [0, 1], mapping non-finite values safely."""
    if math.isnan(score) or score <= 0 or score == -math.inf:
        return 0.0
    if score >= 1 or score == math.inf:
        return 1.0
    return score


def normalize_multi_store_scores(
    groups: Sequence[Sequence[RetrieverResultBatch]],
) -> tuple[tuple[RetrieverResultBatch, ...], ...]:
    """Clamp vector scores only when multi-store results span engine types.

    A single store returns its engine-native score untouched. Multiple stores
    backed by the same engine also retain native values; only mixed-engine
    result sets need a common similarity envelope before RRF.
    """
    copied = tuple(tuple(group) for group in groups)
    if len(copied) <= 1:
        return copied

    batches = [batch for group in copied for batch in group]
    if len(batches) < 2 or len({batch.engine_type for batch in batches}) < 2:
        return copied

    normalized: list[tuple[RetrieverResultBatch, ...]] = []
    for group in copied:
        normalized_group = []
        for batch in group:
            if batch.retriever_type != VECTOR_RETRIEVER:
                normalized_group.append(batch)
                continue
            hits = tuple(
                replace(hit, score=clamp_similarity(hit.score)) for hit in batch.hits
            )
            normalized_group.append(replace(batch, hits=hits))
        normalized.append(tuple(normalized_group))
    return tuple(normalized)


__all__ = [
    "RetrieverResultBatch",
    "clamp_similarity",
    "normalize_multi_store_scores",
]
