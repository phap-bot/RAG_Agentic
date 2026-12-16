"""Image-vector admission and refill policy for knowledge retrieval.

Ports the policy from ``internal/application/service/knowledgebase_search_image.go``.
Image rows use a separate threshold, while their captions are excluded from
keyword recall to prevent duplicate evidence.
"""

from __future__ import annotations

from dataclasses import replace
import logging
from typing import Callable, Sequence

from rag_agentic.application.knowledge_search_fusion import (
    IMAGE_SOURCE_TYPE,
    SearchIndexHit,
)
from rag_agentic.application.knowledge_search_groups import ImageRecall
from rag_agentic.application.knowledge_search_normalization import RetrieverResultBatch
from rag_agentic.application.knowledge_search_plan import (
    KEYWORD_RETRIEVER,
    VECTOR_RETRIEVER,
    RetrievalRequest,
)

IMAGE_VECTOR_THRESHOLD = 0.2
MAX_RETRIEVAL_POOL_SIZE = 500
logger = logging.getLogger(__name__)


def image_threshold(text_threshold: float) -> float:
    return min(text_threshold, IMAGE_VECTOR_THRESHOLD)


def is_image_hit(hit: SearchIndexHit | None) -> bool:
    return hit is not None and hit.source_type == IMAGE_SOURCE_TYPE


def stale_image(hit: SearchIndexHit | None, recall: ImageRecall) -> bool:
    return is_image_hit(hit) and hit.knowledge_base_id not in recall.knowledge_base_ids


def image_hit_drop_reason(
    hit: SearchIndexHit | None,
    retriever_type: str,
    recall: ImageRecall,
) -> str:
    if hit is None:
        return "nil_hit"
    image = is_image_hit(hit)
    if retriever_type == KEYWORD_RETRIEVER:
        return "duplicate_image_keyword" if image else ""
    if retriever_type != VECTOR_RETRIEVER:
        return ""
    if image:
        if stale_image(hit, recall):
            return "image_recall_disabled"
        if not hit.score >= image_threshold(recall.vector_threshold):
            return "below_image_threshold"
    elif recall.enabled and not hit.score >= recall.vector_threshold:
        return "below_text_threshold"
    return ""


def dropped_image(
    hit: SearchIndexHit | None,
    retriever_type: str,
    recall: ImageRecall,
) -> bool:
    if retriever_type == KEYWORD_RETRIEVER:
        return is_image_hit(hit)
    return stale_image(hit, recall)


def count_dropped_images(
    hits: Sequence[SearchIndexHit | None],
    retriever_type: str,
    recall: ImageRecall,
) -> int:
    return sum(dropped_image(hit, retriever_type, recall) for hit in hits)


def filter_image_hits(
    batches: Sequence[RetrieverResultBatch],
    recall: ImageRecall,
) -> tuple[RetrieverResultBatch, ...]:
    """Admit rows by modality and save raw similarity before normalization."""
    filtered = []
    for batch in batches:
        kept = []
        for hit in batch.hits:
            scored = (
                replace(hit, vector_score=hit.score)
                if batch.retriever_type == VECTOR_RETRIEVER
                else hit
            )
            if not image_hit_drop_reason(scored, batch.retriever_type, recall):
                kept.append(scored)
        filtered.append(replace(batch, hits=tuple(kept)))
    return tuple(filtered)


def keep_first_kept(
    hits: Sequence[SearchIndexHit],
    count: int,
    retriever_type: str,
    recall: ImageRecall,
) -> tuple[SearchIndexHit, ...]:
    kept = 0
    for index, hit in enumerate(hits):
        if dropped_image(hit, retriever_type, recall):
            continue
        kept += 1
        if kept == count:
            return tuple(hits[: index + 1])
    return tuple(hits)


def refill_dropped_image_rows(
    requests: Sequence[RetrievalRequest],
    batches: Sequence[RetrieverResultBatch],
    recall: ImageRecall,
    retrieve: Callable[[RetrievalRequest], RetrieverResultBatch | None],
) -> tuple[RetrieverResultBatch, ...]:
    """Best-effort TopK doubling to replace image rows that cannot be returned."""
    current = list(batches)
    for retriever_type in (VECTOR_RETRIEVER, KEYWORD_RETRIEVER):
        result_index = next(
            (
                index
                for index, batch in enumerate(current)
                if batch.retriever_type == retriever_type
                and count_dropped_images(batch.hits, retriever_type, recall) > 0
            ),
            None,
        )
        request_index = next(
            (
                index
                for index, request in enumerate(requests)
                if request.retriever_type == retriever_type
                and request.knowledge_type == ""
            ),
            None,
        )
        if result_index is None or request_index is None:
            continue

        request = requests[request_index]
        desired_count = request.top_k
        refilled = False
        while True:
            hits = current[result_index].hits
            dropped = count_dropped_images(hits, retriever_type, recall)
            if (
                len(hits) < request.top_k
                or len(hits) - dropped >= desired_count
                or request.top_k >= MAX_RETRIEVAL_POOL_SIZE
            ):
                break
            request = replace(
                request,
                top_k=min(2 * request.top_k, MAX_RETRIEVAL_POOL_SIZE),
            )
            try:
                expanded = retrieve(request)
            except Exception as exc:
                logger.warning(
                    "image-hit refill failed retriever=%s top_k=%d: %s",
                    retriever_type,
                    request.top_k,
                    exc,
                )
                break
            if expanded is None or expanded.retriever_type != retriever_type:
                logger.warning(
                    "image-hit refill returned an incomplete result retriever=%s top_k=%d",
                    retriever_type,
                    request.top_k,
                )
                break
            current[result_index] = expanded
            refilled = True
        if refilled:
            current[result_index] = replace(
                current[result_index],
                hits=keep_first_kept(
                    current[result_index].hits,
                    desired_count,
                    retriever_type,
                    recall,
                ),
            )
    return tuple(current)


__all__ = [
    "IMAGE_VECTOR_THRESHOLD",
    "count_dropped_images",
    "dropped_image",
    "filter_image_hits",
    "image_hit_drop_reason",
    "image_threshold",
    "is_image_hit",
    "keep_first_kept",
    "refill_dropped_image_rows",
    "stale_image",
]
