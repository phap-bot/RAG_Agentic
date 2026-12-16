"""Store-group partitioning and per-iteration request copies.

Ports the deterministic parts of ``knowledgebase_search_storegroup.go`` and
``knowledgebase_search_fanout.go``. Engine construction and concurrent I/O are
injected by the future storage adapter layer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from rag_agentic.application.knowledge_search import MAX_RETRIEVAL_POOL_SIZE
from rag_agentic.application.knowledge_search_plan import (
    FAQ_KNOWLEDGE_TYPE,
    VECTOR_RETRIEVER,
    KnowledgeBaseSearchInfo,
    RetrievalRequest,
)


IMAGE_VECTOR_THRESHOLD = 0.2
IMAGE_RECALL_WIDENING = 2


@dataclass(frozen=True, slots=True)
class StoreGroup:
    """KBs sharing one bound vector store and its owning tenant."""

    store_id: str
    owner_tenant_id: int
    knowledge_bases: tuple[KnowledgeBaseSearchInfo, ...]

    @property
    def knowledge_base_ids(self) -> tuple[str, ...]:
        return tuple(kb.id for kb in self.knowledge_bases)


@dataclass(frozen=True, slots=True)
class ImageRecall:
    """Image index opt-ins and the text threshold used by the same query."""

    knowledge_base_ids: frozenset[str] = frozenset()
    vector_threshold: float = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.knowledge_base_ids)


def group_knowledge_bases(
    knowledge_bases: Sequence[KnowledgeBaseSearchInfo],
    store_id_by_knowledge_base: dict[str, str | None],
) -> tuple[StoreGroup, ...]:
    """Partition by (bound store ID, owner tenant), preserving first-seen order."""
    groups: dict[tuple[str, int], list[KnowledgeBaseSearchInfo]] = {}
    for kb in knowledge_bases:
        store_id = store_id_by_knowledge_base.get(kb.id) or ""
        key = (store_id, kb.tenant_id)
        groups.setdefault(key, []).append(kb)
    return tuple(
        StoreGroup(store_id, owner_tenant_id, tuple(members))
        for (store_id, owner_tenant_id), members in groups.items()
    )


def all_base_params_empty(groups: Sequence[Sequence[RetrievalRequest]]) -> bool:
    """Tell whether every store group has no vector or keyword request."""
    return all(not requests for requests in groups)


def params_with_top_k(
    base_params: Sequence[RetrievalRequest],
    top_k: int,
    image_recall: ImageRecall = ImageRecall(),
) -> tuple[RetrievalRequest, ...]:
    """Copy requests with a new TopK, widening only document vectors for images."""
    updated: list[RetrievalRequest] = []
    for request in base_params:
        current = replace(request, top_k=top_k)
        if (
            image_recall.enabled
            and current.retriever_type == VECTOR_RETRIEVER
            and current.knowledge_type != FAQ_KNOWLEDGE_TYPE
        ):
            current = replace(
                current,
                top_k=min(
                    current.top_k + current.top_k // IMAGE_RECALL_WIDENING,
                    MAX_RETRIEVAL_POOL_SIZE,
                ),
                threshold=min(current.threshold, IMAGE_VECTOR_THRESHOLD),
            )
        updated.append(current)
    return tuple(updated)


__all__ = [
    "IMAGE_RECALL_WIDENING",
    "IMAGE_VECTOR_THRESHOLD",
    "ImageRecall",
    "StoreGroup",
    "all_base_params_empty",
    "group_knowledge_bases",
    "params_with_top_k",
]
