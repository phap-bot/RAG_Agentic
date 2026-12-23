"""Knowledge-search request contracts and deterministic retrieval policy.

Ports request boundary rules from ``internal/types/search.go``,
``internal/types/rerank.go``, ``internal/types/retrieval_config.go`` and the
Go knowledge-search service. Storage and vector-engine execution are injected
through the application service's backend protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence, TypeVar


DEFAULT_RETRIEVAL_TOP_K = 50
MAX_RETRIEVAL_POOL_SIZE = 500
MAX_REQUESTED_RESULTS = 200
_KnowledgeBaseT = TypeVar("_KnowledgeBaseT")


@dataclass(frozen=True, slots=True)
class RerankOptions:
    """Optional controls for the retrieval API rerank stage."""

    enabled: bool | None = None
    model_id: str = ""
    top_k: int = 0
    threshold: float | None = None

    def is_enabled(self) -> bool:
        return self.enabled is not False

    def validate(self) -> None:
        if self.top_k < 0:
            raise ValueError("rerank.top_k must not be negative")
        if self.top_k > MAX_REQUESTED_RESULTS:
            raise ValueError(
                f"rerank.top_k must not exceed {MAX_REQUESTED_RESULTS}"
            )


@dataclass(frozen=True, slots=True)
class KnowledgeSearchOptions:
    """Caller overrides; ``None`` thresholds preserve tenant settings."""

    vector_threshold: float | None = None
    keyword_threshold: float | None = None
    match_count: int = 0
    disable_keywords_match: bool = False
    disable_vector_match: bool = False
    parent_slot_aggregation: bool = False
    rerank: RerankOptions | None = None
    query_image: bytes = b""
    query_image_media_type: str = ""


@dataclass(frozen=True, slots=True)
class SearchParams:
    """Normalized shape passed through the knowledge retrieval pipeline."""

    query_text: str = ""
    query_embedding: tuple[float, ...] = ()
    vector_threshold: float = 0.0
    keyword_threshold: float = 0.0
    match_count: int = 0
    disable_keywords_match: bool = False
    disable_vector_match: bool = False
    knowledge_ids: tuple[str, ...] = ()
    tag_ids: tuple[str, ...] = ()
    scope_tag_ids: tuple[str, ...] = ()
    only_recommended: bool = False
    knowledge_base_ids: tuple[str, ...] = ()
    skip_context_enrichment: bool = False
    rerank: RerankOptions | None = None

    def with_normalized_match_count(self) -> SearchParams:
        """Return a value copy with the same positive, bounded count Go uses."""
        return replace(self, match_count=normalized_match_count(self.match_count))


@dataclass(frozen=True, slots=True)
class KnowledgeSearchTarget:
    """One tenant-owned KB or document scope from Go's SearchTarget."""

    knowledge_base_id: str
    tenant_id: int
    target_type: str = "knowledge_base"
    knowledge_ids: tuple[str, ...] = ()
    tag_ids: tuple[str, ...] = ()
    scope_tag_ids: tuple[str, ...] = ()
    disable_recall_thresholds: bool = False

    @property
    def has_retrieval_scope(self) -> bool:
        """Whether this target grants an effective KB, document, or tag scope."""
        return bool(self.knowledge_base_id) and (
            self.target_type == "knowledge_base"
            or bool(self.knowledge_ids)
            or bool(self.tag_ids)
            or bool(self.scope_tag_ids)
        )

    def recall_thresholds(self, vector_threshold: float, keyword_threshold: float) -> tuple[float, float]:
        if self.disable_recall_thresholds:
            return 0.0, 0.0
        return vector_threshold, keyword_threshold


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Tenant retrieval defaults, matching Go's effective-value methods."""

    embedding_top_k: int = 0
    vector_threshold: float = 0.0
    keyword_threshold: float = 0.0
    rerank_top_k: int = 0
    rerank_threshold: float = 0.0
    rerank_model_id: str = ""
    rrf_k: int = 0
    rrf_vector_weight: float = 0.0
    rrf_keyword_weight: float = 0.0

    def effective_embedding_top_k(self) -> int:
        return (
            self.embedding_top_k
            if self.embedding_top_k > 0
            else DEFAULT_RETRIEVAL_TOP_K
        )

    def effective_vector_threshold(self) -> float:
        return self.vector_threshold if self.vector_threshold > 0 else 0.15

    def effective_keyword_threshold(self) -> float:
        return self.keyword_threshold if self.keyword_threshold > 0 else 0.3

    def effective_rerank_top_k(self) -> int:
        return self.rerank_top_k if self.rerank_top_k > 0 else 10

    def effective_rerank_threshold(self) -> float:
        return self.rerank_threshold

    def effective_rrf_k(self) -> int:
        return self.rrf_k if self.rrf_k > 0 else 60

    def effective_rrf_weights(self) -> tuple[float, float]:
        if self.rrf_vector_weight == 0 and self.rrf_keyword_weight == 0:
            return 0.7, 0.3
        vector = (
            self.rrf_vector_weight if self.rrf_vector_weight > 0 else 0.7
        )
        keyword = (
            self.rrf_keyword_weight if self.rrf_keyword_weight > 0 else 0.3
        )
        return vector, keyword


@dataclass(frozen=True, slots=True)
class SearchPipelineSettings:
    """Retrieval settings consumed by the chat pipeline after tenant loading."""

    embedding_top_k: int = 0
    vector_threshold: float = 0.0
    keyword_threshold: float = 0.0
    rerank_top_k: int = 0
    rerank_threshold: float = 0.0
    parent_slot_aggregation: bool = False


def normalized_match_count(requested: int) -> int:
    """Resolve omitted/invalid counts and bound derived retrieval work."""
    if requested <= 0:
        return DEFAULT_RETRIEVAL_TOP_K
    return min(requested, MAX_RETRIEVAL_POOL_SIZE)


def initial_retrieval_depth(match_count: int, knowledge_base_count: int) -> int:
    """Return Go's 5x over-retrieval depth, floored and globally capped."""
    depth_per_base = max(match_count * 5, DEFAULT_RETRIEVAL_TOP_K)
    return min(depth_per_base * knowledge_base_count, MAX_RETRIEVAL_POOL_SIZE)


def effective_rerank_threshold(config: RetrievalConfig | None) -> float:
    """Use 0.2 only when no tenant config exists; an explicit zero is valid."""
    return 0.2 if config is None else config.effective_rerank_threshold()


def apply_knowledge_search_overrides(
    base: SearchPipelineSettings,
    options: KnowledgeSearchOptions,
) -> SearchPipelineSettings:
    """Copy tenant settings and apply request overrides like the Go service."""
    vector_threshold = (
        options.vector_threshold
        if options.vector_threshold is not None
        else base.vector_threshold
    )
    keyword_threshold = (
        options.keyword_threshold
        if options.keyword_threshold is not None
        else base.keyword_threshold
    )
    rerank_top_k = base.rerank_top_k
    rerank_threshold = base.rerank_threshold
    if options.match_count > 0:
        rerank_top_k = options.match_count
    if options.rerank is not None:
        if options.rerank.top_k > 0:
            rerank_top_k = options.rerank.top_k
        if options.rerank.threshold is not None:
            rerank_threshold = options.rerank.threshold
    return SearchPipelineSettings(
        embedding_top_k=max(base.embedding_top_k, rerank_top_k),
        vector_threshold=vector_threshold,
        keyword_threshold=keyword_threshold,
        rerank_top_k=rerank_top_k,
        rerank_threshold=rerank_threshold,
        parent_slot_aggregation=options.parent_slot_aggregation,
    )


def pick_primary_knowledge_base(
    knowledge_bases: Sequence[_KnowledgeBaseT],
    primary_id: str,
    *,
    id_of: Callable[[_KnowledgeBaseT], str],
) -> _KnowledgeBaseT | None:
    """Resolve the selected primary KB without silently pivoting to another."""
    return next((kb for kb in knowledge_bases if id_of(kb) == primary_id), None)
