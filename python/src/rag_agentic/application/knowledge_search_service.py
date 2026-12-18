"""Application orchestration for hybrid knowledge search with reranking.

This ports ``HybridSearchWithRerank`` service policy. The backend protocol is
the seam for SQL hydration and configured retrieval engines; neither the
rerank model nor search storage is constructed here.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import logging
from threading import Event
from typing import Mapping, Protocol, Sequence

from rag_agentic.application.knowledge_search import (
    MAX_RETRIEVAL_POOL_SIZE,
    DEFAULT_RETRIEVAL_TOP_K,
    KnowledgeSearchTarget,
    RetrievalConfig,
    RerankOptions as SearchRerankOptions,
    SearchParams,
    effective_rerank_threshold,
    normalized_match_count,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
)
from rag_agentic.application.model_service import ModelService
from rag_agentic.application.reranking import (
    DEFAULT_FALLBACK_MIN_SCORE,
    RerankDocument,
    RerankOptions as EngineRerankOptions,
    RerankResultSet,
    image_keep_score_for,
    rerank,
)
from rag_agentic.models.rerank_passage import PassageSource
from rag_agentic.application.query_expansion import expand_query_variants

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Hydrated result plus the fields used by rerank and revision checks."""

    id: str
    passage: PassageSource
    score: float
    match_type: int = 0
    vector_score: float = 0.0
    knowledge_id: str = ""
    knowledge_source: str = ""
    metadata: Mapping[str, str] | None = None
    content_revision: int = 0
    chunk_index: int = 0
    start_at: int = 0
    end_at: int = 0
    seq: int = 0
    knowledge_title: str = ""
    knowledge_filename: str = ""
    knowledge_channel: str = ""
    knowledge_description: str = ""
    knowledge_custom_metadata: str = ""
    chunk_type: str = ""
    parent_chunk_id: str = ""
    image_info_json: str = ""
    chunk_metadata_json: str = ""
    context_header: str = ""
    matched_content: str = ""
    knowledge_base_id: str = ""
    source_locators: tuple[Mapping[str, object], ...] = ()
    matched_images: tuple[Mapping[str, str], ...] = ()
    # Merge-only fields used to preserve independently citeable evidence when
    # retrieval content has been expanded around the ranked chunk.
    sub_chunk_ids: tuple[str, ...] = ()
    content_rewritten: bool = False
    citation_sources: tuple[SearchHit, ...] = ()
    evidence_handles: tuple[str, ...] = ()


class KnowledgeSearchBackend(Protocol):
    """Storage and retrieval operations used by the application orchestrator."""

    def hybrid_search_candidates(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        params: SearchParams,
        *,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
        cancellation_event: Event | None = None,
    ) -> Sequence[SearchIndexHit]: ...

    def process_search_results(
        self,
        tenant_id: int,
        chunks: Sequence[SearchIndexHit],
        primary_limit: int,
        skip_enrichment: bool,
        expected_revisions: Mapping[str, int] | None = None,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
    ) -> Sequence[SearchHit]: ...

    def read_chunk_image(
        self,
        tenant_id: int,
        result: SearchHit,
        cancellation_event: Event | None,
    ) -> bytes: ...


@dataclass(frozen=True, slots=True)
class SearchRerankDiagnostics:
    applied: bool = False
    outcome: str = ""
    model_id: str = ""
    model_source: str = ""
    threshold: float = 0.0
    effective_threshold: float = 0.0
    top_score: float = 0.0
    candidate_count: int = 0
    result_count: int = 0
    images_scored: int = 0
    images_kept: int = 0
    error: str = ""


@dataclass(frozen=True, slots=True)
class KnowledgeSearchResult:
    results: tuple[SearchHit, ...]
    rerank: SearchRerankDiagnostics | None = None


class KnowledgeSearchService:
    """Run retrieval, model selection, rerank and context enrichment in order."""

    def __init__(
        self,
        backend: KnowledgeSearchBackend,
        model_service: ModelService,
    ) -> None:
        self._backend = backend
        self._model_service = model_service

    def search(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        params: SearchParams,
        *,
        retrieval_config: RetrievalConfig | None = None,
        model_tenant_id: int | None = None,
        cancellation_event: Event | None = None,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
    ) -> KnowledgeSearchResult:
        """Run a hybrid search; explicit disabled rerank returns raw recall rows.

        ``model_tenant_id`` is the requesting tenant when a shared KB search
        executes under its owner's storage scope, matching Go's caller-tenant
        override for model lookup.
        """
        options = params.rerank
        if options is not None:
            options.validate()
        normalized = params.with_normalized_match_count()
        if options is None or not options.is_enabled():
            return self._search_without_rerank(
                tenant_id,
                knowledge_base_id,
                normalized,
                options,
                authorization_context,
                cancellation_event,
            )

        top_k = options.top_k or normalized.match_count
        top_k = min(top_k, MAX_RETRIEVAL_POOL_SIZE)
        selected_model = self._model_service.resolve_rerank_model(
            model_tenant_id if model_tenant_id is not None else tenant_id,
            options.model_id,
            retrieval_config.rerank_model_id if retrieval_config is not None else "",
        )
        threshold = (
            options.threshold
            if options.threshold is not None
            else effective_rerank_threshold(retrieval_config)
        )
        diagnostics = SearchRerankDiagnostics(
            model_id=selected_model.model_id,
            model_source=selected_model.source,
            threshold=threshold,
            effective_threshold=threshold,
        )

        # Recall deep enough to honor rerank.top_k even for a small match_count.
        candidate_params = replace(
            normalized, match_count=max(normalized.match_count, top_k)
        )
        raw_candidates = self._backend.hybrid_search_candidates(
            tenant_id,
            knowledge_base_id,
            candidate_params,
            authorization_context=authorization_context,
            cancellation_event=cancellation_event,
        )
        if not raw_candidates:
            return KnowledgeSearchResult(
                (), replace(diagnostics, outcome="no_candidates")
            )

        pool = tuple(raw_candidates[:MAX_RETRIEVAL_POOL_SIZE])
        candidates = tuple(
            self._backend.process_search_results(
                tenant_id,
                pool,
                max(top_k, DEFAULT_RETRIEVAL_TOP_K),
                True,
                authorization_context=authorization_context,
            )
        )
        diagnostics = replace(diagnostics, candidate_count=len(candidates))
        if not candidates:
            return KnowledgeSearchResult(
                (), replace(diagnostics, outcome="no_candidates")
            )

        if not selected_model.model_id:
            final = candidates[:top_k]
            return self._with_optional_enrichment(
                tenant_id,
                normalized,
                pool,
                final,
                replace(
                    diagnostics,
                    outcome="no_model",
                    result_count=len(final),
                ),
                authorization_context,
            )

        try:
            model = self._model_service.get_rerank_model(
                model_tenant_id if model_tenant_id is not None else tenant_id,
                selected_model.model_id,
            )
        except Exception as exc:
            logger.warning(
                "rerank model unavailable model_id=%s tenant_id=%s: %s",
                selected_model.model_id,
                model_tenant_id if model_tenant_id is not None else tenant_id,
                exc,
            )
            final = candidates[:top_k]
            return self._with_optional_enrichment(
                tenant_id,
                normalized,
                pool,
                final,
                replace(
                    diagnostics,
                    outcome="model_unavailable",
                    result_count=len(final),
                    error=str(exc),
                ),
                authorization_context,
            )

        by_id = {candidate.id: candidate for candidate in candidates}

        def load_image(
            document: RerankDocument, event: Event | None
        ) -> bytes:
            candidate = by_id.get(document.id)
            if candidate is None:
                raise ValueError(f"rerank candidate {document.id!r} disappeared")
            return self._backend.read_chunk_image(tenant_id, candidate, event)

        rerank_input = tuple(_to_rerank_document(candidate) for candidate in candidates)
        scored = rerank(
            model,
            normalized.query_text,
            rerank_input,
            EngineRerankOptions(
                threshold=threshold,
                top_k=top_k,
                fallback_min_score=DEFAULT_FALLBACK_MIN_SCORE,
                load_image=load_image,
                image_keep_score=image_keep_score_for(normalized.vector_threshold),
            ),
            cancellation_event=cancellation_event,
        )
        mapped = replace(
            diagnostics,
            applied=scored.diagnostics.applied,
            outcome=scored.diagnostics.outcome,
            effective_threshold=scored.diagnostics.effective_threshold,
            top_score=scored.diagnostics.top_score,
            images_scored=scored.diagnostics.images_scored,
            images_kept=scored.diagnostics.images_kept,
            error=scored.diagnostics.error,
        )

        if mapped.outcome == "model_error":
            final = candidates[:top_k]
        else:
            final = _map_reranked_hits(candidates, scored)
        mapped = replace(mapped, result_count=len(final))
        return self._with_optional_enrichment(
            tenant_id,
            normalized,
            pool,
            final,
            mapped,
            authorization_context,
        )

    def expand_low_recall(
        self,
        *,
        current_result_count: int,
        rewrite_query: str,
        original_query: str,
        targets: Sequence[KnowledgeSearchTarget | None],
        embedding_top_k: int,
        rerank_top_k: int,
        vector_threshold: float,
        keyword_threshold: float,
        enabled: bool = True,
        disable_keywords_match: bool = False,
        cancellation_event: Event | None = None,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
    ) -> tuple[SearchHit, ...]:
        """Run Go's keyword-only fallback after the initial chat recall is low.

        Chat orchestration decides when this optional stage is enabled. Each
        expanded query searches every valid target concurrently, up to the Go
        worker limit, without rerunning vector recall or context enrichment.
        """
        if not enabled or current_result_count >= max(1, embedding_top_k):
            return ()
        if disable_keywords_match:
            logger.info("query expansion skipped reason=keyword_match_disabled")
            return ()
        expansions = expand_query_variants(rewrite_query, original_query)
        if not expansions:
            return ()

        expansion_top_k = max(embedding_top_k * 2, rerank_top_k * 2)
        expansion_top_k = normalized_match_count(expansion_top_k)
        expansion_keyword_threshold = keyword_threshold * 0.8
        jobs = [(query, target) for query in expansions for target in targets]
        concurrency = min(max(1, len(jobs)), 16)
        results: list[SearchHit] = []

        def search_one(query: str, target: KnowledgeSearchTarget | None) -> tuple[SearchHit, ...]:
            if target is None or not target.knowledge_base_id:
                return ()
            vector, keyword = target.recall_thresholds(
                vector_threshold, expansion_keyword_threshold
            )
            params = SearchParams(
                query_text=query,
                vector_threshold=vector,
                keyword_threshold=keyword,
                match_count=expansion_top_k,
                disable_vector_match=True,
                knowledge_ids=(
                    target.knowledge_ids if target.target_type == "knowledge" else ()
                ),
                tag_ids=target.tag_ids,
                scope_tag_ids=target.scope_tag_ids,
                skip_context_enrichment=True,
            ).with_normalized_match_count()
            try:
                raw = self._backend.hybrid_search_candidates(
                    target.tenant_id,
                    target.knowledge_base_id,
                    params,
                    authorization_context=authorization_context,
                    cancellation_event=cancellation_event,
                )
                if not raw:
                    return ()
                hydrated = self._backend.process_search_results(
                    target.tenant_id,
                    raw,
                    expansion_top_k,
                    True,
                    authorization_context=authorization_context,
                )
                return tuple(
                    replace(result, knowledge_base_id=target.knowledge_base_id)
                    for result in hydrated
                )
            except Exception:
                logger.warning(
                    "query expansion search failed kb_id=%s query=%s",
                    target.knowledge_base_id,
                    query,
                    exc_info=True,
                )
                return ()

        with ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="query-expansion"
        ) as executor:
            futures = [executor.submit(search_one, query, target) for query, target in jobs]
            for future in as_completed(futures):
                results.extend(future.result())
        return tuple(results)

    def _search_without_rerank(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        params: SearchParams,
        options: SearchRerankOptions | None,
        authorization_context: KnowledgeSearchAuthorizationContext | None,
        cancellation_event: Event | None,
    ) -> KnowledgeSearchResult:
        raw = self._backend.hybrid_search_candidates(
            tenant_id,
            knowledge_base_id,
            params,
            authorization_context=authorization_context,
            cancellation_event=cancellation_event,
        )
        results = (
            tuple(
                self._backend.process_search_results(
                    tenant_id,
                    raw,
                    params.match_count,
                    params.skip_context_enrichment,
                    authorization_context=authorization_context,
                )
            )
            if raw
            else ()
        )
        if options is None:
            return KnowledgeSearchResult(results)
        return KnowledgeSearchResult(
            results,
            SearchRerankDiagnostics(
                outcome="disabled",
                candidate_count=len(results),
                result_count=len(results),
            ),
        )

    def _with_optional_enrichment(
        self,
        tenant_id: int,
        params: SearchParams,
        pool: Sequence[SearchIndexHit],
        results: Sequence[SearchHit],
        diagnostics: SearchRerankDiagnostics,
        authorization_context: KnowledgeSearchAuthorizationContext | None,
    ) -> KnowledgeSearchResult:
        if params.skip_context_enrichment or not results:
            return KnowledgeSearchResult(tuple(results), diagnostics)

        chunk_by_id = {chunk.chunk_id: chunk for chunk in pool}
        reranked_by_id = {result.id: result for result in results}
        primary: list[SearchIndexHit] = []
        expected_revisions: dict[str, int] = {}
        for result in results:
            chunk = chunk_by_id.get(result.id)
            if chunk is None:
                continue
            primary.append(replace(chunk, score=result.score))
            expected_revisions[result.id] = result.content_revision

        enriched = self._backend.process_search_results(
            tenant_id,
            primary,
            len(primary),
            False,
            expected_revisions,
            authorization_context,
        )
        restored = []
        for result in enriched:
            reranked = reranked_by_id.get(result.id)
            restored.append(
                reranked
                if reranked is not None
                and reranked.content_revision == result.content_revision
                else result
            )
        return KnowledgeSearchResult(tuple(restored), diagnostics)


def _to_rerank_document(candidate: SearchHit) -> RerankDocument:
    return RerankDocument(
        id=candidate.id,
        passage=candidate.passage,
        score=candidate.score,
        match_type=candidate.match_type,
        vector_score=candidate.vector_score,
        knowledge_id=candidate.knowledge_id,
        knowledge_source=candidate.knowledge_source,
        metadata=dict(candidate.metadata) if candidate.metadata is not None else None,
    )


def _map_reranked_hits(
    candidates: Sequence[SearchHit],
    result: RerankResultSet,
) -> tuple[SearchHit, ...]:
    mapped = []
    for input_index, scored in zip(result.indices, result.results):
        if scored is None or not 0 <= input_index < len(candidates):
            continue
        original = candidates[input_index]
        mapped.append(
            replace(
                original,
                score=scored.score,
                metadata=dict(scored.metadata) if scored.metadata is not None else None,
            )
        )
    return tuple(mapped)
