from dataclasses import replace
from threading import Lock
import time

from rag_agentic.application.knowledge_search import (
    KnowledgeSearchTarget,
    RetrievalConfig,
    RerankOptions,
    SearchParams,
)
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
)
from rag_agentic.application.knowledge_search_service import (
    KnowledgeSearchService,
    SearchHit,
    SearchIndexHit,
    SearchRerankDiagnostics,
)
from rag_agentic.application.model_service import RerankModelSelection
from rag_agentic.application.query_expansion import expand_query_variants
from rag_agentic.application.reranking import RerankDiagnostics, RerankResultSet
from rag_agentic.models.rerank_passage import PassageSource


class ModelServiceStub:
    def __init__(self, model_id="", model=None, error=None):
        self.selection = RerankModelSelection(model_id, "tenant" if model_id else "")
        self.model = model
        self.error = error
        self.resolve_calls = []
        self.get_calls = []

    def resolve_rerank_model(self, tenant_id, requested_model_id, configured_model_id):
        self.resolve_calls.append((tenant_id, requested_model_id, configured_model_id))
        if requested_model_id:
            return RerankModelSelection(requested_model_id, "request")
        return self.selection

    def get_rerank_model(self, tenant_id, model_id):
        self.get_calls.append((tenant_id, model_id))
        if self.error:
            raise self.error
        return self.model


class SearchBackendStub:
    def __init__(self, hits):
        self.hits = list(hits)
        self.candidate_calls = []
        self.process_calls = []
        self.images = []
        self.enriched = None

    def hybrid_search_candidates(
        self,
        tenant_id,
        knowledge_base_id,
        params,
        *,
        authorization_context=None,
        cancellation_event=None,
    ):
        self.candidate_calls.append((tenant_id, knowledge_base_id, params))
        self.candidate_authorization_context = authorization_context
        self.candidate_cancellation_event = cancellation_event
        return self.hits

    def process_search_results(
        self,
        tenant_id,
        chunks,
        primary_limit,
        skip_enrichment,
        expected_revisions=None,
        authorization_context=None,
    ):
        self.process_calls.append(
            (
                tenant_id,
                tuple(chunks),
                primary_limit,
                skip_enrichment,
                expected_revisions,
                authorization_context,
            )
        )
        if expected_revisions is None:
            return [
                hit(chunk.chunk_id, chunk.score, revision=1)
                for chunk in chunks[:primary_limit]
            ]
        return self.enriched if self.enriched is not None else [
            hit(chunk.chunk_id, chunk.score, revision=expected_revisions.get(chunk.chunk_id, 1))
            for chunk in chunks[:primary_limit]
        ]

    def read_chunk_image(self, tenant_id, result, cancellation_event):
        self.images.append((tenant_id, result.id, cancellation_event))
        return b"image"


def index_hit(identifier, score=0.5):
    return SearchIndexHit(identifier, f"knowledge-{identifier}", "kb", score)


def hit(identifier, score=0.5, revision=1):
    return SearchHit(
        identifier,
        PassageSource(content=f"passage {identifier}"),
        score,
        knowledge_id=f"knowledge-{identifier}",
        content_revision=revision,
    )


def test_disabled_rerank_returns_hybrid_results_without_model_resolution():
    backend = SearchBackendStub([index_hit("a")])
    model_service = ModelServiceStub()
    service = KnowledgeSearchService(backend, model_service)

    result = service.search(
        7,
        "kb",
        SearchParams(query_text="question", match_count=4, rerank=RerankOptions(enabled=False)),
    )

    assert [row.id for row in result.results] == ["a"]
    assert result.rerank == SearchRerankDiagnostics(
        outcome="disabled", candidate_count=1, result_count=1
    )
    assert backend.candidate_calls[0][2].match_count == 4
    assert backend.process_calls[0][2:4] == (4, False)
    assert model_service.resolve_calls == []


def test_authorization_context_reaches_candidate_retrieval_and_hydration():
    backend = SearchBackendStub([index_hit("a")])
    service = KnowledgeSearchService(backend, ModelServiceStub())
    authorization = KnowledgeSearchAuthorizationContext(SearchCaller(7, "caller", "viewer"))

    service.search(
        7,
        "kb",
        SearchParams(
            query_text="question", match_count=1, rerank=RerankOptions(top_k=1)
        ),
        authorization_context=authorization,
    )

    assert backend.candidate_authorization_context is authorization
    assert len(backend.process_calls) == 2
    assert [call[5] for call in backend.process_calls] == [authorization, authorization]


def test_no_model_expands_candidates_and_enriches_only_selected_results():
    backend = SearchBackendStub([index_hit(str(i), score=1 - i / 20) for i in range(15)])
    service = KnowledgeSearchService(backend, ModelServiceStub())

    result = service.search(
        7,
        "kb",
        SearchParams(query_text="question", match_count=3, rerank=RerankOptions(top_k=12)),
    )

    assert [row.id for row in result.results] == [str(i) for i in range(12)]
    assert result.rerank.outcome == "no_model"
    assert result.rerank.candidate_count == 15
    assert backend.candidate_calls[0][2].match_count == 12
    assert backend.process_calls[0][2:4] == (50, True)
    assert backend.process_calls[1][2:4] == (12, False)
    assert backend.process_calls[1][4] == {str(i): 1 for i in range(12)}


def test_model_tenant_override_and_revision_safe_enrichment(monkeypatch):
    backend = SearchBackendStub([index_hit("a"), index_hit("b")])
    backend.enriched = [hit("b", 0.2), hit("a", 0.3, revision=2)]
    model_service = ModelServiceStub("reranker", model=object())
    service = KnowledgeSearchService(backend, model_service)
    captured = {}

    def fake_rerank(model, query, docs, options, *, cancellation_event=None):
        captured["query"] = query
        captured["docs"] = docs
        captured["options"] = options
        return RerankResultSet(
            results=[replace(docs[1], score=0.91, metadata={"model_score": "0.9"})],
            indices=[1],
            diagnostics=RerankDiagnostics(
                applied=True,
                outcome="ok",
                effective_threshold=0.42,
                top_score=0.9,
                images_scored=1,
            ),
        )

    monkeypatch.setattr("rag_agentic.application.knowledge_search_service.rerank", fake_rerank)
    result = service.search(
        100,
        "kb",
        SearchParams(
            query_text="needle",
            match_count=2,
            vector_threshold=0.3,
            rerank=RerankOptions(model_id="reranker", threshold=0.42),
        ),
        retrieval_config=RetrievalConfig(rerank_model_id="pinned"),
        model_tenant_id=9,
    )

    # Go resolves/constructs caller-owned models while retrieval stays in the
    # execution tenant. The changed revision is reloaded without stale scores.
    assert model_service.resolve_calls == [(9, "reranker", "pinned")]
    assert model_service.get_calls == [(9, "reranker")]
    assert backend.candidate_calls[0][:2] == (100, "kb")
    assert captured["query"] == "needle"
    assert captured["options"].threshold == 0.42
    assert captured["options"].top_k == 2
    assert result.rerank.applied is True
    assert result.rerank.images_scored == 1
    assert [row.id for row in result.results] == ["b", "a"]
    assert result.results[0].score == 0.91
    assert result.results[0].metadata == {"model_score": "0.9"}
    assert result.results[1].score == 0.3
    assert backend.process_calls[1][4] == {"b": 1}


def test_model_unavailable_falls_back_to_retrieval_order_and_can_skip_enrichment():
    backend = SearchBackendStub([index_hit("a"), index_hit("b")])
    service = KnowledgeSearchService(
        backend, ModelServiceStub("reranker", error=RuntimeError("offline"))
    )

    result = service.search(
        7,
        "kb",
        SearchParams(
            query_text="question",
            match_count=1,
            skip_context_enrichment=True,
            rerank=RerankOptions(top_k=2),
        ),
    )

    assert [row.id for row in result.results] == ["a", "b"]
    assert result.rerank.outcome == "model_unavailable"
    assert result.rerank.error == "offline"
    assert len(backend.process_calls) == 1


def test_low_recall_expansion_searches_targets_keyword_only_and_keeps_scope():
    backend = SearchBackendStub([index_hit("a")])
    service = KnowledgeSearchService(backend, ModelServiceStub())
    authorization = KnowledgeSearchAuthorizationContext(SearchCaller(7, "caller", "viewer"))
    targets = (
        KnowledgeSearchTarget(
            "kb-docs",
            7,
            target_type="knowledge",
            knowledge_ids=("doc-1", "doc-2"),
            tag_ids=("tag-a",),
            scope_tag_ids=("scope-a",),
            disable_recall_thresholds=True,
        ),
        KnowledgeSearchTarget("kb-shared", 41),
    )

    results = service.expand_low_recall(
        current_result_count=2,
        rewrite_query="如何查找 RAG 向量数据库配置",
        original_query="请找出 RAG 向量数据库配置",
        targets=targets,
        embedding_top_k=5,
        rerank_top_k=3,
        vector_threshold=0.7,
        keyword_threshold=0.5,
        authorization_context=authorization,
    )

    variants = expand_query_variants(
        "如何查找 RAG 向量数据库配置", "请找出 RAG 向量数据库配置"
    )
    assert len(backend.candidate_calls) == len(variants) * len(targets)
    assert len(results) == len(backend.candidate_calls)
    assert {row.knowledge_base_id for row in results} == {"kb-docs", "kb-shared"}
    for tenant_id, kb_id, params in backend.candidate_calls:
        assert params.disable_vector_match is True
        assert params.disable_keywords_match is False
        assert params.match_count == 10
        assert params.skip_context_enrichment is True
        assert params.keyword_threshold == (0.0 if kb_id == "kb-docs" else 0.4)
        assert params.vector_threshold == (0.0 if kb_id == "kb-docs" else 0.7)
        assert params.tag_ids == (("tag-a",) if kb_id == "kb-docs" else ())
        assert params.scope_tag_ids == (("scope-a",) if kb_id == "kb-docs" else ())
        assert params.knowledge_ids == (("doc-1", "doc-2") if kb_id == "kb-docs" else ())
        assert tenant_id == (7 if kb_id == "kb-docs" else 41)
    assert all(call[5] is authorization for call in backend.process_calls)


def test_low_recall_expansion_obeys_trigger_and_keyword_disable_guards():
    backend = SearchBackendStub([index_hit("a")])
    service = KnowledgeSearchService(backend, ModelServiceStub())
    shared = dict(
        rewrite_query="How to search vector databases",
        original_query="Find vector databases",
        targets=(KnowledgeSearchTarget("kb", 7),),
        embedding_top_k=4,
        rerank_top_k=2,
        vector_threshold=0.2,
        keyword_threshold=0.3,
    )

    assert service.expand_low_recall(current_result_count=4, **shared) == ()
    assert service.expand_low_recall(
        current_result_count=0, enabled=False, **shared
    ) == ()
    assert service.expand_low_recall(
        current_result_count=0, disable_keywords_match=True, **shared
    ) == ()
    assert backend.candidate_calls == []


def test_low_recall_expansion_caps_parallel_search_jobs_at_sixteen():
    class ConcurrentBackend(SearchBackendStub):
        def __init__(self):
            super().__init__([])
            self.lock = Lock()
            self.active = 0
            self.maximum = 0

        def hybrid_search_candidates(self, *_args, **_kwargs):
            with self.lock:
                self.active += 1
                self.maximum = max(self.maximum, self.active)
            time.sleep(0.005)
            with self.lock:
                self.active -= 1
            return []

    backend = ConcurrentBackend()
    service = KnowledgeSearchService(backend, ModelServiceStub())
    targets = tuple(KnowledgeSearchTarget(f"kb-{i}", 7) for i in range(20))

    assert service.expand_low_recall(
        current_result_count=0,
        rewrite_query='Find "vector search" behavior, across many knowledge databases',
        original_query="find vector search",
        targets=targets,
        embedding_top_k=5,
        rerank_top_k=3,
        vector_threshold=0.2,
        keyword_threshold=0.3,
    ) == ()
    assert backend.maximum > 1
    assert backend.maximum <= 16


def test_low_recall_expansion_keeps_search_errors_local_to_one_job():
    class PartiallyFailingBackend(SearchBackendStub):
        def hybrid_search_candidates(self, tenant_id, knowledge_base_id, params, **kwargs):
            if knowledge_base_id == "kb-failing":
                raise RuntimeError("store unavailable")
            return [index_hit("ok")]

    service = KnowledgeSearchService(PartiallyFailingBackend([]), ModelServiceStub())
    results = service.expand_low_recall(
        current_result_count=0,
        rewrite_query="How to search knowledge bases",
        original_query="search knowledge bases",
        targets=(KnowledgeSearchTarget("kb-failing", 7), KnowledgeSearchTarget("kb-ok", 7)),
        embedding_top_k=5,
        rerank_top_k=3,
        vector_threshold=0.2,
        keyword_threshold=0.3,
    )
    assert results
    assert all(result.knowledge_base_id == "kb-ok" for result in results)
