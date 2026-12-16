from dataclasses import replace

from rag_agentic.application.knowledge_search import RetrievalConfig, RerankOptions, SearchParams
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
