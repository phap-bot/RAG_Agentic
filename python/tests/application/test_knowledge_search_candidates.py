from threading import Event

import pytest

from rag_agentic.application.knowledge_search import SearchParams
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
    SearchReadGrant,
)
from rag_agentic.application.knowledge_search_candidates import (
    IncompatibleEmbeddingModelsError,
    KnowledgeSearchAccessDeniedError,
    KnowledgeSearchCandidateCoordinator,
    KnowledgeSearchStoreBindingInvalidError,
    KnowledgeSearchStoreUnavailableError,
    QueryEmbeddingDimensionError,
    ResolvedKnowledgeSearchEngine,
    StoreBindingForbiddenError,
    StoreBindingNotFoundError,
    StoreBindingUnavailableError,
    StoreOwnerTenantMissingError,
)
from rag_agentic.application.knowledge_search_fanout import GroupRetrieveOutcome
from rag_agentic.application.knowledge_search_fanout import RetrievalCancelledError
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_normalization import RetrieverResultBatch
from rag_agentic.application.knowledge_search_plan import (
    FAQ_KNOWLEDGE_TYPE,
    KnowledgeBaseSearchInfo,
    RetrieverCapabilities,
)


class CatalogStub:
    def __init__(self, knowledge_bases):
        self.knowledge_bases = {kb.id: kb for kb in knowledge_bases}
        self.calls = []
        self.cancellation_events = []

    def get_by_ids(self, knowledge_base_ids, *, cancellation_event=None):
        self.calls.append(tuple(knowledge_base_ids))
        self.cancellation_events.append(cancellation_event)
        return [
            self.knowledge_bases[identifier]
            for identifier in dict.fromkeys(knowledge_base_ids)
            if identifier in self.knowledge_bases
        ]


class EmbeddingStub:
    def __init__(self, vector=(0.1, 0.2), *, accepts_images=False):
        self.vector = vector
        self._accepts_images = accepts_images
        self.embed_calls = []
        self.image_calls = []

    def embed_query(
        self, owner_tenant_id, knowledge_base, query, cancellation_event=None
    ):
        self.embed_calls.append(
            (owner_tenant_id, knowledge_base.id, query, cancellation_event)
        )
        return self.vector

    def accepts_images(self, knowledge_base, cancellation_event=None):
        self.image_calls.append(knowledge_base.id)
        return self._accepts_images


class RetrieverStub:
    def __init__(self, engine_type):
        self.engine_type = engine_type
        self.calls = []

    def retrieve(self, requests, *, timeout_seconds, cancellation_event):
        self.calls.append((tuple(requests), timeout_seconds, cancellation_event))
        batches = []
        for request in requests:
            prefix = "faq" if request.knowledge_type == FAQ_KNOWLEDGE_TYPE else "doc"
            hit = SearchIndexHit(
                f"{prefix}-{request.retriever_type}",
                f"knowledge-{prefix}",
                request.knowledge_base_ids[0],
                1.25 if prefix == "doc" else 0.7,
            )
            batches.append(
                RetrieverResultBatch(
                    self.engine_type, request.retriever_type, (hit,)
                )
            )
        return GroupRetrieveOutcome(tuple(batches))


class EngineResolverStub:
    def __init__(self, engines, error=None):
        self.engines = engines
        self.error = error
        self.calls = []
        self.timeouts = []
        self.cancellation_events = []

    def resolve(
        self,
        owner_tenant_id,
        store_id,
        *,
        timeout_seconds,
        cancellation_event=None,
    ):
        self.calls.append((owner_tenant_id, store_id))
        self.timeouts.append(timeout_seconds)
        self.cancellation_events.append(cancellation_event)
        if self.error is not None:
            raise self.error
        return self.engines[(owner_tenant_id, store_id)]


def make_kb(
    identifier,
    *,
    tenant=7,
    kind="document",
    store="store-a",
    model="model-a",
    identity="model|endpoint|2",
    vector=True,
    keyword=True,
    dimension=2,
    image=False,
):
    return KnowledgeBaseSearchInfo(
        id=identifier,
        tenant_id=tenant,
        knowledge_type=kind,
        embedding_model_id=model,
        vector_enabled=vector,
        keyword_enabled=keyword,
        vector_store_id=store,
        embedding_identity=identity,
        embedding_dimension=dimension,
        image_vector_enabled=image,
    )


def make_coordinator(knowledge_bases, engine_resolver, embedding=None):
    embedding = embedding or EmbeddingStub()
    return KnowledgeSearchCandidateCoordinator(
        CatalogStub(knowledge_bases), embedding, engine_resolver
    ), embedding


def test_coordinator_authorizes_then_embeds_once_groups_routes_and_fuses():
    document = make_kb("doc-kb", image=True)
    faq = make_kb(
        "faq-kb",
        tenant=8,
        kind=FAQ_KNOWLEDGE_TYPE,
        store="store-b",
        model="shared-model-alias",
    )
    doc_retriever = RetrieverStub("postgres")
    faq_retriever = RetrieverStub("qdrant")
    resolver = EngineResolverStub(
        {
            (7, "store-a"): ResolvedKnowledgeSearchEngine(
                RetrieverCapabilities(vector=True, keyword=True), doc_retriever
            ),
            (8, "store-b"): ResolvedKnowledgeSearchEngine(
                RetrieverCapabilities(vector=True, keyword=True), faq_retriever
            ),
        }
    )
    embedding = EmbeddingStub(accepts_images=True)
    coordinator, embedding = make_coordinator([document, faq], resolver, embedding)
    authorization = KnowledgeSearchAuthorizationContext(
        SearchCaller(7, "caller", "viewer"),
        grants=(
            SearchReadGrant(
                SearchCaller(7, "caller", "viewer"), "faq-kb", 8, "viewer"
            ),
        ),
    )
    cancellation_event = Event()

    results = coordinator.hybrid_search_candidates(
        7,
        "doc-kb",
        SearchParams(
            query_text="question",
            match_count=2,
                vector_threshold=0.4,
            knowledge_base_ids=("doc-kb", "faq-kb"),
        ),
        authorization_context=authorization,
        cancellation_event=cancellation_event,
    )

    assert [hit.chunk_id for hit in results] == [
        "doc-vector",
        "faq-vector",
        "doc-keywords",
    ]
    assert results[0].score == pytest.approx(0.7)
    assert results[1].score == pytest.approx(0.7)
    assert results[2].score == pytest.approx(0.3)
    assert embedding.embed_calls == [(7, "doc-kb", "question", cancellation_event)]
    assert resolver.calls == [(7, "store-a"), (8, "store-b")]
    assert resolver.timeouts[0] <= 12.0
    assert resolver.cancellation_events == [cancellation_event, cancellation_event]
    assert embedding.image_calls == ["doc-kb"]
    assert doc_retriever.calls[0][0][0].top_k == 150
    assert doc_retriever.calls[0][0][0].threshold == 0.2
    assert doc_retriever.calls[0][0][1].top_k == 100
    assert doc_retriever.calls[0][2] is not cancellation_event
    assert faq_retriever.calls[0][2] is not cancellation_event
    assert not doc_retriever.calls[0][2].is_set()
    assert not faq_retriever.calls[0][2].is_set()
    assert [request.retriever_type for request in doc_retriever.calls[0][0]] == [
        "vector",
        "keywords",
    ]
    assert [request.knowledge_base_ids for request in faq_retriever.calls[0][0]] == [
        ("faq-kb",)
    ]


def test_missing_authorization_fails_closed_without_loading_catalog_or_store():
    kb = make_kb("shared", tenant=8)
    catalog = CatalogStub([kb])
    embedding = EmbeddingStub()
    resolver = EngineResolverStub({})
    coordinator = KnowledgeSearchCandidateCoordinator(catalog, embedding, resolver)

    results = coordinator.hybrid_search_candidates(
        7, "shared", SearchParams(query_text="question")
    )

    assert results == ()
    assert catalog.calls == []
    assert resolver.calls == []
    assert embedding.embed_calls == []


def test_cancelled_request_stops_before_catalog_access():
    kb = make_kb("kb")
    catalog = CatalogStub([kb])
    embedding = EmbeddingStub()
    resolver = EngineResolverStub({})
    coordinator = KnowledgeSearchCandidateCoordinator(catalog, embedding, resolver)
    cancellation_event = Event()
    cancellation_event.set()

    with pytest.raises(RetrievalCancelledError):
        coordinator.hybrid_search_candidates(
            7,
            "kb",
            SearchParams(query_text="question"),
            authorization_context=KnowledgeSearchAuthorizationContext(
                SearchCaller(7, "caller", "viewer")
            ),
            cancellation_event=cancellation_event,
        )

    assert catalog.calls == []


def test_denied_knowledge_base_is_rejected_before_embedding_or_store_resolution():
    kb = make_kb("shared", tenant=8)
    resolver = EngineResolverStub({})
    coordinator, embedding = make_coordinator([kb], resolver)

    with pytest.raises(KnowledgeSearchAccessDeniedError):
        coordinator.hybrid_search_candidates(
            7,
            "shared",
            SearchParams(query_text="question"),
            authorization_context=KnowledgeSearchAuthorizationContext(
                SearchCaller(7, "caller", "viewer")
            ),
        )

    assert resolver.calls == []
    assert embedding.embed_calls == []


def test_incompatible_embedding_identity_is_rejected_before_external_calls():
    document = make_kb("doc", identity="model-a|url|2")
    faq = make_kb("faq", identity="model-b|url|2", kind=FAQ_KNOWLEDGE_TYPE)
    resolver = EngineResolverStub({})
    coordinator, embedding = make_coordinator([document, faq], resolver)

    with pytest.raises(IncompatibleEmbeddingModelsError):
        coordinator.hybrid_search_candidates(
            7,
            "doc",
            SearchParams(query_text="question", knowledge_base_ids=("doc", "faq")),
            authorization_context=KnowledgeSearchAuthorizationContext(
                SearchCaller(7, "caller", "viewer")
            ),
        )

    assert resolver.calls == []
    assert embedding.embed_calls == []


def test_identity_validation_includes_configured_models_when_vector_is_disabled():
    document = make_kb("doc", identity="model-a|url|2", vector=False)
    faq = make_kb("faq", identity="model-b|url|2", kind=FAQ_KNOWLEDGE_TYPE)
    resolver = EngineResolverStub({})
    coordinator, embedding = make_coordinator([document, faq], resolver)

    with pytest.raises(IncompatibleEmbeddingModelsError):
        coordinator.hybrid_search_candidates(
            7,
            "doc",
            SearchParams(query_text="question", knowledge_base_ids=("doc", "faq")),
            authorization_context=KnowledgeSearchAuthorizationContext(
                SearchCaller(7, "caller", "viewer")
            ),
        )

    assert resolver.calls == []
    assert embedding.embed_calls == []


def test_primary_must_be_present_and_vector_dimension_must_match():
    kb = make_kb("kb")
    retriever = RetrieverStub("postgres")
    resolver = EngineResolverStub(
        {
            (7, "store-a"): ResolvedKnowledgeSearchEngine(
                RetrieverCapabilities(vector=True), retriever
            )
        }
    )
    coordinator, embedding = make_coordinator([kb], resolver, EmbeddingStub((1.0,)))
    authorization = KnowledgeSearchAuthorizationContext(SearchCaller(7, "caller"))

    with pytest.raises(LookupError, match="not found"):
        coordinator.hybrid_search_candidates(
            7,
            "not-in-scope",
            SearchParams(knowledge_base_ids=("kb",)),
            authorization_context=authorization,
        )
    with pytest.raises(QueryEmbeddingDimensionError):
        coordinator.hybrid_search_candidates(
            7,
            "kb",
            SearchParams(query_text="question"),
            authorization_context=authorization,
        )

    assert resolver.calls == []
    assert embedding.embed_calls == [(7, "kb", "question", None)]


@pytest.mark.parametrize(
    "source_error, expected_error, expected_message",
    [
        (
            StoreBindingForbiddenError("private-store-id"),
            KnowledgeSearchStoreBindingInvalidError,
            "vector store bound to the knowledge base is not available",
        ),
        (
            StoreOwnerTenantMissingError("private-store-id"),
            KnowledgeSearchStoreBindingInvalidError,
            "tenant information missing in context",
        ),
        (
            StoreBindingNotFoundError("private-store-id"),
            KnowledgeSearchStoreUnavailableError,
            "vector store is currently unavailable",
        ),
        (
            StoreBindingUnavailableError("private-store-id"),
            KnowledgeSearchStoreUnavailableError,
            "vector store is currently unavailable",
        ),
        (
            TimeoutError("private-store-id"),
            KnowledgeSearchStoreUnavailableError,
            "vector store is currently unavailable",
        ),
    ],
)
def test_store_resolution_errors_are_mapped_without_store_details(
    source_error, expected_error, expected_message
):
    coordinator, _ = make_coordinator(
        [make_kb("kb")], EngineResolverStub({}, error=source_error)
    )

    with pytest.raises(expected_error) as raised:
        coordinator.hybrid_search_candidates(
            7,
            "kb",
            SearchParams(query_text="question"),
            authorization_context=KnowledgeSearchAuthorizationContext(
                SearchCaller(7, "caller", "viewer")
            ),
        )

    assert str(raised.value) == expected_message
    assert raised.value.__cause__ is source_error


def test_precomputed_embedding_is_reused_and_unretrievable_scope_returns_empty():
    kb = make_kb("wiki", model="", identity="", vector=False, keyword=False)
    resolver = EngineResolverStub(
        {
            (7, "store-a"): ResolvedKnowledgeSearchEngine(
                RetrieverCapabilities(vector=True, keyword=True),
                RetrieverStub("postgres"),
            )
        }
    )
    coordinator, embedding = make_coordinator([kb], resolver)

    results = coordinator.hybrid_search_candidates(
        7,
        "wiki",
        SearchParams(query_embedding=(0.2, 0.8)),
        authorization_context=KnowledgeSearchAuthorizationContext(SearchCaller(7)),
    )

    assert results == ()
    assert embedding.embed_calls == []
    assert resolver.calls == [(7, "store-a")]
