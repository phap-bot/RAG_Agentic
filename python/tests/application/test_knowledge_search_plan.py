import pytest

from rag_agentic.application.knowledge_search import SearchParams
from rag_agentic.application.knowledge_search_plan import (
    FAQ_KNOWLEDGE_TYPE,
    KEYWORD_RETRIEVER,
    VECTOR_RETRIEVER,
    KnowledgeBaseSearchInfo,
    RetrieverCapabilities,
    build_retrieval_requests,
)


def kb(
    identifier,
    *,
    kind="document",
    embedding="embed-v1",
    vector=True,
    keyword=True,
    questions=False,
    tenant=1,
):
    return KnowledgeBaseSearchInfo(
        id=identifier,
        tenant_id=tenant,
        knowledge_type=kind,
        embedding_model_id=embedding,
        vector_enabled=vector,
        keyword_enabled=keyword,
        question_generation_enabled=questions,
    )


def test_planner_splits_document_and_faq_indices_and_applies_per_kb_rules():
    document_off = kb("doc-off")
    document_on = kb("doc-on", questions=True)
    faq = kb("faq", kind=FAQ_KNOWLEDGE_TYPE)
    wiki = kb("wiki", kind="wiki", vector=False, keyword=False, embedding="")
    params = SearchParams(
        query_text="query",
        query_embedding=(0.1, 0.2),
        vector_threshold=0.24,
        keyword_threshold=0.43,
        knowledge_ids=("knowledge-1",),
        tag_ids=("tag-1",),
    )

    requests = build_retrieval_requests(
        document_off,
        [document_off, document_on, faq, wiki],
        params,
        80,
        RetrieverCapabilities(vector=True, keyword=True),
    )

    assert [request.retriever_type for request in requests] == [
        VECTOR_RETRIEVER,
        VECTOR_RETRIEVER,
        KEYWORD_RETRIEVER,
    ]
    document_vector, faq_vector, keyword = requests
    assert document_vector.knowledge_base_ids == ("doc-off", "doc-on")
    assert document_vector.knowledge_type == ""
    assert document_vector.exclude_generated_question_kb_ids == ("doc-off",)
    assert faq_vector.knowledge_base_ids == ("faq",)
    assert faq_vector.knowledge_type == FAQ_KNOWLEDGE_TYPE
    assert faq_vector.exclude_generated_question_kb_ids == ()
    assert keyword.knowledge_base_ids == ("doc-off", "doc-on")
    assert keyword.exclude_generated_question_kb_ids == ("doc-off",)
    assert all(request.top_k == 80 for request in requests)
    assert all(request.embedding == (0.1, 0.2) for request in requests[:2])
    assert requests[0].threshold == 0.24
    assert requests[2].threshold == 0.43
    assert requests[0].knowledge_ids == ("knowledge-1",)
    assert requests[0].tag_ids == ("tag-1",)


def test_planner_resolves_query_embedding_once_from_first_vector_kb_when_primary_is_wiki():
    primary = kb("wiki", kind="wiki", vector=False, keyword=False, embedding="")
    document = kb("docs", tenant=88)
    calls = []

    requests = build_retrieval_requests(
        primary,
        [primary, document],
        SearchParams(query_text="question"),
        25,
        RetrieverCapabilities(vector=True),
        resolve_embedding=lambda embedding_kb: calls.append(embedding_kb.id) or [0.4, 0.6],
    )

    assert calls == ["docs"]
    assert len(requests) == 1
    assert requests[0].embedding == (0.4, 0.6)
    assert requests[0].knowledge_base_ids == ("docs",)


@pytest.mark.parametrize(
    "params, capabilities, expected_types",
    [
        (SearchParams(disable_vector_match=True), RetrieverCapabilities(True, True), [KEYWORD_RETRIEVER]),
        (SearchParams(disable_keywords_match=True), RetrieverCapabilities(True, True), [VECTOR_RETRIEVER]),
        (SearchParams(), RetrieverCapabilities(vector=False, keyword=True), [KEYWORD_RETRIEVER]),
        (SearchParams(), RetrieverCapabilities(vector=True, keyword=False), [VECTOR_RETRIEVER]),
    ],
)
def test_planner_respects_request_flags_and_engine_capabilities(params, capabilities, expected_types):
    requests = build_retrieval_requests(
        kb("docs"),
        [kb("docs")],
        params,
        10,
        capabilities,
        resolve_embedding=lambda _: [1.0],
    )

    assert [request.retriever_type for request in requests] == expected_types


def test_planner_requires_embedding_resolver_only_when_vector_recall_is_used():
    with pytest.raises(ValueError, match="query embedding or resolver"):
        build_retrieval_requests(
            kb("docs"), [kb("docs")], SearchParams(), 5,
            RetrieverCapabilities(vector=True),
        )

    assert build_retrieval_requests(
        kb("docs"),
        [kb("docs")],
        SearchParams(disable_vector_match=True),
        5,
        RetrieverCapabilities(vector=True),
    ) == ()


def test_faq_never_uses_keyword_index_even_when_flag_is_set():
    faq = kb("faq", kind=FAQ_KNOWLEDGE_TYPE, keyword=True)

    requests = build_retrieval_requests(
        faq,
        [faq],
        SearchParams(query_embedding=(0.3,)),
        5,
        RetrieverCapabilities(vector=True, keyword=True),
    )

    assert len(requests) == 1
    assert requests[0].knowledge_type == FAQ_KNOWLEDGE_TYPE
    assert requests[0].retriever_type == VECTOR_RETRIEVER
