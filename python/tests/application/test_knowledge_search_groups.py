from dataclasses import FrozenInstanceError

import pytest

from rag_agentic.application.knowledge_search_groups import (
    ImageRecall,
    StoreGroup,
    all_base_params_empty,
    group_knowledge_bases,
    params_with_top_k,
)
from rag_agentic.application.knowledge_search_plan import (
    FAQ_KNOWLEDGE_TYPE,
    KEYWORD_RETRIEVER,
    VECTOR_RETRIEVER,
    KnowledgeBaseSearchInfo,
    RetrievalRequest,
)


def kb(identifier, tenant, kind="document"):
    return KnowledgeBaseSearchInfo(identifier, tenant, knowledge_type=kind)


def request(retriever, *, top_k=10, threshold=0.5, knowledge_type=""):
    return RetrievalRequest(
        query="q",
        knowledge_base_ids=("kb",),
        top_k=top_k,
        threshold=threshold,
        retriever_type=retriever,
        knowledge_type=knowledge_type,
        embedding=(0.1,),
    )


def test_groups_by_bound_store_and_owner_tenant_not_store_alone():
    knowledge_bases = [kb("a", 10), kb("b", 10), kb("shared", 20), kb("c", 10)]

    groups = group_knowledge_bases(
        knowledge_bases,
        {"a": "store-1", "b": "store-1", "shared": "store-1", "c": None},
    )

    assert groups == (
        StoreGroup("store-1", 10, (knowledge_bases[0], knowledge_bases[1])),
        StoreGroup("store-1", 20, (knowledge_bases[2],)),
        StoreGroup("", 10, (knowledge_bases[3],)),
    )
    assert groups[0].knowledge_base_ids == ("a", "b")


def test_all_base_params_empty_requires_every_group_to_have_no_requests():
    assert all_base_params_empty([(), ()])
    assert not all_base_params_empty([(), (request(VECTOR_RETRIEVER),)])
    assert all_base_params_empty([])


def test_params_with_top_k_copies_requests_without_mutating_shared_base():
    base = request(VECTOR_RETRIEVER)

    updated = params_with_top_k((base,), 42)

    assert updated[0].top_k == 42
    assert base.top_k == 10
    with pytest.raises(FrozenInstanceError):
        updated[0].top_k = 1


def test_image_recall_widens_only_document_vector_and_uses_image_threshold():
    base = (
        request(VECTOR_RETRIEVER, knowledge_type=""),
        request(VECTOR_RETRIEVER, knowledge_type=FAQ_KNOWLEDGE_TYPE),
        request(KEYWORD_RETRIEVER),
    )

    updated = params_with_top_k(base, 51, ImageRecall(frozenset({"kb"}), 0.1))

    assert [item.top_k for item in updated] == [76, 51, 51]
    assert [item.threshold for item in updated] == [0.2, 0.5, 0.5]
    assert [item.top_k for item in base] == [10, 10, 10]


def test_image_recall_threshold_uses_the_lower_of_text_and_image_threshold():
    base = request(VECTOR_RETRIEVER, top_k=500, threshold=0.3)

    updated = params_with_top_k((base,), 500, ImageRecall(frozenset({"kb"}), 0.3))[0]

    assert updated.top_k == 500
    assert updated.threshold == 0.2


def test_image_recall_without_opted_in_kbs_leaves_only_top_k_overridden():
    base = request(VECTOR_RETRIEVER, top_k=10, threshold=0.7)

    updated = params_with_top_k((base,), 30, ImageRecall())

    assert updated[0].top_k == 30
    assert updated[0].threshold == 0.7
