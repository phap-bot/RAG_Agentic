from rag_agentic.application.chat_filter_top_k import (
    MATCH_TYPE_PARENT_CHUNK,
    RETRIEVAL_STAGE_FILTER_TOP_K,
    FilterTopKPlugin,
    collapse_parent_slots,
    sort_search_results_deterministically,
)
from rag_agentic.application.chat_manage import ChatManage, RetrievalTruncation
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(
    identifier: str,
    score: float,
    *,
    knowledge_id: str = "kb",
    chunk_type: str = "text",
    chunk_index: int = 0,
    match_type: int = 0,
    parent_chunk_id: str = "",
    sub_chunk_ids: tuple[str, ...] = (),
    metadata=None,
    matched_images=(),
) -> SearchHit:
    return SearchHit(
        id=identifier,
        passage=PassageSource(identifier),
        score=score,
        knowledge_id=knowledge_id,
        chunk_type=chunk_type,
        chunk_index=chunk_index,
        match_type=match_type,
        parent_chunk_id=parent_chunk_id,
        sub_chunk_ids=sub_chunk_ids,
        metadata=metadata,
        matched_images=matched_images,
    )


def test_top_k_prefers_merge_then_rerank_then_search_and_records_real_cut():
    chat = ChatManage(rerank_top_k=1)
    chat.search_result = [hit("search", 1)]
    chat.rerank_result = [hit("rerank", 1)]
    chat.merge_result = [hit("low", 1), hit("high", 2)]

    called = []
    assert FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: called.append(True)) is None
    assert [row.id for row in chat.merge_result] == ["high"]
    assert [row.id for row in chat.rerank_result] == ["rerank"]
    assert [row.id for row in chat.search_result] == ["search"]
    assert chat.truncation == RetrievalTruncation(RETRIEVAL_STAGE_FILTER_TOP_K, 2)
    assert called == [True]


def test_falls_back_to_rerank_then_search_and_skips_non_retrieval_intents():
    chat = ChatManage(rerank_top_k=1)
    chat.rerank_result = [hit("b", 1), hit("a", 2)]
    FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: None)
    assert [row.id for row in chat.rerank_result] == ["a"]

    chat = ChatManage(intent="direct_answer", rerank_top_k=1)
    chat.search_result = [hit("b", 1), hit("a", 2)]
    FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: None)
    assert [row.id for row in chat.search_result] == ["b", "a"]

    chat.intent = ""
    FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: None)
    assert [row.id for row in chat.search_result] == ["a"]


def test_stable_tie_breakers_sort_null_hits_last():
    rows = [
        hit("z", 1, knowledge_id="b"),
        hit("b", 1, knowledge_id="a", chunk_type="z"),
        hit("a", 1, knowledge_id="a", chunk_type="a", chunk_index=2),
        hit("c", 1, knowledge_id="a", chunk_type="a", chunk_index=1),
        None,
    ]
    assert [row.id if row else None for row in sort_search_results_deterministically(rows)] == [
        "c", "a", "b", "z", None
    ]


def test_kept_image_evidence_rides_alongside_ordinary_top_k():
    chat = ChatManage(rerank_top_k=1)
    chat.search_result = [
        hit("ordinary-low", 1),
        hit("image", 0.1, metadata={"kept_by": "image_vector"}),
        hit("ordinary-high", 2),
    ]
    FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: None)
    assert [row.id for row in chat.search_result] == ["ordinary-high", "image"]
    assert chat.truncation == RetrievalTruncation(RETRIEVAL_STAGE_FILTER_TOP_K, 3)


def test_parent_slot_uses_parent_and_child_ids_and_inherits_image_evidence():
    parent = hit("parent", 0.1, match_type=MATCH_TYPE_PARENT_CHUNK)
    child = hit(
        "child", 0.8, parent_chunk_id="parent", chunk_type="image_vector",
        matched_images=({"chunk_id": "child", "url": "https://img.test/a"},),
    )
    other = hit("other", 0.7)

    collapsed = collapse_parent_slots([parent, child, other])
    assert [row.id for row in collapsed] == ["parent", "other"]
    assert collapsed[0].score == 0.8
    assert collapsed[0].sub_chunk_ids == ("child",)
    assert collapsed[0].matched_images == child.matched_images
    assert collapsed[0].metadata["image_vector_match"] == "true"


def test_parent_slot_without_parent_uses_best_child_and_deduplicates_ids():
    first = hit("first", 0.4, parent_chunk_id="p")
    best = hit("best", 0.9, parent_chunk_id="p")
    same_id = hit("first", 0.3, parent_chunk_id="p")
    collapsed = collapse_parent_slots([first, best, same_id])
    assert len(collapsed) == 1
    assert collapsed[0].id == "best"
    assert collapsed[0].score == 0.9
    assert collapsed[0].sub_chunk_ids == ("first",)


def test_parent_slot_score_uses_go_zero_floor_for_negative_children():
    collapsed = collapse_parent_slots(
        [
            hit("first", -0.4, parent_chunk_id="p"),
            hit("second", -0.2, parent_chunk_id="p"),
        ]
    )

    assert collapsed[0].score == 0.0


def test_parent_aggregation_is_optional_and_first_cut_wins():
    chat = ChatManage(rerank_top_k=1, parent_slot_aggregation=False)
    chat.search_result = [hit("a", 2, parent_chunk_id="p"), hit("b", 1, parent_chunk_id="p")]
    chat.record_retrieval_cut("earlier", 12)
    FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: None)
    assert chat.truncation == RetrievalTruncation("earlier", 12)
    assert [row.id for row in chat.search_result] == ["a"]


def test_parent_slot_aggregation_runs_before_top_k():
    chat = ChatManage(rerank_top_k=2, parent_slot_aggregation=True)
    chat.search_result = [
        hit("p-child-a", 0.9, parent_chunk_id="p"),
        hit("p-child-b", 0.8, parent_chunk_id="p"),
        hit("other", 0.7),
    ]
    FilterTopKPlugin().on_event(None, "filter_top_k", chat, lambda: None)
    assert [row.id for row in chat.search_result] == ["p-child-a", "other"]
    assert chat.truncation is None
