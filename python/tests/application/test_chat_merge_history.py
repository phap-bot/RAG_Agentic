from rag_agentic.application.chat_merge_history import (
    MATCH_TYPE_HISTORY,
    ChatMergeHistoryTurn,
    filter_history_references,
    inject_history_references,
    latest_history_references,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(
    identifier,
    content,
    *,
    score=0.8,
    match_type=0,
    metadata=None,
    chunk_type="",
    matched_images=(),
):
    return SearchHit(
        identifier,
        PassageSource(content),
        score,
        match_type=match_type,
        metadata=metadata,
        chunk_type=chunk_type,
        matched_images=matched_images,
    )


def test_latest_turn_with_references_wins_and_is_marked_as_history():
    older = hit("older", "refund within seven days")
    latest = hit("latest", "refund within seven days", match_type=1)
    history = (
        ChatMergeHistoryTurn((older,)),
        ChatMergeHistoryTurn(()),
        ChatMergeHistoryTurn((latest,)),
    )

    selected = latest_history_references(history)

    assert [item.id for item in selected] == ["latest"]
    assert selected[0].match_type == MATCH_TYPE_HISTORY
    assert latest.match_type == 1


def test_history_filter_uses_rewrite_query_and_overlap_coefficient():
    reference = hit(
        "long-reference",
        "alpha bravo charlie delta epsilon foxtrot golf hotel india juliet "
        "plus extensive context about unrelated operational details and policies",
        score=0.5,
        metadata={"existing": "value"},
    )
    history = (ChatMergeHistoryTurn((reference,)),)

    kept = filter_history_references(
        history,
        (),
        rewrite_query="alpha bravo charlie",
        query="completely unrelated question",
    )

    assert len(kept) == 1
    assert kept[0].id == "long-reference"
    assert kept[0].match_type == MATCH_TYPE_HISTORY
    assert kept[0].score == 0.3
    assert kept[0].metadata == {"existing": "value", "history_similarity": "1"}
    assert reference.score == 0.5
    assert reference.metadata == {"existing": "value"}


def test_similarity_threshold_is_inclusive_and_metadata_is_rounded():
    reference = hit(
        "boundary",
        "alpha bravo charlie extra context words one two three four five six seven",
        score=1.0,
    )
    query = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"

    kept = filter_history_references((ChatMergeHistoryTurn((reference,)),), (), query=query)

    assert len(kept) == 1
    assert kept[0].metadata == {"history_similarity": "0.3"}
    assert kept[0].score == 0.6


def test_filter_excludes_current_ids_and_drops_below_threshold_results():
    current_duplicate = hit("current", "alpha beta gamma")
    low_overlap = hit("unrelated", "alpha unrelated material context")
    history = (ChatMergeHistoryTurn((current_duplicate, low_overlap)),)

    kept = filter_history_references(
        history,
        (hit("current", "current retrieval"),),
        query="alpha beta gamma delta epsilon",
    )

    assert kept == ()


def test_injectable_history_results_are_capped_at_three_in_original_order():
    references = tuple(
        hit(f"ref-{index}", "alpha bravo charlie", score=1.0 - index / 10)
        for index in range(5)
    )

    kept = filter_history_references(
        (ChatMergeHistoryTurn(references),), (), query="alpha bravo charlie delta"
    )

    assert [item.id for item in kept] == ["ref-0", "ref-1", "ref-2"]
    assert [item.score for item in kept] == [0.6, 0.54, 0.48]


def test_missing_history_references_returns_empty_tuple():
    assert latest_history_references(None) == ()
    assert filter_history_references((ChatMergeHistoryTurn(),), (), query="alpha beta") == ()


def test_injection_appends_history_and_dedup_preserves_its_image_evidence():
    current = hit("caption", "alpha bravo charlie")
    image_history = hit(
        "image-vector",
        "alpha bravo charlie",
        chunk_type="image_vector",
        matched_images=(
            {"chunk_id": "image-vector", "knowledge_base_id": "kb", "url": "resource://image"},
        ),
    )

    merged = inject_history_references(
        (ChatMergeHistoryTurn((image_history,)),),
        (current,),
        query="alpha bravo charlie",
    )

    assert [result.id for result in merged] == ["caption"]
    assert merged[0].metadata["image_vector_match"] == "true"
    assert merged[0].matched_images[0]["url"] == "resource://image"


def test_injection_without_eligible_history_returns_current_without_rededuping():
    first = hit("first", "same current passage")
    second = hit("second", " SAME   CURRENT\nPASSAGE ")

    merged = inject_history_references(
        (ChatMergeHistoryTurn((hit("stale", "unrelated history text"),)),),
        (first, second),
        query="new query terms",
    )

    assert merged == (first, second)

