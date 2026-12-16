import pytest

from rag_agentic.application.knowledge_search_fusion import (
    IMAGE_SOURCE_TYPE,
    SearchIndexHit,
)
from rag_agentic.application.knowledge_search_groups import ImageRecall
from rag_agentic.application.knowledge_search_normalization import RetrieverResultBatch
from rag_agentic.application.knowledge_search_image_recall import (
    count_dropped_images,
    filter_image_hits,
    image_hit_drop_reason,
    image_threshold,
    keep_first_kept,
    refill_dropped_image_rows,
)
from rag_agentic.application.knowledge_search_plan import (
    FAQ_KNOWLEDGE_TYPE,
    KEYWORD_RETRIEVER,
    VECTOR_RETRIEVER,
    RetrievalRequest,
)


def hit(identifier, score, *, kb="kb-on", image=False):
    return SearchIndexHit(
        identifier,
        "knowledge",
        kb,
        score,
        source_type=IMAGE_SOURCE_TYPE if image else 0,
    )


def batch(retriever, *hits):
    return RetrieverResultBatch("postgres", retriever, tuple(hits))


def request(retriever, top_k, knowledge_type=""):
    return RetrievalRequest(
        query="q",
        knowledge_base_ids=("kb-on",),
        top_k=top_k,
        threshold=0.3,
        retriever_type=retriever,
        knowledge_type=knowledge_type,
    )


def test_threshold_uses_lower_of_text_threshold_and_image_cap():
    assert image_threshold(0.3) == 0.2
    assert image_threshold(0.05) == 0.05
    assert image_threshold(-0.1) == -0.1


def test_filter_applies_kind_thresholds_and_preserves_raw_vector_scores():
    recall = ImageRecall(frozenset({"kb-on"}), vector_threshold=0.3)
    vectors = batch(
        VECTOR_RETRIEVER,
        hit("text-strong", 0.6),
        hit("image-strong", 0.25, image=True),
        hit("image-boundary", 0.2, image=True),
        hit("image-too-low", 0.199, image=True),
        hit("text-below", 0.2),
    )
    keywords = batch(
        KEYWORD_RETRIEVER,
        hit("keyword-text", 0.9),
        hit("keyword-image", 0.9, image=True),
    )

    vector_result, keyword_result = filter_image_hits([vectors, keywords], recall)

    assert [row.chunk_id for row in vector_result.hits] == [
        "text-strong",
        "image-strong",
        "image-boundary",
    ]
    assert [row.vector_score for row in vector_result.hits] == [0.6, 0.25, 0.2]
    assert [row.chunk_id for row in keyword_result.hits] == ["keyword-text"]
    assert vectors.hits[0].vector_score == 0.0


def test_opted_out_kb_image_rows_are_stale_even_when_they_score_high():
    recall = ImageRecall(frozenset({"kb-on"}), vector_threshold=0.3)
    stale = hit("stale", 0.99, kb="kb-off", image=True)
    text = hit("text", 0.5, kb="kb-off")

    assert image_hit_drop_reason(stale, VECTOR_RETRIEVER, recall) == "image_recall_disabled"
    assert image_hit_drop_reason(text, VECTOR_RETRIEVER, recall) == ""
    assert count_dropped_images([stale, text], VECTOR_RETRIEVER, recall) == 1
    assert count_dropped_images([stale, text], KEYWORD_RETRIEVER, recall) == 1


def test_text_only_recall_drops_stale_images_without_reapplying_text_threshold():
    recall = ImageRecall(vector_threshold=0.3)
    rows = batch(
        VECTOR_RETRIEVER,
        hit("text-already-filtered", 0.31),
        hit("stale-image", 0.9, image=True),
    )

    filtered = filter_image_hits([rows], recall)[0]

    assert [row.chunk_id for row in filtered.hits] == ["text-already-filtered"]


def test_refill_doubles_top_k_until_target_kept_rows_are_available():
    recall = ImageRecall()
    initial = batch(VECTOR_RETRIEVER, hit("image-1", 0.9, image=True), hit("image-2", 0.8, image=True))
    expanded = batch(
        VECTOR_RETRIEVER,
        hit("image-1", 0.9, image=True),
        hit("image-2", 0.8, image=True),
        hit("text-1", 0.7),
        hit("text-2", 0.6),
    )
    calls = []

    output = refill_dropped_image_rows(
        [request(VECTOR_RETRIEVER, 2)],
        [initial],
        recall,
        lambda current: calls.append(current.top_k) or expanded,
    )

    assert calls == [4]
    assert [row.chunk_id for row in output[0].hits] == [
        "image-1",
        "image-2",
        "text-1",
        "text-2",
    ]


def test_failed_refill_keeps_the_complete_smaller_result_pool():
    recall = ImageRecall()
    initial = batch(VECTOR_RETRIEVER, hit("stale", 0.9, image=True), hit("text", 0.8))
    calls = []

    output = refill_dropped_image_rows(
        [request(VECTOR_RETRIEVER, 2)],
        [initial],
        recall,
        lambda current: calls.append(current.top_k) or None,
    )

    assert calls == [4]
    assert output[0] is initial


def test_refill_never_uses_faq_index_or_exceeds_global_pool_cap():
    recall = ImageRecall()
    faq = batch(VECTOR_RETRIEVER, hit("image", 0.9, image=True))
    assert refill_dropped_image_rows(
        [request(VECTOR_RETRIEVER, 1, FAQ_KNOWLEDGE_TYPE)],
        [faq],
        recall,
        lambda _: pytest.fail("FAQ index must not be refilled for image rows"),
    ) == (faq,)

    expanded_calls = []
    oversized = batch(
        VECTOR_RETRIEVER,
        *(hit(f"image-{index}", 1.0, image=True) for index in range(500)),
    )
    refill_dropped_image_rows(
        [request(VECTOR_RETRIEVER, 300)],
        [oversized],
        recall,
        lambda current: expanded_calls.append(current.top_k) or oversized,
    )
    assert expanded_calls == [500]


def test_keep_first_kept_cuts_after_n_admitted_rows():
    rows = [hit("stale", 0.9, kb="kb-off", image=True), hit("one", 0.8), hit("two", 0.7), hit("extra", 0.6)]

    kept = keep_first_kept(rows, 2, VECTOR_RETRIEVER, ImageRecall(frozenset({"kb-on"})))

    assert [row.chunk_id for row in kept] == ["stale", "one", "two"]
