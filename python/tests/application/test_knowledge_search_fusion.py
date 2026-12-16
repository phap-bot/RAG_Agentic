import math

import pytest

from rag_agentic.application.knowledge_search import RetrievalConfig
from rag_agentic.application.knowledge_search_fusion import (
    RetrievalBatch,
    SearchIndexHit,
    best_ranks,
    classify_retrieval_results,
    fuse_or_deduplicate,
    fuse_retrieval_results,
    rescale_unbounded_scores,
)


def hit(identifier, score, *, source="vector"):
    return SearchIndexHit(
        chunk_id=identifier,
        knowledge_id=f"knowledge-{identifier}",
        knowledge_base_id=f"kb-{source}",
        score=score,
    )


def test_vector_only_preserves_scores_and_deduplicates_by_best_score():
    rows = [hit("same", 0.8), hit("same", 0.9), hit("other", 0.9)]

    fused = fuse_or_deduplicate([rows], [])

    assert [(row.chunk_id, row.score) for row in fused] == [
        ("other", 0.9),
        ("same", 0.9),
    ]
    assert rows[0].score == 0.8  # Fusion never mutates engine-owned results.


def test_keyword_only_rescales_each_raw_score_list_independently():
    first = [hit("high", 20, source="keyword"), hit("low", 10, source="keyword")]
    second = [hit("other", 4, source="keyword")]

    fused = fuse_or_deduplicate([], [first, second])
    scores = {row.chunk_id: row.score for row in fused}

    assert scores == {"high": 1.0, "other": 1.0, "low": 0.5}
    assert first[0].score == 20


def test_keyword_scores_already_in_unit_range_are_preserved():
    rows = [hit("top", 0.8, source="keyword"), hit("low", 0.4, source="keyword")]

    fused = fuse_or_deduplicate([], [rows])

    assert [row.score for row in fused] == [0.8, 0.4]


def test_rescale_handles_non_finite_and_non_positive_scores():
    rows = [
        hit("nan", math.nan, source="keyword"),
        hit("positive-infinity", math.inf, source="keyword"),
        hit("negative-infinity", -math.inf, source="keyword"),
        hit("negative", -2, source="keyword"),
        hit("top", 10, source="keyword"),
    ]
    scaled = rescale_unbounded_scores(rows)
    scores = {row.chunk_id: row.score for row in scaled}

    assert math.isnan(scores["nan"]) is False
    assert scores == {
        "nan": 0.0,
        "positive-infinity": 1.0,
        "negative-infinity": 0.0,
        "negative": 0.0,
        "top": 1.0,
    }


def test_hybrid_uses_normalized_weighted_rrf_and_prefers_vector_metadata():
    vector = [hit("both", 0.9), hit("vector-only", 0.8)]
    keyword = [hit("both", 12, source="keyword"), hit("keyword-only", 6, source="keyword")]

    fused = fuse_or_deduplicate([vector], [keyword])
    scores = {row.chunk_id: row.score for row in fused}

    assert fused[0].chunk_id == "both"
    assert scores == pytest.approx(
        {
            "both": 1.0,
            "vector-only": 0.7 * 61 / 62,
            "keyword-only": 0.3 * 61 / 62,
        }
    )
    assert next(row for row in fused if row.chunk_id == "both").knowledge_base_id == "kb-vector"


def test_hybrid_ranks_each_list_independently_of_arrival_order():
    documents = [hit("doc-1", 0.81), hit("doc-2", 0.80), hit("doc-3", 0.79)]
    faq = [hit("faq-2", 0.7), hit("faq-1", 0.93)]
    keywords = [hit("faq-1", 7, source="keyword"), hit("doc-3", 3, source="keyword")]

    ranks = best_ranks([documents, faq])
    fused = fuse_or_deduplicate([faq, documents], [keywords])
    scores = {row.chunk_id: row.score for row in fused}

    assert ranks == {"doc-1": 1, "doc-2": 2, "doc-3": 3, "faq-1": 1, "faq-2": 2}
    assert fused[0].chunk_id == "faq-1"
    assert scores["faq-1"] == pytest.approx(1.0)
    assert scores["doc-1"] == pytest.approx(0.7)


def test_fusion_uses_configured_rrf_smoothing_and_weights():
    config = RetrievalConfig(rrf_k=10, rrf_vector_weight=0.2, rrf_keyword_weight=0.8)

    fused = fuse_or_deduplicate(
        [[hit("vector", 0.8)]], [[hit("keyword", 9, source="keyword")]], config
    )

    assert [(row.chunk_id, row.score) for row in fused] == [
        ("keyword", 0.8),
        ("vector", 0.2),
    ]


def test_classification_keeps_separate_lists_and_routes_non_vector_as_keyword():
    vectors, keywords = classify_retrieval_results(
        [
            RetrievalBatch("vector", (hit("v1", 1),)),
            RetrievalBatch("keywords", (hit("k1", 1, source="keyword"),)),
            RetrievalBatch("vector", ()),
        ]
    )

    assert len(vectors) == len(keywords) == 1
    assert fuse_retrieval_results(
        [
            RetrievalBatch("vector", (hit("both", 1),)),
            RetrievalBatch("keywords", (hit("both", 2, source="keyword"),)),
        ]
    )[0].score == pytest.approx(1.0)
