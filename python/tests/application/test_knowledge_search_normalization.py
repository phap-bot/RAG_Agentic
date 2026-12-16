import math

from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_normalization import (
    RetrieverResultBatch,
    clamp_similarity,
    normalize_multi_store_scores,
)


def hit(identifier, score):
    return SearchIndexHit(identifier, "knowledge", "kb", score)


def batch(engine, retriever, *hits):
    return RetrieverResultBatch(engine, retriever, tuple(hits))


def test_single_store_preserves_native_vector_scores():
    groups = [[batch("postgres", "vector", hit("negative", -0.5), hit("above-one", 1.4))]]

    normalized = normalize_multi_store_scores(groups)

    assert normalized[0][0].hits == groups[0][0].hits
    assert normalized[0][0].hits[0].score == -0.5
    assert normalized[0][0].hits[1].score == 1.4


def test_multi_store_with_same_engine_preserves_native_scores():
    groups = [
        [batch("postgres", "vector", hit("a", 1.2))],
        [batch("postgres", "vector", hit("b", -0.1))],
    ]

    normalized = normalize_multi_store_scores(groups)

    assert normalized[0][0].hits[0].score == 1.2
    assert normalized[1][0].hits[0].score == -0.1


def test_mixed_engines_clamp_only_vector_scores_and_do_not_mutate_inputs():
    postgres_vector = batch(
        "postgres",
        "vector",
        hit("negative", -0.1),
        hit("normal", 0.8),
        hit("high", 1.3),
        hit("nan", math.nan),
        hit("infinity", math.inf),
    )
    qdrant_keyword = batch("qdrant", "keywords", hit("bm25", 23.5))
    groups = [[postgres_vector], [qdrant_keyword]]

    normalized = normalize_multi_store_scores(groups)

    assert [row.score for row in normalized[0][0].hits] == [0.0, 0.8, 1.0, 0.0, 1.0]
    assert normalized[1][0].hits[0].score == 23.5
    assert math.isnan(postgres_vector.hits[3].score)
    assert postgres_vector.hits[0].score == -0.1


def test_mixed_engine_detection_spans_all_retriever_batches():
    groups = [
        [batch("postgres", "vector", hit("a", 1.2)), batch("postgres", "keywords", hit("k", 5))],
        [batch("qdrant", "keywords", hit("b", 11))],
    ]

    normalized = normalize_multi_store_scores(groups)

    assert normalized[0][0].hits[0].score == 1.0
    assert normalized[0][1].hits[0].score == 5
    assert normalized[1][0].hits[0].score == 11


def test_clamp_similarity_handles_edges_and_non_finite_values():
    assert [
        clamp_similarity(value)
        for value in [-math.inf, -1.0, 0.0, 0.5, 1.0, math.inf, math.nan]
    ] == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0]
