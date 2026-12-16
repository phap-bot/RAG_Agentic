import math

import pytest

from rag_agentic.application.reranking import (
    DEFAULT_FALLBACK_MIN_SCORE,
    DEFAULT_MMR_LAMBDA,
    RerankDocument,
    RerankOptions,
    composite_score,
    fallback_min_score,
    pre_boost_score,
    rerank,
    select_mmr,
)
from rag_agentic.models.rerank_contracts import DocumentInfo, RankResult
from rag_agentic.models.rerank_passage import PassageSource


class StubReranker:
    def __init__(self, scores=None, error=None, passage_limit=0):
        self.scores = scores or []
        self.error = error
        self.passage_limit = passage_limit
        self.documents = []
        self.calls = 0

    def rerank(self, query, documents):
        self.calls += 1
        self.documents = list(documents)
        if self.error:
            raise self.error
        return [
            RankResult(i, DocumentInfo(text), score)
            for i, (text, score) in enumerate(zip(documents, self.scores))
        ]

    def max_passage_runes(self, _query):
        return self.passage_limit


def rows(*contents):
    return [
        RerankDocument(
            id=f"c{index + 1}",
            passage=PassageSource(content=content),
            score=0.5,
        )
        for index, content in enumerate(contents)
    ]


def ids(results):
    return [result.id for result in results]


def test_rerank_threshold_orders_results_and_keeps_input_immutable():
    source = rows("alpha", "beta", "gamma")
    output = rerank(
        StubReranker([0.4, 0.9, 0.1]),
        "q",
        source,
        RerankOptions(threshold=0.3, fallback_min_score=DEFAULT_FALLBACK_MIN_SCORE),
    )

    assert ids(output.results) == ["c2", "c1"]
    assert output.indices == [1, 0]
    assert output.diagnostics.outcome == "ok"
    assert output.diagnostics.applied
    assert output.diagnostics.top_score == 0.9
    assert output.diagnostics.candidate_count == 3
    assert output.diagnostics.result_count == 2
    assert output.results[0].metadata["model_score"] == "0.9000"
    assert output.results[0].metadata["base_score"] == "0.5000"
    assert output.results[0].score == pytest.approx(0.6 * 0.9 + 0.3 * 0.5 + 0.1)
    assert source[1].score == 0.5
    assert source[1].metadata is None


def test_rerank_degrades_high_threshold_before_top_one_fallback():
    output = rerank(
        StubReranker([0.36, 0.2]),
        "q",
        rows("a", "b"),
        RerankOptions(threshold=0.5, fallback_min_score=0.15),
    )

    assert ids(output.results) == ["c1"]
    assert output.diagnostics.outcome == "threshold_degraded"
    assert output.diagnostics.effective_threshold == pytest.approx(0.35)


def test_rerank_fallback_keeps_best_only_and_respects_explicit_scope():
    output = rerank(
        StubReranker([0.05, 0.2]),
        "q",
        rows("a", "b"),
        RerankOptions(threshold=0.3, fallback_min_score=0.15),
    )
    assert ids(output.results) == ["c2"]
    assert output.diagnostics.outcome == "fallback_top1"

    negative = rerank(
        StubReranker([-2.0, -1.0]),
        "q",
        rows("a", "b"),
        RerankOptions(threshold=0.3, fallback_min_score=fallback_min_score(True)),
    )
    assert ids(negative.results) == ["c2"]
    assert fallback_min_score(False) == DEFAULT_FALLBACK_MIN_SCORE
    assert math.isinf(fallback_min_score(True))

    rejected = rerank(
        StubReranker([0.1, 0.04]),
        "q",
        rows("a", "b"),
        RerankOptions(threshold=0.3, fallback_min_score=0.15),
    )
    assert rejected.results == []
    assert rejected.diagnostics.outcome == "all_below_threshold"
    assert rejected.diagnostics.top_score == 0.1


def test_rerank_model_error_returns_original_rows_in_retrieval_order():
    source = rows("a", "b")
    output = rerank(
        StubReranker(error=RuntimeError("upstream 500")),
        "q",
        source,
        RerankOptions(threshold=0.3),
    )

    assert output.diagnostics.outcome == "model_error"
    assert not output.diagnostics.applied
    assert output.diagnostics.error == "upstream 500"
    assert output.results[0] is source[0]
    assert output.results[1] is source[1]
    assert output.indices == [0, 1]


def test_rerank_skips_empty_and_null_rows_and_reports_no_candidates():
    model = StubReranker([0.9])
    source = [None, *rows("  \n", "body")]
    output = rerank(model, "q", source, RerankOptions(threshold=0.3))
    assert model.documents == ["body"]
    assert ids(output.results) == ["c2"]
    assert output.indices == [2]

    empty_model = StubReranker()
    empty = rerank(empty_model, "q", rows(""), RerankOptions(threshold=0.3))
    assert empty_model.calls == 0
    assert empty.diagnostics.outcome == "no_candidates"


def test_candidate_budget_keeps_highest_retrieval_scores_but_not_graph_hits():
    source = rows("low", "high", "graph", "mid")
    source[0].score = 0.2
    source[1].score = 0.9
    source[2].score = 0.01
    source[2].match_type = 6
    source[3].score = 0.8
    model = StubReranker([0.7, 0.6, 0.5])

    output = rerank(
        model,
        "q",
        source,
        RerankOptions(max_candidates=2, threshold=0.3),
    )

    assert model.documents == ["high", "graph", "mid"]
    assert ids(output.candidates) == ["c2", "c3", "c4"]
    assert output.indices == [1, 2, 3]


def test_rerank_fits_passages_to_unicode_character_limit():
    model = StubReranker([0.9, 0.8], passage_limit=20)
    output = rerank(model, "q", rows("长" * 50, "short"), RerankOptions(threshold=0.3))

    assert len(model.documents[0]) == 20
    assert model.documents[1] == "short"
    assert len(output.results) == 2


def test_faq_boost_precedes_top_k_and_preserves_unboosted_score():
    source = rows("alpha beta", "gamma delta", "epsilon zeta")
    source[2].passage = PassageSource(content="epsilon zeta", chunk_type="faq")
    output = rerank(
        StubReranker([0.9, 0.8, 0.7]),
        "q",
        source,
        RerankOptions(threshold=0.3, top_k=2, faq_score_boost=1.5),
    )

    assert len(output.results) == 2
    assert len(output.scored) == 3
    assert output.results[0].id == "c3"
    assert output.results[0].metadata["faq_boosted"] == "true"
    assert output.results[0].score == 1.0
    assert pre_boost_score(output.results[0]) == pytest.approx(0.67)


def test_boosted_faq_ties_keep_relevance_order_and_scores_capped():
    source = rows("faq weaker", "faq stronger")
    for result in source:
        result.passage = PassageSource(content=result.passage.content, chunk_type="faq")
    output = rerank(
        StubReranker([0.9, 0.95]),
        "q",
        source,
        RerankOptions(threshold=0.3, faq_score_boost=1.5),
    )

    assert ids(output.results) == ["c2", "c1"]
    assert all(result.score <= 1.0 for result in output.results)


def test_composite_score_graph_and_web_search_match_go_rules():
    graph = rows("graph")[0]
    graph.match_type = 6
    assert composite_score(graph, 0.8, 0.0) == pytest.approx(0.9 * 0.8 + 0.1)

    web = rows("web")[0]
    web.knowledge_source = "WEB_SEARCH"
    assert composite_score(web, 0.8, 0.0) == pytest.approx(0.6 * 0.8 + 0.095)
    assert pre_boost_score(web) == web.score
    assert pre_boost_score(None) == 0


def test_select_mmr_preserves_diversity_and_stable_ties():
    source = rows(
        "hybrid retrieval combines semantic vectors and keyword search",
        "**hybrid retrieval** combines semantic vectors and keyword search",
        "wiki construction extracts entities concepts and source citations",
    )
    for result, score in zip(source, [0.9, 0.88, 0.83]):
        result.score = score
    assert select_mmr(source, 3, DEFAULT_MMR_LAMBDA) == [0, 2, 1]
    assert select_mmr(source, 0, DEFAULT_MMR_LAMBDA) == []
    assert select_mmr([], 2, DEFAULT_MMR_LAMBDA) == []

    for result in source:
        result.passage = PassageSource(content="")
        result.score = 0.5
    assert select_mmr(source, 10, DEFAULT_MMR_LAMBDA) == [0, 1, 2]


def test_select_mmr_does_not_make_chunks_redundant_by_shared_document_title():
    source = [
        RerankDocument(
            id="a",
            passage=PassageSource(content="shared topic first", knowledge_title="same document"),
            score=0.9,
        ),
        RerankDocument(
            id="b",
            passage=PassageSource(content="shared topic second", knowledge_title="same document"),
            score=0.88,
        ),
        RerankDocument(
            id="c",
            passage=PassageSource(content="different subject", knowledge_title="same document"),
            score=0.75,
        ),
    ]

    assert select_mmr(source, 3, DEFAULT_MMR_LAMBDA) == [0, 2, 1]


def test_select_mmr_uses_enriched_chinese_passages():
    source = rows(
        "混合检索结合语义向量和关键词索引，提高知识库检索覆盖率。",
        "混合检索结合语义向量和关键词索引，提高知识库检索覆盖率。",
        "Wiki 构建从文档抽取实体和概念，保留事实引用与来源分块。",
    )
    source[0].score, source[1].score, source[2].score = 0.9, 0.85, 0.8
    assert select_mmr(source, 3, DEFAULT_MMR_LAMBDA) == [0, 2, 1]


@pytest.mark.parametrize(
    "raw,expected",
    [("0.42", 0.42), ("not-a-number", 0.7)],
)
def test_pre_boost_score_reads_metadata_and_falls_back(raw, expected):
    result = rows("body")[0]
    result.score = 0.7
    result.metadata = {"composite_score": raw}
    assert pre_boost_score(result) == expected
