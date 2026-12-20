from io import BytesIO
import json
import math
from threading import Event

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from PIL import Image

import pytest

import rag_agentic.application.reranking as reranking_module
from rag_agentic.application.reranking import (
    DEFAULT_FALLBACK_MIN_SCORE,
    DEFAULT_MMR_LAMBDA,
    RerankDocument,
    RerankOptions,
    composite_score,
    fallback_min_score,
    image_keep_score_for,
    pre_boost_score,
    rerank,
    select_mmr,
    summarize_selection,
)
from rag_agentic.application.search_text import tokenize_simple
from rag_agentic.models.embedding_contracts import ImageInputLimits
from rag_agentic.models.rerank_contracts import DocumentInfo, RankResult
from rag_agentic.models.rerank_passage import PassageSource
from rag_agentic.tracing.langfuse import LangfuseConfig, init


class StubReranker:
    def __init__(self, scores=None, error=None, passage_limit=0):
        self.scores = scores or []
        self.error = error
        self.passage_limit = passage_limit
        self.documents = []
        self.calls = 0
        self.cancellation_event = None

    def rerank(self, query, documents, *, cancellation_event=None):
        self.calls += 1
        self.documents = list(documents)
        self.cancellation_event = cancellation_event
        if self.error:
            raise self.error
        return [
            RankResult(i, DocumentInfo(text), score)
            for i, (text, score) in enumerate(zip(documents, self.scores))
        ]

    def max_passage_runes(self, _query):
        return self.passage_limit


class VisionReranker(StubReranker):
    def __init__(self, scores=None, image_score=0.9, image_error=None):
        super().__init__(scores)
        self.image_score = image_score
        self.image_error = image_error
        self.images = 0
        self.image_cancellation_event = None

    def accepts_images(self):
        return True

    def image_limits(self):
        return ImageInputLimits()

    def rerank_images(self, query, images, *, cancellation_event=None):
        self.image_cancellation_event = cancellation_event
        if self.image_error:
            raise self.image_error
        self.images += len(images)
        return [
            RankResult(i, DocumentInfo(""), self.image_score)
            for i, _ in enumerate(images)
        ]


def rows(*contents):
    return [
        RerankDocument(
            id=f"c{index + 1}",
            passage=PassageSource(content=content),
            score=0.5,
        )
        for index, content in enumerate(contents)
    ]


def image_hit(id, caption, vector_score, ocr_runes=0, *, image_info_json=None):
    if image_info_json is None:
        image_info_json = json.dumps(
            [{"url": f"resource://{id}", "caption": caption, "ocr_text": "字" * ocr_runes}]
        )
    return RerankDocument(
        id=id,
        passage=PassageSource(
            content=caption,
            chunk_type="image_vector",
            image_info_json=image_info_json,
        ),
        score=0.4,
        vector_score=vector_score,
    )


def png_bytes():
    output = BytesIO()
    Image.new("RGBA", (4, 4)).save(output, format="PNG")
    return output.getvalue()


def fail_image_load(_result, _event):
    raise OSError("gone")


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


def test_rerank_threshold_and_fallback_boundaries_are_inclusive():
    at_threshold = rerank(
        StubReranker([0.3, 0.2999]),
        "q",
        rows("at threshold", "below threshold"),
        RerankOptions(threshold=0.3, fallback_min_score=0.15),
    )
    assert ids(at_threshold.results) == ["c1"]
    assert at_threshold.diagnostics.outcome == "ok"
    assert at_threshold.diagnostics.effective_threshold == 0.3

    at_degrade_floor = rerank(
        StubReranker([0.3]),
        "q",
        rows("at degrade floor"),
        RerankOptions(threshold=0.4, fallback_min_score=0.15),
    )
    assert ids(at_degrade_floor.results) == ["c1"]
    assert at_degrade_floor.diagnostics.outcome == "threshold_degraded"
    assert at_degrade_floor.diagnostics.effective_threshold == 0.3

    at_fallback_minimum = rerank(
        StubReranker([0.15]),
        "q",
        rows("at fallback minimum"),
        RerankOptions(threshold=0.3, fallback_min_score=0.15),
    )
    assert ids(at_fallback_minimum.results) == ["c1"]
    assert at_fallback_minimum.diagnostics.outcome == "fallback_top1"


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


def test_candidate_budget_skips_empty_passages_before_scoring_retrieval_scores():
    source = rows("", "relevant document", "another document")
    source[0].score = 1.0
    source[1].score = 0.9
    source[2].score = 0.8
    model = StubReranker([0.9])

    output = rerank(
        model,
        "query",
        source,
        RerankOptions(max_candidates=1, threshold=0.3),
    )

    assert model.documents == ["relevant document"]
    assert ids(output.results) == ["c2"]
    assert output.indices == [1]
    assert output.diagnostics.candidate_count == 1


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


def test_select_mmr_matches_naive_reference_on_overlapping_corpus():
    vocabulary = [
        "insurance",
        "policy",
        "claim",
        "premium",
        "deductible",
        "liability",
        "coverage",
        "endorsement",
        "underwriting",
        "reinsurance",
        "subrogation",
        "indemnity",
        "exclusion",
        "rider",
        "annuity",
    ]
    state = 42

    def next_index(modulus):
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (state >> 33) % modulus

    source = []
    for index in range(40):
        words = [vocabulary[next_index(len(vocabulary))] for _ in range(12)]
        source.append(
            RerankDocument(
                id=f"chunk-{index:03d}",
                passage=PassageSource(content=f"chunk {index} {' '.join(words)}"),
                score=next_index(20) / 20.0,
            )
        )

    def naive_select(k, lambda_):
        tokens = [tokenize_simple(result.passage.content) for result in source]
        selected = []
        while len(selected) < min(k, len(source)):
            best_index = None
            best_score = -math.inf
            for index, result in enumerate(source):
                if index in selected:
                    continue
                redundancy = 0.0
                for selected_index in selected:
                    left, right = tokens[index], tokens[selected_index]
                    union = left | right
                    jaccard = len(left & right) / len(union) if union else 0.0
                    redundancy = max(redundancy, jaccard)
                score = lambda_ * result.score - (1.0 - lambda_) * redundancy
                if score > best_score:
                    best_index, best_score = index, score
            assert best_index is not None
            selected.append(best_index)
        return selected

    for k, lambda_ in ((1, 0.7), (5, 0.7), (12, 0.3), (40, 0.9), (60, 0.5)):
        assert select_mmr(source, k, lambda_) == naive_select(k, lambda_)


@pytest.mark.parametrize(
    "raw,expected",
    [("0.42", 0.42), ("not-a-number", 0.7)],
)
def test_pre_boost_score_reads_metadata_and_falls_back(raw, expected):
    result = rows("body")[0]
    result.score = 0.7
    result.metadata = {"composite_score": raw}
    assert pre_boost_score(result) == expected


def test_rerank_scores_image_vector_hits_by_image_for_a_vision_model():
    model = VisionReranker([0.8], image_score=0.9)
    source = [
        rows("refund policy text")[0],
        image_hit("img", "a red circle", 0.2),
    ]
    loaded = []

    output = rerank(
        model,
        "q",
        source,
        RerankOptions(
            threshold=0.5,
            load_image=lambda result, _event: loaded.append(result.id) or png_bytes(),
        ),
    )

    assert loaded == ["img"]
    assert model.images == 1
    assert "a red circle" not in model.documents
    assert ids(output.results) == ["img", "c1"]
    assert output.diagnostics.images_scored == 1


def test_rerank_propagates_cancellation_to_image_loading_and_both_model_calls():
    event = Event()
    model = VisionReranker([0.8], image_score=0.9)
    source = [rows("text evidence")[0], image_hit("img", "chart", 0.4)]
    load_events = []

    output = rerank(
        model,
        "q",
        source,
        RerankOptions(
            threshold=0.1,
            load_image=lambda _row, cancel: load_events.append(cancel) or png_bytes(),
        ),
        cancellation_event=event,
    )

    assert output.diagnostics.applied
    assert load_events == [event]
    assert model.image_cancellation_event is event
    assert model.cancellation_event is event


def test_cancelled_text_model_call_degrades_to_original_rows():
    event = Event()
    event.set()

    class CancelledModel(StubReranker):
        def rerank(self, query, documents, *, cancellation_event=None):
            assert cancellation_event is event
            raise RuntimeError("rerank canceled")

    source = rows("first", "second")
    output = rerank(
        CancelledModel(),
        "q",
        source,
        RerankOptions(threshold=0.2),
        cancellation_event=event,
    )

    assert output.diagnostics.outcome == "model_error"
    assert output.results == source
    assert output.indices == [0, 1]


@pytest.mark.parametrize(
    "loader,image_error",
    [
        (fail_image_load, None),
        (lambda _result, _event: b"%PDF-1.7", None),
        (lambda _result, _event: png_bytes(), RuntimeError("upstream 500")),
    ],
    ids=["unreadable", "not-image", "image-call-failed"],
)
def test_rerank_falls_back_to_text_when_image_path_fails(loader, image_error):
    model = VisionReranker([0.7], image_score=0.1, image_error=image_error)
    output = rerank(
        model,
        "q",
        [image_hit("img", "a red circle", 0.2)],
        RerankOptions(threshold=0.5, load_image=loader),
    )

    assert "a red circle" in model.documents
    assert ids(output.results) == ["img"]
    assert output.diagnostics.images_scored == 0


def test_text_reranker_keeps_only_strong_pictorial_image_vectors():
    source = [
        rows("refund policy text")[0],
        image_hit("weak", "a weak photo", 0.3),
        image_hit("strong", "a strong photo", 0.55, 10),
        image_hit("mid", "a mid photo", 0.45),
        image_hit("below", "a weak vector", 0.1),
        image_hit("screenshot", "mostly text", 0.9, 200),
    ]
    model = StubReranker([0.8, 0.1, 0.1, 0.1, 0.1, 0.1])

    output = rerank(
        model,
        "q",
        source,
        RerankOptions(threshold=0.5, image_keep_score=0.2),
    )

    assert ids(output.results) == ["c1", "strong", "mid"]
    assert [row.metadata["kept_by"] for row in output.results[1:]] == [
        "image_vector",
        "image_vector",
    ]
    assert output.indices == [0, 2, 3]
    assert output.diagnostics.images_kept == 2


def test_vector_can_keep_pictorial_image_when_no_text_result_passes():
    model = StubReranker([0.1, 0.1])
    output = rerank(
        model,
        "q",
        [rows("unrelated")[0], image_hit("photo", "a photo", 0.6)],
        RerankOptions(threshold=0.5, fallback_min_score=0.15, image_keep_score=0.3),
    )

    assert ids(output.results) == ["photo"]
    assert output.diagnostics.outcome == "all_below_threshold"
    assert output.diagnostics.images_kept == 1


def test_image_vector_keep_is_opt_in_and_does_not_override_vision_scores():
    source = [rows("relevant text")[0], image_hit("photo", "a photo", 0.9)]
    text_output = rerank(
        StubReranker([0.8, 0.1]),
        "q",
        source,
        RerankOptions(threshold=0.5),
    )
    assert ids(text_output.results) == ["c1"]

    vision_output = rerank(
        VisionReranker([0.8], image_score=0.1),
        "q",
        source,
        RerankOptions(
            threshold=0.5,
            image_keep_score=0.2,
            load_image=lambda _result, _event: png_bytes(),
        ),
    )
    assert ids(vision_output.results) == ["c1"]
    assert vision_output.diagnostics.images_kept == 0


def test_image_keep_ignores_malformed_metadata_and_uses_minimum_vector_score():
    source = [
        image_hit("broken", "an image", 0.9, image_info_json="not-json"),
        image_hit("valid", "another image", 0.24),
    ]
    output = rerank(
        StubReranker([0.1, 0.1]),
        "q",
        source,
        RerankOptions(
            threshold=0.5,
            fallback_min_score=0.15,
            image_keep_score=image_keep_score_for(0.2),
        ),
    )

    assert image_keep_score_for(0.2) == 0.25
    assert image_keep_score_for(0.4) == 0.4
    assert output.results == []
    assert output.diagnostics.images_kept == 0


def test_selection_diagnostics_explain_rejected_and_vector_protected_images():
    source = [
        image_hit("weak", "private image caption", 0.21),
        image_hit("protected", "another private caption", 0.4),
    ]
    options = RerankOptions(
        threshold=0.3,
        fallback_min_score=0.15,
        image_keep_score=0.25,
    )
    result = rerank(StubReranker([0.0, 0.0]), "q", source, options)
    summary = summarize_selection(source, result, options)

    assert summary["image_decision_counts"] == {
        "rerank_rejected": 1,
        "image_vector_fallback": 1,
    }
    assert summary["input_chunk_types"] == {"image_vector": 2}
    assert summary["output_chunk_types"] == {"image_vector": 1}
    samples = summary["image_samples"]
    assert samples[0]["vector_score"] == "0.2100"
    assert samples[0]["model_score"] == "0.0000"
    assert samples[0]["scored_as"] == "text"
    assert "private image caption" not in json.dumps(summary)


def test_selection_diagnostics_mark_model_error_and_encode_nonfinite_thresholds():
    source = [image_hit("image", "private caption", 0.3)]
    options = RerankOptions(threshold=-math.inf, fallback_min_score=-math.inf)
    result = rerank(StubReranker(error=RuntimeError("offline")), "q", source, options)
    summary = summarize_selection(source, result, options)

    assert summary["image_decision_counts"] == {"model_error_fallback": 1}
    assert summary["threshold"] == "-Inf"
    assert summary["fallback_min_score"] == "-Inf"
    json.dumps(summary, allow_nan=False)


def test_selection_diagnostics_cap_samples_but_count_every_image_decision():
    source = [image_hit(f"image-{index}", "private caption", 0.2) for index in range(12)]
    options = RerankOptions(threshold=0.5)
    result = rerank(StubReranker([0.1] * len(source)), "q", source, options)

    summary = summarize_selection(source, result, options)

    assert summary["image_decision_counts"] == {"kept": 1, "rerank_rejected": 11}
    assert len(summary["image_samples"]) == 10
    assert summary["image_samples_truncated"] == 2


def test_selection_diagnostics_distinguish_top_k_from_model_rejection():
    source = [
        image_hit("first", "first", 0.4),
        image_hit("second", "second", 0.3),
    ]
    options = RerankOptions(threshold=0.3, top_k=1)
    result = rerank(
        VisionReranker(image_score=0.9),
        "q",
        source,
        RerankOptions(
            threshold=options.threshold,
            top_k=options.top_k,
            load_image=lambda _row, _event: png_bytes(),
        ),
    )
    summary = summarize_selection(source, result, options)

    assert summary["image_decision_counts"] == {
        "kept": 1,
        "top_k_mmr_cut": 1,
    }
    assert summary["image_samples"][0]["scored_as"] == "image"


def test_rerank_records_selection_log_and_langfuse_span_on_model_error(
    monkeypatch, caplog
):
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    monkeypatch.setattr(reranking_module, "get_manager", lambda: manager)
    caplog.set_level("INFO", logger="rag_agentic.application.reranking")
    source = [image_hit("image", "private sentinel caption", 0.3)]

    try:
        result = rerank(
            StubReranker(error=RuntimeError("offline")),
            "q",
            source,
            RerankOptions(threshold=0.3),
        )

        assert result.diagnostics.outcome == "model_error"
        assert "diagnostics.rerank.selection" in caplog.text
        span = next(
            span
            for span in exporter.get_finished_spans()
            if span.name == "diagnostics.rerank.selection"
            and span.attributes.get("langfuse.observation.type") == "span"
        )
        payload = json.loads(span.attributes["langfuse.observation.output"])
        metadata = json.loads(span.attributes["langfuse.observation.metadata"])
        assert payload["outcome"] == "model_error"
        assert payload["image_decision_counts"] == {"model_error_fallback": 1}
        assert metadata == {
            "observation_kind": "diagnostic",
            "sample_scope": "image_vectors",
        }
        assert "private sentinel caption" not in span.attributes[
            "langfuse.observation.output"
        ]
    finally:
        manager.shutdown()
        init(LangfuseConfig(enabled=False))
