import json

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag_agentic.models.embedding_contracts import EmbeddingImage, ImageInputLimits
from rag_agentic.models.rerank_contracts import DocumentInfo, RankResult
from rag_agentic.models.rerank_langfuse import LangfuseReranker, wrap_langfuse_reranker
from rag_agentic.tracing.langfuse import LangfuseConfig, init


class FakeReranker:
    def __init__(self, results=None, *, images=False, error=None):
        self.results = results or []
        self.images = images
        self.error = error
        self.calls = []

    def rerank(self, query, documents, *, cancellation_event=None):
        self.calls.append(("text", query, documents))
        if self.error:
            raise self.error
        return self.results

    def rerank_images(self, query, images, *, cancellation_event=None):
        self.calls.append(("images", query, images))
        if self.error:
            raise self.error
        return self.results

    def accepts_images(self):
        return self.images

    def image_limits(self):
        return ImageInputLimits(max_bytes=100, mime_types=("image/png",))

    def get_model_name(self):
        return "rerank-model"

    def get_model_id(self):
        return "rerank-4"

    def max_passage_runes(self, query):
        return max(200 - len(query), 0)


def manager_and_exporter():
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
    return manager, exporter


def generation(exporter, name="rerank"):
    return next(
        s
        for s in exporter.get_finished_spans()
        if s.name == name
        and s.attributes.get("langfuse.observation.type") == "generation"
    )


def test_rerank_records_query_document_preview_metadata_stats_and_usage():
    manager, exporter = manager_and_exporter()
    docs = ["文書一", "b" * 170]
    results = [
        RankResult(index=1, document=DocumentInfo(docs[1]), relevance_score=0.8),
        RankResult(index=0, document=DocumentInfo(docs[0]), relevance_score=0.2),
    ]
    client = LangfuseReranker(FakeReranker(results), manager)
    actual = client.rerank("q🙂", docs)
    span = generation(exporter)
    request = json.loads(span.attributes["langfuse.observation.input"])
    assert request == {
        "query": "q🙂",
        "document_count": 2,
        "documents_preview": [
            {"index": 0, "preview": "文書一", "length": 3},
            {"index": 1, "preview": "b" * 160 + "...", "length": 170},
        ],
    }
    assert json.loads(span.attributes["langfuse.observation.metadata"]) == {
        "model_id": "rerank-4",
        "num_queries": 1,
        "total_chars": 175,
        "avg_doc_chars": 86,
    }
    output = json.loads(span.attributes["langfuse.observation.output"])
    assert output["results"] == [
        {"rank": 1, "index": 1, "model_score": 0.8, "preview": "b" * 160 + "..."},
        {"rank": 2, "index": 0, "model_score": 0.2, "preview": "文書一"},
    ]
    assert output["total_count"] == 2
    assert output["score_stats"] == {"min": 0.2, "max": 0.8, "avg": 0.5}
    assert json.loads(span.attributes["langfuse.observation.usage_details"]) == {
        "input": 45,
        "total": 45,
        "unit": "TOKENS",
    }
    assert actual == results
    assert client.max_passage_runes("query") == 195
    manager.shutdown()


def test_rerank_scores_more_than_fifty_are_summarized_and_truncated():
    manager, exporter = manager_and_exporter()
    docs = [f"document-{i}" for i in range(55)]
    results = [
        RankResult(index=i, document=DocumentInfo(docs[i]), relevance_score=float(i))
        for i in range(55)
    ]
    client = LangfuseReranker(FakeReranker(results), manager)
    client.rerank("query", docs)
    output = json.loads(generation(exporter).attributes["langfuse.observation.output"])
    assert len(output["results"]) == 50
    assert output["truncated"] == 5
    assert output["total_count"] == 55
    assert output["score_stats"] == {"min": 0.0, "max": 54.0, "avg": 27.0}
    manager.shutdown()


def test_rerank_error_is_recorded_and_propagated():
    manager, exporter = manager_and_exporter()
    client = LangfuseReranker(
        FakeReranker(error=RuntimeError("vendor failed")), manager
    )
    with pytest.raises(RuntimeError, match="vendor failed"):
        client.rerank("q", ["doc"])
    span = generation(exporter)
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "vendor failed"
    manager.shutdown()


def test_image_rerank_redacts_payload_and_preserves_capabilities():
    manager, exporter = manager_and_exporter()
    images = [EmbeddingImage(b"private-image", "image/png")]
    results = [RankResult(index=0, document=DocumentInfo(""), relevance_score=0.9)]
    client = LangfuseReranker(FakeReranker(results, images=True), manager)
    assert client.accepts_images()
    assert client.image_limits() == ImageInputLimits(
        max_bytes=100, mime_types=("image/png",)
    )
    assert client.rerank_images("what?", images) == results
    span = generation(exporter, "rerank.images")
    assert json.loads(span.attributes["langfuse.observation.input"]) == {
        "query": "what?",
        "document_count": 1,
        "images": [{"index": 0, "preview": "<image/png, 13 bytes>", "length": 21}],
    }
    assert "private-image" not in span.attributes["langfuse.observation.input"]
    assert "langfuse.observation.usage_details" not in span.attributes
    assert (
        json.loads(span.attributes["langfuse.observation.output"])["results"][0][
            "preview"
        ]
        == "<image/png, 13 bytes>"
    )
    manager.shutdown()


def test_disabled_wrapper_is_identity():
    manager, error = init(LangfuseConfig(enabled=False))
    assert error is None
    inner = FakeReranker(images=True)
    assert wrap_langfuse_reranker(inner, manager) is inner
    manager.shutdown()


def test_langfuse_wrapper_rejects_image_call_when_inner_model_declines_support():
    inner = FakeReranker(images=False)
    client = LangfuseReranker(inner, manager=None)

    with pytest.raises(NotImplementedError, match="does not accept images"):
        client.rerank_images("what?", [EmbeddingImage(b"private", "image/png")])

    assert inner.calls == []


def test_remote_factory_installs_langfuse_outside_protocol_reranker(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime
    from rag_agentic.models.rerank_runtime import RerankConfig, create_remote_reranker
    from rag_agentic.models.runtime import ModelRuntime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    manager, _ = manager_and_exporter()
    client = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            model_id="rerank-42",
            api_key="secret",
        ),
        runtime=ModelRuntime(),
    )
    assert isinstance(client, LangfuseReranker)
    assert client.get_model_id() == "rerank-42"
    assert client.max_passage_runes("query") == 0
    manager.shutdown()
