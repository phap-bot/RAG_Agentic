import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag_agentic.models.batch_embedding import BatchEmbedder
from rag_agentic.models.embedding_concurrency import ConcurrencyEmbedder
from rag_agentic.models.embedding_contracts import EmbeddingImage, ImageInputLimits
from rag_agentic.models.embedding_langfuse import (
    LangfuseEmbedder,
    wrap_langfuse_embedder,
)
from rag_agentic.models.embedding_runtime import (
    EmbeddingConfig,
    create_local_ollama_embedder,
)
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.tracing.langfuse import LangfuseConfig, init


class FakeEmbedder:
    def __init__(self, *, images=False, error=None):
        self.images = images
        self.error = error
        self.calls = []

    def embed(self, text, *, cancellation_event=None):
        self.calls.append(("embed", [text]))
        if self.error:
            raise self.error
        return [float(len(text)), 2.0, 3.0, 4.0]

    def batch_embed(self, texts, *, cancellation_event=None):
        self.calls.append(("batch", list(texts)))
        if self.error:
            raise self.error
        return [[float(len(text)), 2.0, 3.0, 4.0] for text in texts]

    def batch_embed_images(self, images, *, cancellation_event=None):
        self.calls.append(("images", list(images)))
        if self.error:
            raise self.error
        return [[float(len(image.data)), 2.0, 3.0, 4.0] for image in images]

    def accepts_images(self):
        return self.images

    def image_limits(self):
        return ImageInputLimits(max_bytes=100, mime_types=("image/png",))

    def get_model_name(self):
        return "embed-model"

    def get_model_id(self):
        return "embed-7"

    def get_dimensions(self):
        return 4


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


def generations(exporter, name):
    return [
        span
        for span in exporter.get_finished_spans()
        if span.name == name
        and span.attributes.get("langfuse.observation.type") == "generation"
    ]


def test_single_embedding_records_input_dimensions_vector_preview_and_rune_usage():
    manager, exporter = manager_and_exporter()
    client = LangfuseEmbedder(FakeEmbedder(), manager)
    vector = client.embed("a中🙂")
    assert vector == [3.0, 2.0, 3.0, 4.0]
    span = generations(exporter, "embedding.embed")[0]
    assert span.attributes["langfuse.observation.input"] == '"a中🙂"'
    assert json.loads(span.attributes["langfuse.observation.metadata"]) == {
        "model_id": "embed-7",
        "dimensions": 4,
    }
    assert json.loads(span.attributes["langfuse.observation.output"]) == {
        "dimensions": 4,
        "vector_preview": [3.0, 2.0, 3.0],
    }
    assert json.loads(span.attributes["langfuse.observation.usage_details"]) == {
        "input": 1,
        "total": 1,
        "unit": "TOKENS",
    }
    manager.shutdown()


def test_batch_embedding_uses_bounded_text_preview_and_aggregate_usage():
    manager, exporter = manager_and_exporter()
    texts = ["一" * 130, "b", "c", "d", "e", "f"]
    client = LangfuseEmbedder(FakeEmbedder(), manager)
    vectors = client.batch_embed(texts)
    span = generations(exporter, "embedding.batch_embed")[0]
    prompt = json.loads(span.attributes["langfuse.observation.input"])
    assert prompt["count"] == 6
    assert len(prompt["preview"]) == 5
    assert prompt["preview"][0] == "一" * 120 + "..."
    assert json.loads(span.attributes["langfuse.observation.metadata"]) == {
        "model_id": "embed-7",
        "dimensions": 4,
        "batch_size": 6,
    }
    assert json.loads(span.attributes["langfuse.observation.output"]) == {
        "count": 6,
        "dimensions": 4,
    }
    assert (
        json.loads(span.attributes["langfuse.observation.usage_details"])["input"] == 38
    )
    assert len(vectors) == 6
    manager.shutdown()


def test_image_batch_is_redacted_and_has_no_fabricated_token_usage():
    manager, exporter = manager_and_exporter()
    client = LangfuseEmbedder(FakeEmbedder(images=True), manager)
    images = [EmbeddingImage(data=b"secret-image-bytes", mime_type="image/png")]
    assert client.accepts_images()
    assert client.image_limits() == ImageInputLimits(
        max_bytes=100, mime_types=("image/png",)
    )
    vectors = client.batch_embed_images(images)
    span = generations(exporter, "embedding.batch_embed_images")[0]
    assert (
        b"secret-image-bytes"
        not in span.attributes["langfuse.observation.input"].encode()
    )
    assert json.loads(span.attributes["langfuse.observation.input"]) == {
        "count": 1,
        "preview": ["<image/png, 18 bytes>"],
    }
    assert "langfuse.observation.usage_details" not in span.attributes
    assert json.loads(span.attributes["langfuse.observation.output"]) == {
        "count": 1,
        "dimensions": 4,
    }
    assert len(vectors) == 1
    manager.shutdown()


def test_embedding_errors_are_recorded_and_original_errors_propagate():
    manager, exporter = manager_and_exporter()
    marker = RuntimeError("provider down")
    client = LangfuseEmbedder(FakeEmbedder(error=marker), manager)
    with pytest.raises(RuntimeError, match="provider down"):
        client.embed("text")
    span = generations(exporter, "embedding.embed")[0]
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "provider down"
    manager.shutdown()


def test_batch_pool_routes_each_chunk_through_langfuse_and_concurrency(monkeypatch):
    manager, exporter = manager_and_exporter()
    monkeypatch.setenv("BATCH_EMBED_SIZE", "5")
    provider = FakeEmbedder()
    with ThreadPoolExecutor(max_workers=3) as pool:
        concurrency = ConcurrencyEmbedder(provider, pooler=BatchEmbedder(pool))
        client = LangfuseEmbedder(concurrency, manager)
        vectors = client.batch_embed_with_pool(
            ["a", "bb", "ccc", "dddd", "eeeee", "f", "g", "h", "i", "j", "k", "l"]
        )
    spans = generations(exporter, "embedding.batch_embed")
    assert len(spans) == 3
    assert sorted(
        json.loads(span.attributes["langfuse.observation.input"])["count"]
        for span in spans
    ) == [2, 5, 5]
    assert len(vectors) == 12
    manager.shutdown()


def test_disabled_wrapper_is_noop_and_preserves_image_capability():
    manager, error = init(LangfuseConfig(enabled=False))
    assert error is None
    inner = FakeEmbedder(images=True)
    assert wrap_langfuse_embedder(inner, manager) is inner
    manager.shutdown()


def test_local_embedding_factory_installs_langfuse_above_concurrency():
    from rag_agentic.models.embedding_concurrency import ConcurrencyEmbedder

    manager, _ = manager_and_exporter()
    client = create_local_ollama_embedder(
        EmbeddingConfig(
            source="local", model_name="nomic-embed-text", model_id="local-embed"
        ),
        service=OllamaService(base_url="http://localhost:11434", optional=True),
    )
    assert isinstance(client, LangfuseEmbedder)
    assert isinstance(client.inner, ConcurrencyEmbedder)
    assert client.get_model_id() == "local-embed"
    manager.shutdown()
