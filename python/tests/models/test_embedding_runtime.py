import pytest

from rag_agentic.models.protocols.ollama_embedding import OllamaEmbedder
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.embedding_runtime import (
    EmbeddingConfig,
    UnsupportedPythonEmbeddingSource,
    config_from_model,
    create_local_ollama_embedder,
    create_remote_embedder,
)
from rag_agentic.models.embedding_concurrency import ConcurrencyEmbedder
from rag_agentic.models.embedding_context import (
    current_embed_input_type,
    using_embed_input_type,
)
from rag_agentic.models.embedding_contracts import EmbeddingImage, EmbedInputType
from rag_agentic.models.runtime import ModelRuntime
from rag_agentic.models.runtime import ModelRef
import rag_agentic.models.embedding_runtime as embedding_runtime


def _allow_test_base_url(monkeypatch):
    checked = []
    monkeypatch.setattr(
        embedding_runtime,
        "validate_url_for_ssrf",
        lambda url: checked.append(url),
    )
    return checked


def _openai_embedding_runtime(tmp_path, compat=None, inputs=None, provider="openai"):
    catalog = tmp_path / "models.json"
    import json

    catalog.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    provider: [
                        {
                            "id": "embed-custom",
                            "type": "Embedding",
                            "input": inputs or ["text"],
                            "compat": compat or {},
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    return ModelRuntime(catalog)


def test_embed_input_context_restores_nested_document_and_query_modes():
    assert current_embed_input_type() == EmbedInputType.DOCUMENT
    with using_embed_input_type(EmbedInputType.QUERY):
        assert current_embed_input_type() == EmbedInputType.QUERY
        with using_embed_input_type(EmbedInputType.DOCUMENT):
            assert current_embed_input_type() == EmbedInputType.DOCUMENT
        assert current_embed_input_type() == EmbedInputType.QUERY
    assert current_embed_input_type() == EmbedInputType.DOCUMENT


def test_remote_openai_factory_connects_runtime_protocol_and_concurrency(
    tmp_path, monkeypatch
):
    checked_urls = _allow_test_base_url(monkeypatch)
    runtime = _openai_embedding_runtime(
        tmp_path,
        compat={
            "max_batch_size": 2,
            "input_type_field": "task",
            "input_type_values": {"document": "doc", "query": "query"},
        },
    )
    config = EmbeddingConfig(
        source="remote",
        base_url="http://127.0.0.1:8000/v1",
        model_name="embed-custom",
        api_key="secret",
        model_id="row-embed",
        provider="openai",
        max_concurrency=3,
        dimensions=384,
        supports_dimension_override=True,
        extra_config={"remote_model_name": "wire-embed"},
        custom_headers={"X-Tenant": "tenant-1"},
    )

    embedder = create_remote_embedder(config, runtime=runtime)

    assert isinstance(embedder, ConcurrencyEmbedder)
    assert embedder.max_concurrency == 3
    assert embedder.get_model_name() == "embed-custom"
    assert embedder.get_model_id() == "row-embed"
    assert embedder.get_dimensions() == 384
    assert embedder.accepts_images() is False
    assert embedder.inner.client.endpoint.model == "wire-embed"
    assert embedder.inner.client.endpoint.headers["X-Tenant"] == "tenant-1"
    assert embedder.inner.client.endpoint.auth is not None
    assert embedder.inner.client.dimensions == 384
    assert checked_urls == ["http://127.0.0.1:8000/v1"]


def test_remote_embedding_factory_uses_shared_batch_pooler_by_default(monkeypatch):
    _allow_test_base_url(monkeypatch)

    class RecordingPooler:
        def __init__(self):
            self.model = None
            self.texts = None

        def batch_embed_with_pool(self, model, texts, *, cancellation_event=None):
            self.model = model
            self.texts = list(texts)
            return [[float(index)] for index, _ in enumerate(texts)]

    pooler = RecordingPooler()
    monkeypatch.setattr(
        embedding_runtime, "default_batch_embedder", lambda: pooler
    )
    runtime = ModelRuntime()
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="openai",
            base_url="https://embedding.example.test/v1",
            model_name="text-embedding-3-small",
        ),
        runtime=runtime,
    )

    assert embedder.batch_embed_with_pool(["first", "second"]) == [[0.0], [1.0]]
    assert pooler.model is embedder
    assert pooler.texts == ["first", "second"]


def test_remote_azure_embedding_builds_legacy_request_with_api_key(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="azure_openai",
            base_url="https://resource.openai.azure.com",
            model_name="model-row-name",
            api_key="azure-secret",
            dimensions=256,
            supports_dimension_override=True,
            extra_config={
                "remote_model_name": "production-deployment",
                "api_version": "2024-10-21",
            },
        ),
        runtime=ModelRuntime(),
    )

    client = embedder.inner.client
    url = client.url()
    body = client.build_request_body(["hello"], "document")
    request = client.endpoint.new_request(url, body)

    assert url == (
        "https://resource.openai.azure.com/openai/deployments/"
        "production-deployment/embeddings?api-version=2024-10-21"
    )
    assert request.headers["api-key"] == "azure-secret"
    assert request.body == (
        b'{"model":"production-deployment","input":["hello"],'
        b'"encoding_format":"float","dimensions":256}'
    )


def test_remote_openrouter_embedding_builds_compatible_request(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="openrouter",
            model_name="openai/text-embedding-3-small",
            api_key="openrouter-secret",
            dimensions=256,
            supports_dimension_override=True,
        ),
        runtime=ModelRuntime(),
    )

    client = embedder.inner.client
    request = client.endpoint.new_request(
        client.url(), client.build_request_body(["hello"], "document")
    )

    assert request.url == "https://openrouter.ai/api/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer openrouter-secret"
    assert request.body == (
        b'{"model":"openai/text-embedding-3-small","input":["hello"],'
        b'"encoding_format":"float","dimensions":256}'
    )


def test_remote_novita_embedding_sends_encoding_format_without_dimensions(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="novita",
            model_name="baai/bge-m3",
            api_key="novita-secret",
            dimensions=256,
            supports_dimension_override=True,
        ),
        runtime=ModelRuntime(),
    )

    client = embedder.inner.client
    request = client.endpoint.new_request(
        client.url(), client.build_request_body(["hello"], "document")
    )

    assert request.url == "https://api.novita.ai/openai/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer novita-secret"
    assert request.body == (
        b'{"model":"baai/bge-m3","input":["hello"],'
        b'"encoding_format":"float"}'
    )


def test_remote_requesty_embedding_sends_dimensions_and_encoding_format(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="requesty",
            model_name="openai/text-embedding-3-small",
            api_key="requesty-secret",
            dimensions=256,
            supports_dimension_override=True,
        ),
        runtime=ModelRuntime(),
    )

    client = embedder.inner.client
    request = client.endpoint.new_request(
        client.url(), client.build_request_body(["hello"], "document")
    )

    assert request.url == "https://router.requesty.ai/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer requesty-secret"
    assert request.body == (
        b'{"model":"openai/text-embedding-3-small","input":["hello"],'
        b'"encoding_format":"float","dimensions":256}'
    )


def test_remote_runcrate_embedding_sends_encoding_format_and_dimensions(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="runcrate",
            model_name="Qwen/Qwen3-Embedding-8B",
            api_key="runcrate-secret",
            dimensions=512,
            supports_dimension_override=True,
        ),
        runtime=ModelRuntime(),
    )

    client = embedder.inner.client
    request = client.endpoint.new_request(
        client.url(), client.build_request_body(["hello"], "document")
    )

    assert request.url == "https://api.runcrate.ai/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer runcrate-secret"
    assert request.body == (
        b'{"model":"Qwen/Qwen3-Embedding-8B","input":["hello"],'
        b'"encoding_format":"float","dimensions":512}'
    )


def test_remote_hunyuan_embedding_sends_only_model_and_input(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="hunyuan",
            model_name="hunyuan-embedding",
            api_key="hunyuan-secret",
            dimensions=1024,
            supports_dimension_override=True,
            truncate_prompt_tokens=300,
        ),
        runtime=ModelRuntime(),
    )

    client = embedder.inner.client
    request = client.endpoint.new_request(
        client.url(), client.build_request_body(["hello"], "document")
    )

    assert request.url == "https://api.hunyuan.cloud.tencent.com/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer hunyuan-secret"
    assert request.body == (
        b'{"model":"hunyuan-embedding","input":["hello"]}'
    )


def test_remote_qianfan_embedding_splits_at_provider_and_model_batch_limits(
    monkeypatch,
):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="qianfan",
            model_name="embedding-v1",
            api_key="qianfan-secret",
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": index, "embedding": [float(len(text))]}
                for index, text in enumerate(body["input"])
            ]
        }

    monkeypatch.setattr(
        embedder.inner.client.endpoint, "post_json_with_retry", send
    )
    texts = [f"item-{index}" for index in range(17)]
    vectors = embedder.batch_embed(texts)

    assert vectors == [[float(len(text))] for text in texts]
    assert len(requests) == 2
    assert [len(body["input"]) for _, body in requests] == [16, 1]
    assert all(
        url == "https://qianfan.baidubce.com/v2/embeddings" for url, _ in requests
    )
    assert all(body["model"] == "embedding-v1" for _, body in requests)
    assert all(body["encoding_format"] == "float" for _, body in requests)
    assert all("dimensions" not in body for _, body in requests)

    tao = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="qianfan",
            model_name="tao-8k",
            api_key="qianfan-secret",
        ),
        runtime=runtime,
    )
    requests.clear()
    monkeypatch.setattr(tao.inner.client.endpoint, "post_json_with_retry", send)
    assert len(tao.batch_embed(["a", "bb", "ccc"])) == 3
    assert [len(body["input"]) for _, body in requests] == [1, 1, 1]
    assert all(body["model"] == "tao-8k" for _, body in requests)


def test_remote_jina_embedding_sends_dimensions_and_fixed_truncation(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="jina",
            model_name="jina-embeddings-v3",
            api_key="jina-secret",
            dimensions=256,
            supports_dimension_override=True,
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": index, "embedding": [0.1]}
                for index, _text in enumerate(body["input"])
            ]
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["hello"])[0] == pytest.approx([0.1])

    assert requests == [
        (
            "https://api.jina.ai/v1/embeddings",
            {
                "model": "jina-embeddings-v3",
                "input": ["hello"],
                "dimensions": 256,
                "truncate": True,
            },
        )
    ]


def test_remote_jina_image_embedding_sends_one_image_per_request_and_validates_batch(
    monkeypatch,
):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="jina",
            model_name="jina-embeddings-v5-omni-small",
            api_key="jina-secret",
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    images = [EmbeddingImage(b"one", "image/png"), EmbeddingImage(b"two", "image/png")]
    vectors = embedder.batch_embed_images(images)
    assert [vector[0] for vector in vectors] == pytest.approx([0.1, 0.1])

    assert len(requests) == 2
    for (_, body), image in zip(requests, images, strict=True):
        assert body == {
            "model": "jina-embeddings-v5-omni-small",
            "input": [{"image": image.data_uri()}],
            "truncate": True,
        }

    requests.clear()
    oversized = EmbeddingImage(b"x" * 5_000_001, "image/png")
    with pytest.raises(ValueError, match="image 1.*limit"):
        embedder.batch_embed_images([images[0], oversized])
    assert not requests


def test_remote_nvidia_embedding_maps_document_and_query_input_types(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="nvidia",
            model_name="nvidia/nemotron-3-embed-1b",
            api_key="nvidia-secret",
            dimensions=1024,
            supports_dimension_override=True,
            truncate_prompt_tokens=512,
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": index, "embedding": [0.25]}
                for index, _text in enumerate(body["input"])
            ]
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["document"])[0] == pytest.approx([0.25])
    with using_embed_input_type(EmbedInputType.QUERY):
        assert embedder.batch_embed(["question"])[0] == pytest.approx([0.25])

    assert requests == [
        (
            "https://integrate.api.nvidia.com/v1/embeddings",
            {
                "model": "nvidia/nemotron-3-embed-1b",
                "input": ["document"],
                "encoding_format": "float",
                "input_type": "passage",
                "truncate": "END",
            },
        ),
        (
            "https://integrate.api.nvidia.com/v1/embeddings",
            {
                "model": "nvidia/nemotron-3-embed-1b",
                "input": ["question"],
                "encoding_format": "float",
                "input_type": "query",
                "truncate": "END",
            },
        ),
    ]


def test_remote_gpustack_embedding_sends_vllm_compat_fields(monkeypatch):
    _allow_test_base_url(monkeypatch)
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="gpustack",
            base_url="https://gpustack.example/v1",
            model_name="bge-m3",
            api_key="gpustack-secret",
            dimensions=768,
            supports_dimension_override=True,
            truncate_prompt_tokens=256,
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [0.5]}]}

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["document"])[0] == pytest.approx([0.5])

    assert requests == [
        (
            "https://gpustack.example/v1/embeddings",
            {
                "model": "bge-m3",
                "input": ["document"],
                "encoding_format": "float",
                "dimensions": 768,
                "truncate_prompt_tokens": 256,
            },
        )
    ]


def test_remote_aliyun_multimodal_embedding_uses_catalog_native_protocol(
    tmp_path, monkeypatch
):
    _allow_test_base_url(monkeypatch)
    runtime = _openai_embedding_runtime(
        tmp_path,
        compat={"api": "dashscope-embeddings", "dimensions_field": "dimension"},
        inputs=["text", "image"],
        provider="aliyun",
    )
    config = EmbeddingConfig(
        source="remote",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_name="embed-custom",
        api_key="secret",
        model_id="row-aliyun",
        provider="aliyun",
        dimensions=1152,
        supports_dimension_override=True,
        max_concurrency=4,
    )

    embedder = create_remote_embedder(config, runtime=runtime)

    assert isinstance(embedder, ConcurrencyEmbedder)
    assert embedder.get_model_id() == "row-aliyun"
    assert embedder.get_dimensions() == 1152
    assert embedder.accepts_images()
    assert embedder.inner.client.endpoint.url == (
        "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
        "multimodal-embedding/multimodal-embedding"
    )


def test_remote_embedder_requires_a_model_name():
    with pytest.raises(ValueError, match="model name is required"):
        create_remote_embedder(EmbeddingConfig(source="remote"))


def test_real_volcengine_catalog_fuses_single_text_and_image_requests(monkeypatch):
    _allow_test_base_url(monkeypatch)
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(provider="volcengine", model="doubao-embedding-vision-251215")
    )
    assert str(resolved.protocol) == "ark-embeddings"
    assert resolved.settings.max_batch_size == 1
    assert resolved.accepts_images
    assert resolved.endpoint.url == (
        "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal"
    )

    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="volcengine",
            model_name="doubao-embedding-vision-251215",
            api_key="secret",
            supports_dimension_override=True,
            dimensions=2048,
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": {"embedding": [float(len(body["input"]))]}}

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)

    text_vectors = embedder.batch_embed(["first", "second"])
    image_vectors = embedder.batch_embed_images(
        [EmbeddingImage(b"one", "image/png"), EmbeddingImage(b"two", "image/png")]
    )

    assert text_vectors == [[1.0], [1.0]]
    assert image_vectors == [[1.0], [1.0]]
    assert len(requests) == 4
    assert all(url == resolved.endpoint.url for url, _ in requests)
    assert all(body["dimensions"] == 2048 for _, body in requests)
    assert [body["input"][0]["type"] for _, body in requests] == [
        "text",
        "text",
        "image_url",
        "image_url",
    ]


def test_disabled_message_batching_admits_text_and_images_one_at_a_time(monkeypatch):
    _allow_test_base_url(monkeypatch)
    runtime = ModelRuntime()
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="generic",
            base_url="https://vllm.example/v1",
            model_name="Qwen/Qwen3-VL-Embedding-8B",
            spec={"compat": {"batch_messages": False}},
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [1.0]}]}

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    meter_calls = []
    original_meter = embedding_runtime.run_metered_batch

    def record_meter(model_name, texts, image_count, call):
        meter_calls.append((len(texts), image_count))
        return original_meter(model_name, texts, image_count, call)

    monkeypatch.setattr(embedding_runtime, "run_metered_batch", record_meter)
    assert embedder.batch_embed(["first", "second"]) == [[1.0], [1.0]]
    assert meter_calls == [(1, 0), (1, 0)]
    assert len(requests) == 2

    meter_calls.clear()
    assert embedder.batch_embed_images(
        [EmbeddingImage(b"one", "image/png"), EmbeddingImage(b"two", "image/png")]
    ) == [[1.0], [1.0]]
    assert meter_calls == [(0, 1), (0, 1)]
    assert len(requests) == 4


def test_unknown_aliyun_text_model_keeps_openai_compatible_wire_contract(monkeypatch):
    _allow_test_base_url(monkeypatch)
    model_name = "qwen3.8-text-embedding"
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="aliyun",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_name=model_name,
            api_key="secret",
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": index, "embedding": [float(index + 1)]}
                for index, _ in reversed(list(enumerate(body["input"])))
            ]
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert requests == [
        (
            "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings",
            {
                "model": model_name,
                "input": ["a", "bb", "ccc"],
                "encoding_format": "float",
            },
        )
    ]


def test_retired_volcengine_text_model_uses_openai_embedding_endpoint(monkeypatch):
    _allow_test_base_url(monkeypatch)
    model_name = "doubao-embedding-text-240715"
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="volcengine",
            base_url="https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal",
            model_name=model_name,
            api_key="secret",
            dimensions=256,
            supports_dimension_override=True,
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": index, "embedding": [float(index + 1)]}
                for index, _ in reversed(list(enumerate(body["input"])))
            ]
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert requests == [
        (
            "https://ark.cn-beijing.volces.com/api/v3/embeddings",
            {
                "model": model_name,
                "input": ["a", "bb", "ccc"],
                "encoding_format": "float",
            },
        )
    ]


def test_aliyun_qwen25_vl_embedding_sends_one_text_per_request(monkeypatch):
    _allow_test_base_url(monkeypatch)
    model_name = "qwen2.5-vl-embedding"
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="aliyun",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_name=model_name,
            api_key="secret",
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "output": {
                "embeddings": [
                    {
                        "index": 0,
                        "embedding": [float(len(body["input"]["contents"]))],
                    }
                ]
            }
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["a", "bb", "ccc"]) == [[1.0], [1.0], [1.0]]
    assert [url for url, _ in requests] == [
        "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
    ] * 3
    assert [body["input"]["contents"] for _, body in requests] == [
        [{"text": "a"}],
        [{"text": "bb"}],
        [{"text": "ccc"}],
    ]


def test_modelscope_embedding_keeps_its_minimal_openai_wire_body(monkeypatch):
    _allow_test_base_url(monkeypatch)
    model_name = "Qwen/Qwen3-Embedding-8B"
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="modelscope",
            model_name=model_name,
            api_key="secret",
            dimensions=256,
            supports_dimension_override=True,
            truncate_prompt_tokens=300,
        ),
        runtime=ModelRuntime(),
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": index, "embedding": [float(index + 1)]}
                for index, _ in reversed(list(enumerate(body["input"])))
            ]
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert requests == [
        (
            "https://api-inference.modelscope.cn/v1/embeddings",
            {"model": model_name, "input": ["a", "bb", "ccc"]},
        )
    ]


def test_real_zhipu_embedding_models_preserve_documented_batch_and_dimension_rules(
    monkeypatch,
):
    runtime = ModelRuntime()
    embedding3 = runtime.resolve_embedding(
        ModelRef(provider="zhipu", model="embedding-3", api_key="secret")
    )
    assert str(embedding3.protocol) == "openai-embeddings"
    assert embedding3.base_url == "https://open.bigmodel.cn/api/paas/v4"
    assert embedding3.settings.dimensions_field == "dimensions"
    assert embedding3.settings.max_batch_size == 64
    assert not embedding3.settings.send_encoding_format
    headers = {}
    embedding3.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"

    import rag_agentic.models.embedding_runtime as embedding_runtime

    monkeypatch.setattr(embedding_runtime, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="zhipu",
            model_name="embedding-3",
            api_key="secret",
            dimensions=1024,
            supports_dimension_override=True,
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["sample"])[0] == pytest.approx([0.1])
    assert requests == [
        (
            "https://open.bigmodel.cn/api/paas/v4/embeddings",
            {"model": "embedding-3", "input": ["sample"], "dimensions": 1024},
        )
    ]

    embedding2 = runtime.resolve_embedding(
        ModelRef(provider="zhipu", model="embedding-2", api_key="secret")
    )
    assert embedding2.settings.dimensions_field == ""
    with pytest.raises(ValueError, match="API key is required for Zhipu BigModel"):
        runtime.resolve_embedding(ModelRef(provider="zhipu", model="embedding-3"))


def test_real_siliconflow_embeddings_keep_model_specific_dimension_rules(monkeypatch):
    runtime = ModelRuntime()
    bge = runtime.resolve_embedding(
        ModelRef(provider="siliconflow", model="BAAI/bge-m3", api_key="secret")
    )
    assert bge.base_url == "https://api.siliconflow.cn/v1"
    assert bge.settings.max_batch_size == 32
    assert bge.settings.send_encoding_format
    assert bge.settings.dimensions_field == ""

    qwen = runtime.resolve_embedding(
        ModelRef(
            provider="siliconflow",
            model="Qwen/Qwen3-Embedding-8B",
            api_key="secret",
        )
    )
    assert qwen.settings.dimensions_field == "dimensions"

    import rag_agentic.models.embedding_runtime as embedding_runtime

    monkeypatch.setattr(embedding_runtime, "validate_url_for_ssrf", lambda _url: None)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="siliconflow",
            model_name="Qwen/Qwen3-Embedding-8B",
            api_key="secret",
            dimensions=1024,
            supports_dimension_override=True,
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [0.25]}]}

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    assert embedder.batch_embed(["sample"])[0] == pytest.approx([0.25])
    assert requests == [
        (
            "https://api.siliconflow.cn/v1/embeddings",
            {
                "model": "Qwen/Qwen3-Embedding-8B",
                "input": ["sample"],
                "encoding_format": "float",
                "dimensions": 1024,
            },
        )
    ]
    with pytest.raises(ValueError, match="API key is required for SiliconFlow"):
        runtime.resolve_embedding(
            ModelRef(provider="siliconflow", model="Qwen/Qwen3-Embedding-8B")
        )


def test_real_gemini_catalog_uses_native_batch_method_and_header_auth(monkeypatch):
    _allow_test_base_url(monkeypatch)
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="gemini",
            model="gemini-embedding-2",
            api_key="google-secret",
        )
    )
    assert str(resolved.protocol) == "google-embeddings"
    assert resolved.accepts_images
    assert (
        resolved.endpoint.base_url == "https://generativelanguage.googleapis.com/v1beta"
    )
    assert resolved.endpoint.auth is not None
    auth_headers = {}
    resolved.endpoint.auth(auth_headers, b"")
    assert auth_headers == {"x-goog-api-key": "google-secret"}

    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="gemini",
            model_name="gemini-embedding-2",
            api_key="google-secret",
            model_id="google-row",
            dimensions=1024,
            supports_dimension_override=True,
        ),
        runtime=runtime,
    )
    client = embedder.inner.client
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "embeddings": [{"values": [i + 1]} for i, _ in enumerate(body["requests"])]
        }

    monkeypatch.setattr(client.endpoint, "post_json_with_retry", send)

    vectors = embedder.batch_embed(["first", "second"])
    image_vectors = embedder.batch_embed_images([EmbeddingImage(b"png", "image/png")])

    assert vectors == [[1.0], [2.0]]
    assert image_vectors == [[1.0]]
    assert requests[0][0].endswith("/models/gemini-embedding-2:batchEmbedContents")
    first_request = requests[0][1]["requests"][0]
    assert first_request["model"] == "models/gemini-embedding-2"
    assert first_request["embedContentConfig"] == {"outputDimensionality": 1024}
    assert requests[1][1]["requests"][0]["content"]["parts"] == [
        {"inlineData": {"mimeType": "image/png", "data": "cG5n"}}
    ]


def test_real_aliyun_catalog_image_batching_runs_through_remote_factory(monkeypatch):
    _allow_test_base_url(monkeypatch)
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(provider="aliyun", model="tongyi-embedding-vision-plus")
    )
    assert str(resolved.protocol) == "dashscope-embeddings"
    assert resolved.endpoint.url.endswith(
        "/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
    )

    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="aliyun",
            model_name="tongyi-embedding-vision-plus",
            api_key="secret",
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        contents = body["input"]["contents"]
        return {
            "output": {
                "embeddings": [
                    {"index": i, "embedding": [float(i)]} for i in range(len(contents))
                ]
            }
        }

    monkeypatch.setattr(embedder.inner.client.endpoint, "post_json_with_retry", send)
    images = [EmbeddingImage(bytes([i]), "image/png") for i in range(9)]

    vectors = embedder.batch_embed_images(images)

    assert vectors == [[float(i)] for i in range(8)] + [[0.0]]
    assert [len(body["input"]["contents"]) for _, body in requests] == [8, 1]
    assert all(url == resolved.endpoint.url for url, _ in requests)


def test_remote_embedder_splits_vendor_batches_and_obeys_query_context(
    tmp_path, monkeypatch
):
    _allow_test_base_url(monkeypatch)
    runtime = _openai_embedding_runtime(
        tmp_path,
        compat={
            "max_batch_size": 2,
            "input_type_field": "task",
            "input_type_values": {"document": "doc", "query": "query"},
        },
    )
    config = EmbeddingConfig(
        source="remote",
        base_url="https://api.example.com/v1",
        model_name="embed-custom",
        provider="openai",
        model_id="row-embed",
    )
    embedder = create_remote_embedder(config, runtime=runtime)
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "data": [
                {"index": i, "embedding": [float(len(text))]}
                for i, text in enumerate(body["input"])
            ]
        }

    monkeypatch.setattr(
        embedder.inner.client.endpoint, "post_json_with_retry", send, raising=False
    )

    with using_embed_input_type(EmbedInputType.QUERY):
        vectors = embedder.batch_embed(["a", "bb", "ccc", "dddd", "eeeee"])

    assert vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert len(requests) == 3
    assert [len(body["input"]) for _, body in requests] == [2, 2, 1]
    assert all(body["task"] == "query" for _, body in requests)


def test_remote_embedder_validates_all_images_before_sending_any(tmp_path, monkeypatch):
    _allow_test_base_url(monkeypatch)
    runtime = _openai_embedding_runtime(
        tmp_path,
        compat={
            "image_format": "messages",
            "max_image_batch_size": 1,
            "max_image_bytes": 3,
            "image_mime_types": ["image/png"],
        },
        inputs=["text", "image"],
    )
    config = EmbeddingConfig(
        source="remote",
        base_url="https://api.example.com/v1",
        model_name="embed-custom",
        provider="openai",
        model_id="row-embed",
    )
    embedder = create_remote_embedder(config, runtime=runtime)
    requests = []
    monkeypatch.setattr(
        embedder.inner.client.endpoint,
        "post_json_with_retry",
        lambda *args, **kwargs: requests.append(args) or {"data": [{"embedding": [1]}]},
        raising=False,
    )

    assert embedder.accepts_images()
    assert embedder.image_limits().max_bytes == 3
    with pytest.raises(ValueError, match="image is 7 bytes; the limit is 3"):
        embedder.batch_embed_images(
            [
                EmbeddingImage(b"png", "image/png"),
                EmbeddingImage(b"toolong", "image/png"),
            ]
        )
    assert requests == []


def test_config_from_model_maps_go_model_fields_and_cloud_credentials():
    config = config_from_model(
        {
            "id": "embed-1",
            "name": "bge-m3",
            "source": "local",
            "parameters": {
                "base_url": "http://ollama:11434",
                "api_key": "ignored-for-local",
                "provider": "ollama",
                "embedding_parameters": {
                    "dimension": 1024,
                    "truncate_prompt_tokens": 512,
                    "supports_dimension_override": True,
                },
                "max_concurrency": 3,
                "extra_config": {"keep_alive": "30m"},
                "custom_headers": {"X-Trace": "trace-1"},
                "spec": {"api": "ollama-embed"},
            },
        },
        app_id="cloud-app",
        app_secret="cloud-secret",
    )

    assert config == EmbeddingConfig(
        source="local",
        base_url="http://ollama:11434",
        model_name="bge-m3",
        api_key="ignored-for-local",
        truncate_prompt_tokens=512,
        dimensions=1024,
        supports_dimension_override=True,
        model_id="embed-1",
        provider="ollama",
        max_concurrency=3,
        spec={"api": "ollama-embed"},
        extra_config={"keep_alive": "30m"},
        custom_headers={"X-Trace": "trace-1"},
        app_id="cloud-app",
        app_secret="cloud-secret",
    )
    assert "ignored-for-local" not in repr(config)
    assert "cloud-secret" not in repr(config)
    assert "X-Trace" not in repr(config)


def test_remote_weknora_cloud_embedding_uses_signed_endpoint_and_native_body(
    monkeypatch,
):
    _allow_test_base_url(monkeypatch)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="weknoracloud",
            model_name="cloud-embedding",
            dimensions=256,
            supports_dimension_override=True,
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [0.25]}]}

    monkeypatch.setattr(
        embedder.inner.client.endpoint, "post_json_with_retry", send
    )
    assert embedder.batch_embed(["one document"])[0] == pytest.approx([0.25])
    assert requests == [
        (
            "https://weknora.weixin.qq.com/api/v1/embeddings",
            {
                "model": "cloud-embedding",
                "input": ["one document"],
                "dimensions": 256,
            },
        )
    ]
    headers = {}
    embedder.inner.client.endpoint.auth(
        headers, b'{"model":"cloud-embedding","input":["one document"]}'
    )
    assert headers["X-APPID"] == "tenant-app"
    assert headers["X-API-Key"] == "tenant-secret"


def test_remote_litellm_embedding_forwards_openai_dimensions_fields(monkeypatch):
    _allow_test_base_url(monkeypatch)
    embedder = create_remote_embedder(
        EmbeddingConfig(
            source="remote",
            provider="litellm",
            base_url="https://llm-proxy.example/v1",
            model_name="text-embedding-3-small",
            api_key="proxy-secret",
            dimensions=768,
            supports_dimension_override=True,
        )
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"data": [{"index": 0, "embedding": [0.5]}]}

    monkeypatch.setattr(
        embedder.inner.client.endpoint, "post_json_with_retry", send
    )
    assert embedder.batch_embed(["text"])[0] == pytest.approx([0.5])
    assert requests == [
        (
            "https://llm-proxy.example/v1/embeddings",
            {
                "model": "text-embedding-3-small",
                "input": ["text"],
                "encoding_format": "float",
                "dimensions": 768,
            },
        )
    ]
    headers = {}
    embedder.inner.client.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer proxy-secret"


def test_config_from_none_matches_zero_value_go_config():
    assert config_from_model(None) == EmbeddingConfig()


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ({"source": 7}, "model.source must be a string"),
        (
            {"parameters": {"embedding_parameters": {"dimension": "1024"}}},
            "embedding_parameters.dimension must be an integer",
        ),
        (
            {"parameters": {"extra_config": {"keep_alive": 30}}},
            "model parameters extra_config must contain string values",
        ),
    ],
)
def test_config_from_model_rejects_invalid_go_typed_fields(model, message):
    with pytest.raises(ValueError, match=message):
        config_from_model(model)


def test_local_factory_builds_ollama_embedder_from_model_config():
    config = EmbeddingConfig(
        source="LOCAL",
        model_name="bge-m3",
        truncate_prompt_tokens=512,
        dimensions=1024,
        supports_dimension_override=True,
        model_id="embed-2",
        max_concurrency=3,
        extra_config={"keep_alive": "1h"},
    )
    service = OllamaService(base_url="http://localhost:11434", optional=True)

    embedder = create_local_ollama_embedder(config, service=service)

    assert isinstance(embedder, ConcurrencyEmbedder)
    assert isinstance(embedder.inner, OllamaEmbedder)
    assert embedder.service is service
    assert embedder.get_model_name() == "bge-m3"
    assert embedder.get_model_id() == "embed-2"
    assert embedder.get_dimensions() == 1024
    assert embedder.max_concurrency == 3
    request = embedder.build_embedding_request(["text"])
    assert request["dimensions"] == 1024
    assert request["options"] == {"num_ctx": 512}
    assert request["keep_alive"] == "1h0m0s"


def test_local_embedding_factory_uses_shared_batch_pooler_by_default(monkeypatch):
    class RecordingPooler:
        def __init__(self):
            self.model = None
            self.texts = None

        def batch_embed_with_pool(self, model, texts, *, cancellation_event=None):
            self.model = model
            self.texts = list(texts)
            return [[float(index)] for index, _ in enumerate(texts)]

    pooler = RecordingPooler()
    monkeypatch.setattr(
        embedding_runtime, "default_batch_embedder", lambda: pooler
    )
    embedder = create_local_ollama_embedder(
        EmbeddingConfig(source="local", model_name="bge-m3"),
        service=OllamaService(base_url="http://localhost:11434", optional=True),
    )

    assert embedder.batch_embed_with_pool(["first", "second"]) == [
        [0.0],
        [1.0],
    ]
    assert pooler.model is embedder
    assert pooler.texts == ["first", "second"]


def test_local_factory_preserves_ollama_model_context_default():
    embedder = create_local_ollama_embedder(
        EmbeddingConfig(source="local"),
        service=OllamaService(base_url="http://localhost:11434", optional=True),
    )

    request = embedder.build_embedding_request(["text"])
    assert request["model"] == "nomic-embed-text"
    assert request["options"] == {}
    assert request["truncate"] is True


def test_remote_source_uses_go_compatibility_path_until_migrated():
    with pytest.raises(
        UnsupportedPythonEmbeddingSource,
        match="keep this source on the Go compatibility path",
    ):
        create_local_ollama_embedder(
            EmbeddingConfig(source="remote"),
            service=OllamaService(base_url="http://localhost:11434", optional=True),
        )


def test_unknown_source_matches_go_factory_error():
    with pytest.raises(ValueError, match="unsupported embedder source: custom"):
        create_local_ollama_embedder(
            EmbeddingConfig(source="custom"),
            service=OllamaService(base_url="http://localhost:11434", optional=True),
        )
