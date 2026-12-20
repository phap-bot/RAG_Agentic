import math
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest

from rag_agentic.models.rerank_runtime import (
    RerankConfig,
    create_remote_reranker,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.embedding_contracts import EmbeddingImage


def test_cohere_catalog_default_and_factory_build_authenticated_reranker(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    checked = []
    monkeypatch.setattr(
        rerank_runtime, "validate_url_for_ssrf", lambda url: checked.append(url)
    )
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(provider="cohere", model="rerank-v4.0-pro")
    )

    assert resolved.protocol == "cohere-rerank"
    assert resolved.base_url == "https://api.cohere.com/v2"
    assert resolved.settings.max_documents == 1000

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            api_key="secret",
            model_id="rerank-row",
        ),
        runtime=runtime,
    )

    assert reranker.get_model_name() == "rerank-v4.0-pro"
    assert reranker.get_model_id() == "rerank-row"
    assert checked == ["https://api.cohere.com/v2"]
    headers = {}
    reranker.inner.endpoint.auth(headers, b"")
    assert headers == {"Authorization": "Bearer secret"}


def test_rerank_factory_shares_transport_and_honors_resolved_timeouts(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    default = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            api_key="key",
        ),
        runtime=runtime,
    )
    configured = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            api_key="key",
            spec={"compat": {"request_timeout_seconds": 13}},
        ),
        runtime=runtime,
    )
    fallback = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            api_key="key",
            spec={"compat": {"request_timeout_seconds": 0}},
        ),
        runtime=runtime,
    )

    default_client = default.inner.endpoint.client
    configured_client = configured.inner.endpoint.client
    fallback_client = fallback.inner.endpoint.client
    assert default_client.config.timeout == 60
    assert configured_client.config.timeout == 13
    assert fallback_client.config.timeout == 60
    assert default_client.connection_pool is configured_client.connection_pool
    assert configured_client.connection_pool is fallback_client.connection_pool


def test_jina_rerank_uses_cohere_contract_and_requires_api_key(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(provider="jina", model="jina-reranker-v3", api_key="jina-secret")
    )

    assert resolved.provider == "jina"
    assert resolved.protocol == "cohere-rerank"
    assert resolved.base_url == "https://api.jina.ai/v1"
    assert resolved.cataloged
    assert resolved.settings.send_return_documents
    assert not resolved.accepts_images

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="jina",
            model_name="jina-reranker-v3",
            api_key="jina-secret",
        ),
        runtime=runtime,
    )
    client = reranker.inner
    request = client.endpoint.new_request(
        client.url(), client.build_request_body("question", ["one", "two"])
    )
    assert request.url == "https://api.jina.ai/v1/rerank"
    assert request.headers["Authorization"] == "Bearer jina-secret"
    assert request.body == (
        b'{"model":"jina-reranker-v3","query":"question",'
        b'"documents":["one","two"],"return_documents":true}'
    )

    detected = runtime.resolve_rerank(
        ModelRef(
            model="jina-reranker-v3",
            base_url="https://api.jina.ai/v1",
            api_key="jina-secret",
        )
    )
    assert detected.provider == "jina"

    with pytest.raises(ValueError, match="API key is required for Jina AI"):
        runtime.resolve_rerank(ModelRef(provider="jina", model="jina-reranker-v3"))


def test_jina_multimodal_rerank_sends_images_one_at_a_time(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="jina",
            model_name="jina-reranker-m0",
            api_key="jina-secret",
        ),
        runtime=ModelRuntime(),
    )
    assert reranker.accepts_images()
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        image = body["documents"][0]["image"]
        score = {
            "data:image/png;base64,b25l": 0.3,
            "data:image/png;base64,dHdv": 0.9,
            "data:image/png;base64,dGhyZWU=": 0.6,
        }[image]
        return {"results": [{"index": 0, "relevance_score": score}]}

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    images = [
        EmbeddingImage(b"one", "image/png"),
        EmbeddingImage(b"two", "image/png"),
        EmbeddingImage(b"three", "image/png"),
    ]
    results = reranker.rerank_images("which image?", images)

    assert len(requests) == 3
    request_images = {body["documents"][0]["image"] for _, body in requests}
    assert request_images == {image.data_uri() for image in images}
    for _, body in requests:
        assert set(body) == {"model", "query", "documents", "return_documents"}
        assert body["model"] == "jina-reranker-m0"
        assert body["query"] == "which image?"
        assert body["return_documents"] is False
        assert len(body["documents"]) == 1
    assert [result.index for result in results] == [1, 2, 0]


def test_protocol_reranker_runs_image_batches_concurrently_and_matches_go_results():
    from rag_agentic.models.rerank_contracts import (
        ProtocolRerankResult,
        RerankSettings,
    )
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    active = 0
    maximum_active = 0
    active_lock = Lock()
    two_started = Event()
    release_batches = Event()

    class ImageClient:
        def accepts_images(self):
            return True

        def rerank_images(self, _query, images, *, cancellation_event=None):
            nonlocal active, maximum_active
            with active_lock:
                active += 1
                maximum_active = max(maximum_active, active)
                if active == 2:
                    two_started.set()
            try:
                assert release_batches.wait(timeout=2)
                image_index = int(images[0].data.decode())
                return [
                    ProtocolRerankResult(
                        index=0, score=0.1 * (image_index + 1), text="discard this"
                    )
                ]
            finally:
                with active_lock:
                    active -= 1

    reranker = ProtocolReranker(
        ImageClient(),
        RerankSettings(
            max_query_chars=1,
            max_concurrency=2,
            max_image_batch_size=1,
            max_image_bytes=4,
            image_mime_types=["image/png"],
        ),
        model_name="vision",
        model_id="vision-row",
        model_accepts_images=True,
    )
    images = [EmbeddingImage(str(index).encode(), "image/png") for index in range(3)]
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(reranker.rerank_images, "long query", images)
        assert two_started.wait(timeout=2), "image batches were not concurrent"
        release_batches.set()
        results = future.result(timeout=2)

    assert maximum_active == 2
    assert [result.index for result in results] == [2, 1, 0]
    assert all(result.document.text == "" for result in results)


def test_protocol_reranker_uses_go_fallbacks_for_nonpositive_batch_settings():
    from rag_agentic.models.rerank_contracts import (
        ProtocolRerankResult,
        RerankSettings,
    )
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    class RecordingClient:
        def __init__(self):
            self.text_batches = []
            self.image_batches = []

        def rerank(self, _query, documents, *, cancellation_event=None):
            self.text_batches.append(list(documents))
            return [
                ProtocolRerankResult(index=index, score=float(index))
                for index, _document in enumerate(documents)
            ]

        def accepts_images(self):
            return True

        def rerank_images(self, _query, images, *, cancellation_event=None):
            self.image_batches.append(list(images))
            return [ProtocolRerankResult(index=0, score=0.5)]

    client = RecordingClient()
    reranker = ProtocolReranker(
        client,
        RerankSettings(
            max_documents=1,
            max_concurrency=-1,
            max_image_batch_size=-1,
        ),
        model_name="reranker",
        model_id="reranker-id",
        model_accepts_images=True,
    )

    text_results = reranker.rerank("q", ["first", "second"])
    image_results = reranker.rerank_images(
        "q",
        [
            EmbeddingImage(b"one", "image/png"),
            EmbeddingImage(b"two", "image/png"),
        ],
    )

    assert client.text_batches == [["first"], ["second"]]
    assert [result.index for result in text_results] == [0, 1]
    assert [len(batch) for batch in client.image_batches] == [1, 1]
    assert [result.index for result in image_results] == [0, 1]


def test_protocol_reranker_cancels_inflight_image_batch_after_sibling_failure():
    from threading import Barrier

    from rag_agentic.models.rerank_contracts import RerankSettings
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    siblings_started = Barrier(2)
    slow_batch_cancelled = Event()

    class ImageClient:
        def accepts_images(self):
            return True

        def rerank_images(self, _query, images, *, cancellation_event=None):
            siblings_started.wait(timeout=2)
            if images[0].data == b"fail":
                raise ConnectionError("image batch failed")
            if cancellation_event.wait(timeout=2):
                slow_batch_cancelled.set()
            return []

    reranker = ProtocolReranker(
        ImageClient(),
        RerankSettings(max_concurrency=2, max_image_batch_size=1),
        model_name="vision",
        model_id="vision-row",
        model_accepts_images=True,
    )
    with pytest.raises(ConnectionError, match="image batch failed"):
        reranker.rerank_images(
            "q",
            [EmbeddingImage(b"fail", "image/png"), EmbeddingImage(b"slow", "image/png")],
        )
    assert slow_batch_cancelled.is_set()


def test_openrouter_rerank_uses_cohere_wire_and_gateway_endpoint(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    checked = []
    monkeypatch.setattr(
        rerank_runtime, "validate_url_for_ssrf", lambda url: checked.append(url)
    )
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="openrouter",
            model="cohere/rerank-v3.5",
            api_key="openrouter-secret",
        )
    )

    assert resolved.provider == "openrouter"
    assert resolved.protocol == "cohere-rerank"
    assert resolved.base_url == "https://openrouter.ai/api/v1"
    assert resolved.cataloged
    assert resolved.settings.max_documents == 0

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="openrouter",
            model_name="cohere/rerank-v3.5",
            api_key="openrouter-secret",
        ),
        runtime=runtime,
    )
    client = reranker.inner
    body = client.build_request_body("question", ["one", "two"])
    request = client.endpoint.new_request(client.url(), body)

    assert client.url() == "https://openrouter.ai/api/v1/rerank"
    assert request.headers["Authorization"] == "Bearer openrouter-secret"
    assert request.body == (
        b'{"model":"cohere/rerank-v3.5","query":"question",'
        b'"documents":["one","two"]}'
    )
    assert checked == ["https://openrouter.ai/api/v1"]

    detected = runtime.resolve_rerank(
        ModelRef(
            model="cohere/rerank-v3.5",
            base_url="https://openrouter.ai/api/v1",
            api_key="openrouter-secret",
        )
    )
    assert detected.provider == "openrouter"


def test_novita_rerank_uses_cohere_wire_and_openai_v1_gateway(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    checked = []
    monkeypatch.setattr(
        rerank_runtime, "validate_url_for_ssrf", lambda url: checked.append(url)
    )
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="novita",
            model="baai/bge-reranker-v2-m3",
            api_key="novita-secret",
        )
    )

    assert resolved.provider == "novita"
    assert resolved.protocol == "cohere-rerank"
    assert resolved.base_url == "https://api.novita.ai/openai/v1"
    assert not resolved.cataloged
    assert resolved.settings.max_documents == 0

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="novita",
            model_name="baai/bge-reranker-v2-m3",
            api_key="novita-secret",
        ),
        runtime=runtime,
    )
    client = reranker.inner
    body = client.build_request_body("question", ["one", "two"])
    request = client.endpoint.new_request(client.url(), body)

    assert client.url() == "https://api.novita.ai/openai/v1/rerank"
    assert request.headers["Authorization"] == "Bearer novita-secret"
    assert request.body == (
        b'{"model":"baai/bge-reranker-v2-m3","query":"question",'
        b'"documents":["one","two"]}'
    )
    assert checked == ["https://api.novita.ai/openai/v1"]

    detected = runtime.resolve_rerank(
        ModelRef(
            model="baai/bge-reranker-v2-m3",
            base_url="https://api.novita.ai/openai/v1",
            api_key="novita-secret",
        )
    )
    assert detected.provider == "novita"


def test_reranker_splits_batches_and_returns_globally_ranked_results(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    config = RerankConfig(
        source="remote",
        provider="cohere",
        base_url="https://api.cohere.com/v2",
        model_name="rerank-v4.0-pro",
        spec={
            "compat": {
                "max_documents": 2,
                "max_document_chars": 4,
                "max_request_chars": 7,
                "max_concurrency": 2,
            }
        },
    )
    reranker = create_remote_reranker(config, runtime=runtime)
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "results": [
                {"index": i, "relevance_score": float(len(text))}
                for i, text in enumerate(body["documents"])
            ]
        }

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("q", ["a", "bbbb", "cc", "ddd"])

    assert [result.index for result in results] == [1, 3, 2, 0]
    assert [result.document.text for result in results] == ["bbbb", "ddd", "cc", "a"]
    assert [len(body["documents"]) for _, body in requests] == [2, 2]


@pytest.mark.parametrize(
    ("logit", "expected"),
    [
        (0.226318359375, 0.5563),
        (-1.171875, 0.2366),
        (-6.3125, 0.0018),
        (0.0, 0.5),
        (23.0, 1.0 / (1.0 + math.exp(-23.0))),
        (-23.0, math.exp(-23.0) / (1.0 + math.exp(-23.0))),
    ],
)
def test_rerank_logit_conversion_matches_go_values(logit, expected):
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    assert ProtocolReranker._normalize_score(logit, "logit") == pytest.approx(
        expected, abs=1e-4
    )


@pytest.mark.parametrize("scale", ["probability", ""])
def test_rerank_probability_scores_pass_through(scale):
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    for score in (0.0177, 0.9819, 0.9995, 0.9996):
        assert ProtocolReranker._normalize_score(score, scale) == score


def test_rerank_logit_conversion_handles_extreme_values():
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    for logit in (-1000.0, 1000.0):
        score = ProtocolReranker._normalize_score(logit, "logit")
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0


def test_rerank_equal_scores_keep_original_order_across_batches():
    from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings
    from rag_agentic.models.rerank_runtime import ProtocolReranker

    class EqualScoreClient:
        def rerank(self, _query, documents, *, cancellation_event=None):
            return [
                ProtocolRerankResult(index=index, score=0.5, text=document)
                for index, document in enumerate(documents)
            ]

    reranker = ProtocolReranker(
        EqualScoreClient(),
        RerankSettings(max_documents=1, max_concurrency=1),
        model_name="reranker",
        model_id="reranker-id",
    )

    results = reranker.rerank("q", ["first", "second", "third"])

    assert [result.index for result in results] == [0, 1, 2]
    assert [result.document.text for result in results] == ["first", "second", "third"]
    assert [result.relevance_score for result in results] == [0.5, 0.5, 0.5]


def test_reranker_rejects_empty_model_name():
    with pytest.raises(ValueError, match="model name is required"):
        create_remote_reranker(RerankConfig(source="remote", provider="cohere"))


def test_reranker_checks_query_and_document_character_budgets(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            spec={"compat": {"max_query_chars": 2, "max_document_chars": 3}},
        ),
        runtime=ModelRuntime(),
    )

    with pytest.raises(ValueError, match="query is 3 characters; the limit is 2"):
        reranker.rerank("长查询", ["doc"])
    with pytest.raises(ValueError, match="document at index 0 is 5 characters"):
        reranker.rerank("q", ["长文档四字"])


def test_qianfan_rerank_uses_cohere_contract_and_provider_limits():
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="qianfan",
            model="bce-reranker-base",
            api_key="qianfan-secret",
        )
    )

    assert resolved.provider == "qianfan"
    assert resolved.protocol == "cohere-rerank"
    assert resolved.cataloged
    assert resolved.base_url == "https://qianfan.baidubce.com/v2"
    assert resolved.endpoint.resolve("/rerank") == (
        "https://qianfan.baidubce.com/v2/rerank"
    )
    assert resolved.settings.max_documents == 64
    assert resolved.settings.max_query_chars == 1600
    assert resolved.settings.max_document_chars == 4096
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer qianfan-secret"
    detected = runtime.resolve_rerank(
        ModelRef(
            model="bce-reranker-base",
            base_url="https://qianfan.baidubce.com/v2",
            api_key="qianfan-secret",
        )
    )
    assert detected.provider == "qianfan"

    with pytest.raises(ValueError, match="API key is required for Baidu Qianfan"):
        runtime.resolve_rerank(ModelRef(provider="qianfan", model="bce-reranker-base"))


def test_aliyun_rerank_catalog_selects_dashscope_native_protocol(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(ModelRef(provider="aliyun", model="qwen3-rerank"))

    assert resolved.protocol == "dashscope-rerank"
    assert resolved.base_url.endswith("/api/v1/services/rerank/text-rerank/text-rerank")
    assert resolved.settings.max_documents == 500

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="aliyun",
            model_name="qwen3-rerank",
            api_key="secret",
        ),
        runtime=runtime,
    )
    assert reranker.inner.endpoint.url == resolved.base_url


def test_zhipu_rerank_uses_full_cohere_endpoint_and_vendor_limits(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(provider="zhipu", model="rerank", api_key="secret")
    )
    assert resolved.provider == "zhipu"
    assert resolved.protocol == "cohere-rerank"
    assert resolved.base_url == "https://open.bigmodel.cn/api/paas/v4/rerank"
    assert resolved.settings.max_documents == 128
    assert resolved.settings.max_query_chars == 4096
    assert resolved.settings.max_document_chars == 4096
    assert resolved.settings.send_return_documents
    detected = runtime.resolve_rerank(
        ModelRef(
            model="rerank",
            base_url="https://open.bigmodel.cn/api/paas/v4/rerank",
            api_key="secret",
        )
    )
    assert detected.provider == "zhipu"

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="zhipu",
            model_name="rerank",
            api_key="secret",
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "results": [
                {"index": index, "relevance_score": 0.8}
                for index in range(len(body["documents"]))
            ]
        }

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("query", [f"doc-{index}" for index in range(129)])

    assert [len(body["documents"]) for _, body in requests] == [128, 1]
    assert all(url == resolved.base_url for url, _ in requests)
    assert all(body["return_documents"] is True for _, body in requests)
    assert len(results) == 129
    assert [result.index for result in results] == list(range(129))
    with pytest.raises(ValueError, match="query is 4097 characters; the limit is 4096"):
        reranker.rerank("q" * 4097, ["doc"])
    with pytest.raises(
        ValueError,
        match="document at index 0 is 4097 characters; the per-document limit is 4096",
    ):
        reranker.rerank("q", ["d" * 4097])
    headers = {}
    reranker.inner.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    with pytest.raises(ValueError, match="API key is required for Zhipu BigModel"):
        runtime.resolve_rerank(ModelRef(provider="zhipu", model="rerank"))


def test_siliconflow_rerank_uses_cohere_shape_without_undocumented_limits(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="siliconflow",
            model="BAAI/bge-reranker-v2-m3",
            api_key="secret",
        )
    )
    assert resolved.protocol == "cohere-rerank"
    assert resolved.base_url == "https://api.siliconflow.cn/v1"
    assert resolved.settings.max_documents == 0
    assert not resolved.settings.send_return_documents

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="siliconflow",
            model_name="BAAI/bge-reranker-v2-m3",
            api_key="secret",
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"results": [{"index": 0, "relevance_score": 0.75}]}

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("query", ["document"])
    assert results[0].index == 0
    assert results[0].relevance_score == 0.75
    assert requests == [
        (
            "https://api.siliconflow.cn/v1/rerank",
            {
                "model": "BAAI/bge-reranker-v2-m3",
                "query": "query",
                "documents": ["document"],
            },
        )
    ]
    headers = {}
    reranker.inner.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    with pytest.raises(ValueError, match="API key is required for SiliconFlow"):
        runtime.resolve_rerank(
            ModelRef(provider="siliconflow", model="BAAI/bge-reranker-v2-m3")
        )


def test_nim_rerank_logits_are_normalized_after_global_sort(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(provider="nvidia", model="nvidia/nv-rerankqa-mistral-4b-v3")
    )
    assert resolved.protocol == "nim-rerank"
    assert resolved.settings.score_scale == "logit"
    assert resolved.settings.truncate == "END"
    assert resolved.settings.max_documents == 512

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="nvidia",
            model_name="nvidia/nv-rerankqa-mistral-4b-v3",
            api_key="secret",
            spec={"compat": {"max_documents": 2}},
        ),
        runtime=runtime,
    )
    assert not reranker.accepts_images()
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        logits = [0.0, 2.0] if len(body["passages"]) == 2 else [-2.0]
        return {
            "rankings": [{"index": i, "logit": val} for i, val in enumerate(logits)]
        }

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("q", ["first", "second", "third"])

    assert [result.index for result in results] == [1, 0, 2]
    assert [result.relevance_score for result in results] == pytest.approx(
        [1 / (1 + math.exp(-2)), 0.5, 1 / (1 + math.exp(2))]
    )
    assert [len(body["passages"]) for _, body in requests] == [2, 1]


def test_gpustack_rerank_sends_truncation_budget_and_normalizes_logits(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="gpustack",
            model="bge-reranker-v2-m3",
            base_url="https://gpustack.example/v1",
            api_key="gpustack-secret",
            extra={"truncate_prompt_tokens": "256"},
        )
    )
    assert resolved.protocol == "cohere-rerank"
    assert resolved.settings.score_scale == "logit"
    assert resolved.settings.accepts_truncate_prompt_tokens
    assert resolved.settings.truncate_prompt_tokens == 256
    detected = runtime.resolve_rerank(
        ModelRef(
            model="bge-reranker-v2-m3",
            base_url="https://my-gpustack.example/v1",
            api_key="gpustack-secret",
            extra={"score_scale": "probability"},
        )
    )
    assert detected.provider == "gpustack"
    assert detected.settings.score_scale == "probability"

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="gpustack",
            model_name="bge-reranker-v2-m3",
            base_url="https://gpustack.example/v1",
            api_key="gpustack-secret",
            extra_config={"truncate_prompt_tokens": "256"},
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "results": [
                {"index": 0, "relevance_score": 0.0},
                {"index": 1, "relevance_score": 2.0},
            ]
        }

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("query", ["first", "second"])

    assert [result.index for result in results] == [1, 0]
    assert [result.relevance_score for result in results] == pytest.approx(
        [1 / (1 + math.exp(-2)), 0.5]
    )
    assert requests == [
        (
            "https://gpustack.example/v1/rerank",
            {
                "model": "bge-reranker-v2-m3",
                "query": "query",
                "documents": ["first", "second"],
                "truncate_prompt_tokens": 256,
            },
        )
    ]
    headers = {}
    reranker.inner.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer gpustack-secret"


def test_gpustack_rerank_uses_go_default_url_and_requires_api_key():
    runtime = ModelRuntime()
    defaulted = runtime.resolve_rerank(
        ModelRef(provider="gpustack", model="bge-reranker-v2-m3", api_key="k")
    )
    assert defaulted.base_url == "http://your_gpustack_server_url/v1"
    with pytest.raises(ValueError, match="API key is required for GPUStack provider"):
        runtime.resolve_rerank(
            ModelRef(
                provider="gpustack",
                model="bge-reranker-v2-m3",
                base_url="https://gpustack.example/v1",
            )
        )


def test_weknora_cloud_rerank_uses_signed_cohere_path_and_app_credentials(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="weknoracloud",
            model="rerank",
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )
    assert resolved.protocol == "cohere-rerank"
    assert resolved.settings.path == "/api/v1/rerank"
    assert resolved.settings.request_timeout_seconds == 60
    assert resolved.endpoint.resolve(resolved.settings.path) == (
        "https://weknora.weixin.qq.com/api/v1/rerank"
    )

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="weknoracloud",
            model_name="rerank",
            app_id="tenant-app",
            app_secret="tenant-secret",
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"results": [{"index": 0, "relevance_score": 0.75}]}

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("question", ["document"])
    assert results[0].relevance_score == pytest.approx(0.75)
    assert requests == [
        (
            "https://weknora.weixin.qq.com/api/v1/rerank",
            {"model": "rerank", "query": "question", "documents": ["document"]},
        )
    ]
    headers = {}
    reranker.inner.endpoint.auth(headers, b'{"model":"rerank"}')
    assert headers["X-APPID"] == "tenant-app"
    assert headers["X-API-Key"] == "tenant-secret"

    detected = runtime.resolve_rerank(
        ModelRef(
            model="rerank",
            base_url="https://weknora.weixin.qq.com",
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )
    assert detected.provider == "weknoracloud"

    with pytest.raises(ValueError, match="AppID is required"):
        runtime.resolve_rerank(
            ModelRef(provider="weknoracloud", model="rerank", app_secret="secret")
        )
    with pytest.raises(ValueError, match="AppSecret is required"):
        runtime.resolve_rerank(
            ModelRef(provider="weknoracloud", model="rerank", app_id="app")
        )


def test_litellm_rerank_uses_proxy_root_cohere_wire_and_score_scale(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="litellm",
            model="cohere/rerank-v3.5",
            base_url="https://llm-proxy.example",
            api_key="proxy-secret",
            extra={"score_scale": "logit"},
        )
    )
    assert resolved.protocol == "cohere-rerank"
    assert resolved.settings.path == "/rerank"
    assert resolved.settings.score_scale == "logit"
    assert not resolved.settings.accepts_truncate_prompt_tokens
    assert resolved.endpoint.resolve(resolved.settings.path) == (
        "https://llm-proxy.example/rerank"
    )

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="litellm",
            base_url="https://llm-proxy.example",
            model_name="cohere/rerank-v3.5",
            api_key="proxy-secret",
            extra_config={"score_scale": "logit"},
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {"results": [{"index": 0, "relevance_score": 0.0}]}

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("question", ["document"])
    assert results[0].relevance_score == pytest.approx(0.5)
    assert requests == [
        (
            "https://llm-proxy.example/rerank",
            {
                "model": "cohere/rerank-v3.5",
                "query": "question",
                "documents": ["document"],
            },
        )
    ]
    headers = {}
    reranker.inner.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer proxy-secret"

    detected = runtime.resolve_rerank(
        ModelRef(
            model="custom-rerank",
            base_url="https://litellm.internal",
            api_key="proxy-secret",
        )
    )
    assert detected.provider == "litellm"

    defaulted = runtime.resolve_rerank(
        ModelRef(provider="litellm", model="rerank", api_key="k")
    )
    assert defaulted.base_url == "http://your_litellm_proxy"
    with pytest.raises(ValueError, match="API key is required for LiteLLM"):
        runtime.resolve_rerank(
            ModelRef(
                provider="litellm",
                model="rerank",
                base_url="https://llm-proxy.example",
            )
        )
    with pytest.raises(ValueError, match="does not implement it"):
        runtime.resolve_rerank(
            ModelRef(
                provider="litellm",
                model="rerank",
                base_url="https://llm-proxy.example",
                api_key="key",
                extra={"truncate_prompt_tokens": "256"},
            )
        )


def test_nim_vl_rerank_checks_catalog_image_capability_and_batches(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="nvidia",
            model_name="nvidia/llama-nemotron-rerank-vl-1b-v2",
            api_key="secret",
        ),
        runtime=ModelRuntime(),
    )
    assert reranker.accepts_images()
    requests = []

    def send(url, body, **_kwargs):
        requests.append((url, body))
        return {
            "rankings": [
                {"index": index, "logit": 1.0}
                for index, _ in enumerate(body["passages"])
            ]
        }

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    images = [EmbeddingImage(b"x", "image/png") for _ in range(513)]

    results = reranker.rerank_images("q", images)

    assert len(results) == 513
    assert sorted(len(body["passages"]) for _, body in requests) == [1, 512]
    assert requests[0][1]["passages"][0] == {"image": "data:image/png;base64,eA=="}


def test_tei_catalog_selects_native_protocol_and_omits_model_from_request(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider="huggingface_tei",
            model="BAAI/bge-reranker-large",
            base_url="http://tei.internal:8080",
        )
    )
    assert resolved.protocol == "tei-rerank"
    assert resolved.settings.max_documents == 32

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="huggingface_tei",
            model_name="BAAI/bge-reranker-large",
            base_url="http://tei.internal:8080",
            model_id="tei-row",
        ),
        runtime=runtime,
    )
    requests = []

    def send(url, body, **kwargs):
        requests.append((url, body, kwargs))
        return [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    results = reranker.rerank("q", ["a", "b"])

    assert [result.index for result in results] == [1, 0]
    assert requests[0][0] == "http://tei.internal:8080/rerank"
    assert "model" not in requests[0][1]
    assert requests[0][1]["raw_scores"] is False
    assert requests[0][2]["allow_array_response"] is True


def test_volcengine_catalog_selects_signed_knowledge_rerank(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(provider="volcengine", model="doubao-seed-rerank")
    )

    assert resolved.protocol == "volcengine-knowledge-rerank"
    assert resolved.base_url == (
        "https://api-knowledgebase.mlp.cn-beijing.volces.com"
    )
    assert resolved.settings.max_documents == 200
    assert resolved.settings.max_concurrency == 4
    assert resolved.settings.request_timeout_seconds == 60

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="volcengine",
            model_name="doubao-seed-rerank",
            api_key="AKLT-test",
            app_secret="secret-test",
            extra_config={"region": "us-east-1", "instruction": "custom guidance"},
        ),
        runtime=runtime,
    )
    assert reranker.inner.endpoint.auth is not None
    assert reranker.inner.endpoint.auth.region == "us-east-1"
    assert reranker.inner.instruction == "custom guidance"
    assert reranker.inner.url().endswith("/api/knowledge/service/rerank")
    monkeypatch.setattr(
        reranker.inner.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {},
    )

    with pytest.raises(ValueError, match="datas list too large"):
        reranker.rerank("q", [f"doc-{index}" for index in range(51)])


def test_volcengine_factory_reads_secret_key_from_legacy_extra_config(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="volcengine",
            model_name="doubao-seed-rerank",
            api_key="AKLT-test",
            extra_config={"secret_key": "legacy-secret"},
        )
    )
    assert reranker.inner.endpoint.auth is not None


def test_volcengine_factory_requires_access_key_and_secret(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    with pytest.raises(ValueError, match="access key and secret key are required"):
        create_remote_reranker(
            RerankConfig(
                source="remote",
                provider="volcengine",
                model_name="doubao-seed-rerank",
                api_key="AKLT-test",
            )
        )


def test_lkeap_catalog_and_factory_use_tc3_rerank_protocol(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(ModelRef(provider="lkeap", model="lke-reranker-base"))

    assert resolved.protocol == "tencent-lkeap-rerank"
    assert resolved.base_url == "https://lkeap.tencentcloudapi.com"
    assert resolved.endpoint.url == resolved.base_url
    assert resolved.endpoint.auth is None
    assert resolved.settings.max_documents == 60
    assert resolved.settings.max_request_chars == 2000
    assert resolved.settings.max_concurrency == 1
    assert resolved.settings.request_timeout_seconds == 60

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="lkeap",
            model_name="lke-reranker-base",
            api_key="AKID-test",
            app_secret="secret-test",
            extra_config={"region": "ap-beijing"},
        ),
        runtime=runtime,
    )
    assert reranker.inner.endpoint.auth is not None
    assert reranker.inner.endpoint.auth.region == "ap-beijing"
    assert reranker.inner.endpoint.model == "lke-reranker-base"


def test_lkeap_factory_reads_legacy_secret_and_requires_credentials(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="lkeap",
            model_name="lke-reranker-base",
            api_key="AKID-test",
            extra_config={"secret_key": "legacy-secret"},
        )
    )
    assert reranker.inner.endpoint.auth is not None

    with pytest.raises(ValueError, match="secret_id and secret_key are required"):
        create_remote_reranker(
            RerankConfig(
                source="remote",
                provider="lkeap",
                model_name="lke-reranker-base",
                api_key="AKID-test",
            )
        )


def test_lkeap_url_detection_preserves_row_headers_for_tc3_endpoint():
    resolved = ModelRuntime().resolve_rerank(
        ModelRef(
            model="lke-reranker-base",
            base_url="https://lkeap.tencentcloudapi.com",
            custom_headers={"X-TC-Action": "WrongAction"},
        )
    )

    assert resolved.provider == "lkeap"
    assert resolved.protocol == "tencent-lkeap-rerank"
    assert resolved.endpoint.headers == {"X-TC-Action": "WrongAction"}


def test_pinecone_catalog_and_factory_use_native_api_key_rerank(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(provider="pinecone", model="bge-reranker-v2-m3", api_key="pinecone-key")
    )

    assert resolved.protocol == "pinecone-rerank"
    assert resolved.base_url == "https://api.pinecone.io"
    assert resolved.settings.max_documents == 100
    assert resolved.settings.truncate == "END"
    assert resolved.endpoint.auth is not None
    assert resolved.endpoint.headers["X-Pinecone-Api-Version"] == "2026-07"

    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="pinecone",
            model_name="bge-reranker-v2-m3",
            api_key="pinecone-key",
        ),
        runtime=runtime,
    )
    assert reranker.inner.endpoint.auth is not None
    headers = {}
    reranker.inner.endpoint.auth(headers, b"{}")
    assert headers["Api-Key"] == "pinecone-key"


def test_pinecone_static_headers_follow_provider_and_overlay_rules(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    row_runtime = ModelRuntime()
    row_override = row_runtime.resolve_rerank(
        ModelRef(
            provider="pinecone",
            model="bge-reranker-v2-m3",
            api_key="pinecone-key",
            custom_headers={"X-Pinecone-Api-Version": "row-version"},
        )
    )
    assert row_override.endpoint.headers["X-Pinecone-Api-Version"] == "row-version"

    overlay_runtime = ModelRuntime()
    overlay_runtime.apply_overlay(
        {
            "providers": {
                "pinecone": {"headers": {"X-Deployment": "deployment-secret"}}
            }
        }
    )
    same_origin = overlay_runtime.resolve_rerank(
        ModelRef(
            provider="pinecone",
            model="bge-reranker-v2-m3",
            api_key="pinecone-key",
        )
    ).endpoint
    assert same_origin.headers == {"X-Deployment": "deployment-secret"}
    same_origin_request = same_origin.new_request(
        same_origin.base_url + "/rerank", {}
    )
    assert same_origin_request.headers["X-Deployment"] == "deployment-secret"

    redirected = overlay_runtime.resolve_rerank(
        ModelRef(
            provider="pinecone",
            model="bge-reranker-v2-m3",
            base_url="https://proxy.example/v1",
            api_key="pinecone-key",
        )
    ).endpoint
    assert redirected.headers == {}


def test_pinecone_url_detection_selects_native_protocol(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    resolved = ModelRuntime().resolve_rerank(
        ModelRef(model="bge-reranker-v2-m3", base_url="https://api.pinecone.io")
    )

    assert resolved.provider == "pinecone"
    assert resolved.protocol == "pinecone-rerank"


def test_pinecone_catalog_limit_batches_101_documents(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="pinecone",
            model_name="bge-reranker-v2-m3",
            api_key="pinecone-key",
        )
    )
    sent = []

    def respond(_url, body, **_kwargs):
        sent.append(body)
        return {
            "data": [
                {"index": index, "score": 0.5}
                for index in reversed(range(body["top_n"]))
            ]
        }

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", respond)
    documents = [f"doc-{index}" for index in range(101)]

    results = reranker.rerank("q", documents)

    assert sorted(body["top_n"] for body in sent) == [1, 100]
    assert all(len(body["documents"]) == body["top_n"] for body in sent)
    assert {result.index for result in results} == set(range(101))
    assert all(result.document.text == documents[result.index] for result in results)


def test_rerank_caller_cancellation_reaches_active_protocol_request(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            api_key="key",
        )
    )
    caller_cancellation = Event()
    request_started = Event()

    def send(_url, _body, *, cancellation_event=None, **_kwargs):
        assert cancellation_event is not None
        request_started.set()
        assert cancellation_event.wait(timeout=2)
        raise RuntimeError("provider request canceled")

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)
    with ThreadPoolExecutor(max_workers=1) as caller:
        pending = caller.submit(
            reranker.rerank,
            "q",
            ["doc"],
            cancellation_event=caller_cancellation,
        )
        assert request_started.wait(timeout=2)
        caller_cancellation.set()
        with pytest.raises(RuntimeError, match="rerank canceled"):
            pending.result(timeout=2)


def test_rerank_failure_cancels_inflight_sibling_and_queued_batches(monkeypatch):
    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            spec={"compat": {"max_documents": 1, "max_concurrency": 2}},
        )
    )
    sibling_started = Event()
    sent = []

    def send(_url, body, *, cancellation_event=None, **_kwargs):
        document = body["documents"][0]
        sent.append(document)
        assert cancellation_event is not None
        if document == "fail":
            assert sibling_started.wait(timeout=2)
            raise ConnectionError("provider down")
        if document == "sibling":
            sibling_started.set()
            assert cancellation_event.wait(timeout=2)
            raise RuntimeError("sibling canceled")
        raise AssertionError(f"queued batch was sent: {document}")

    monkeypatch.setattr(reranker.inner.endpoint, "post_json_with_retry", send)

    with pytest.raises(ConnectionError, match="provider down"):
        reranker.rerank("q", ["fail", "sibling", "queued"])

    assert "queued" not in sent


def test_rerank_debug_factory_logs_results_and_errors_when_enabled(tmp_path, monkeypatch):
    import rag_agentic.models.chat_debug as chat_debug
    import rag_agentic.models.rerank_runtime as rerank_runtime
    from rag_agentic.models.llm_debug import LLMDebugLogger
    from rag_agentic.models.rerank_debug import RerankDebugClient

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    debug_logger = LLMDebugLogger(tmp_path)
    monkeypatch.setattr(
        chat_debug, "get_default_llm_debug_logger", lambda: debug_logger
    )
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            model_id="rerank-row",
            api_key="secret",
            spec={"compat": {"max_document_chars": 321}},
        )
    )

    assert isinstance(reranker, RerankDebugClient)
    assert reranker.get_model_id() == "rerank-row"
    assert reranker.max_passage_runes("q") == 321
    monkeypatch.setattr(
        reranker.inner.inner.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "results": [{"index": 0, "relevance_score": 0.75}]
        },
    )
    result = reranker.rerank("q🙂", ["doc\nline"])
    assert result[0].relevance_score == 0.75

    def fail(*_args, **_kwargs):
        raise ConnectionError("upstream unavailable")

    monkeypatch.setattr(reranker.inner.inner.endpoint, "post_json_with_retry", fail)
    with pytest.raises(ConnectionError, match="upstream unavailable"):
        reranker.rerank("q", ["failed doc"])

    contents = "\n".join(
        path.read_text(encoding="utf-8") for path in tmp_path.glob("*.log")
    )
    assert "================ Rerank ================" in contents
    assert "---------- Query ----------\nq🙂" in contents
    assert "[0] (len=8) doc\\nline" in contents
    assert "score=0.750000" in contents
    assert "upstream unavailable" in contents


def test_rerank_request_debug_log_bounds_and_compacts_previews(caplog, monkeypatch):
    import logging

    import rag_agentic.models.rerank_runtime as rerank_runtime

    monkeypatch.setattr(rerank_runtime, "validate_url_for_ssrf", lambda _url: None)
    reranker = create_remote_reranker(
        RerankConfig(
            source="remote",
            provider="cohere",
            model_name="rerank-v4.0-pro",
            api_key="secret",
        )
    )
    monkeypatch.setattr(
        reranker.inner.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"results": []},
    )

    with caplog.at_level(logging.DEBUG, logger="rag_agentic.models.rerank_runtime"):
        reranker.rerank("q " * 80, ["a  b", "x" * 130, "third", "private"])

    assert "endpoint=https://api.cohere.com/v2" in caplog.text
    assert "model=rerank-v4.0-pro" in caplog.text
    assert "query_runes=160" in caplog.text
    assert "documents=4" in caplog.text
    assert "a b" in caplog.text
    assert "...(truncated)" in caplog.text
    assert "private" not in caplog.text


def test_rerank_debug_client_redacts_image_payload_and_forwards_capabilities(tmp_path):
    from rag_agentic.models.embedding_contracts import ImageInputLimits
    from rag_agentic.models.llm_debug import LLMDebugLogger
    from rag_agentic.models.rerank_contracts import DocumentInfo, RankResult
    from rag_agentic.models.rerank_debug import RerankDebugClient

    class ImageReranker:
        def get_model_name(self):
            return "vision-reranker"

        def get_model_id(self):
            return "vision-row"

        def max_passage_runes(self, query):
            return 200 - len(query)

        def accepts_images(self):
            return True

        def image_limits(self):
            return ImageInputLimits(max_bytes=10, mime_types=("image/png",))

        def rerank_images(self, query, images, *, cancellation_event=None):
            return [RankResult(0, DocumentInfo("image result"), 0.9)]

    client = RerankDebugClient(ImageReranker(), LLMDebugLogger(tmp_path))
    image = EmbeddingImage(data=b"safe", mime_type="image/png")
    results = client.rerank_images("describe", [image])
    assert results[0].document.text == "image result"
    assert client.accepts_images()
    assert client.image_limits().max_bytes == 10
    assert client.max_passage_runes("query") == 195
    contents = "\n".join(
        path.read_text(encoding="utf-8") for path in tmp_path.glob("*.log")
    )
    assert "<image/png, 4 bytes>" in contents
    assert "safe" not in contents
    assert "image result" in contents


def test_rerank_debug_image_call_matches_go_zero_duration(tmp_path):
    from rag_agentic.models.llm_debug import LLMDebugLogger
    from rag_agentic.models.rerank_debug import RerankDebugClient

    class ImageReranker:
        def get_model_name(self):
            return "vision-reranker"

        def get_model_id(self):
            return "vision-row"

        def accepts_images(self):
            return True

        def rerank_images(self, _query, _images, *, cancellation_event=None):
            return []

    client = RerankDebugClient(ImageReranker(), LLMDebugLogger(tmp_path))
    client.rerank_images("describe", [EmbeddingImage(b"safe", "image/png")])

    contents = "\n".join(
        path.read_text(encoding="utf-8") for path in tmp_path.glob("*.log")
    )
    assert "Duration:" not in contents
