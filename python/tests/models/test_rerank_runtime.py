import pytest

from rag_agentic.models.rerank_runtime import (
    RerankConfig,
    create_remote_reranker,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime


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
