import pytest

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.dashscope_rerank_client import (
    DashScopeRerankClient,
)


def _client(
    url="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
):
    return DashScopeRerankClient(
        Endpoint(url=url, model="gte-rerank-v2"),
        RerankSettings(send_return_documents=True),
    )


def test_request_body_matches_native_dashscope_schema():
    assert _client().build_request_body("q", ["a", "b"]) == {
        "model": "gte-rerank-v2",
        "input": {"query": "q", "documents": ["a", "b"]},
        "parameters": {"return_documents": True, "top_n": 2},
    }


def test_top_n_always_requests_every_document():
    client = DashScopeRerankClient(
        Endpoint(url="https://example.test", model="m"), RerankSettings()
    )

    assert client.build_request_body("q", ["a", "b", "c"])["parameters"]["top_n"] == 3


def test_decode_results_and_dashscope_in_body_errors(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "output": {
                "results": [
                    {"index": 1, "relevance_score": 0.8, "document": {"text": "b"}},
                    {"index": 0, "relevance_score": 0.2, "document": {"text": "a"}},
                ]
            }
        },
    )

    assert [item.index for item in client.rerank("q", ["a", "b"])] == [1, 0]

    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"code": "InvalidParameter", "message": "too long"},
    )
    with pytest.raises(
        ValueError, match="DashScope rerank error InvalidParameter: too long"
    ):
        client.rerank("q", ["a"])


def test_null_string_and_document_fields_match_go_zero_values(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "code": None,
            "message": None,
            "output": {
                "results": [
                    {"index": 0, "relevance_score": 0.5, "document": None}
                ]
            },
        },
    )

    result = client.rerank("q", ["a"])[0]

    assert (result.index, result.score, result.text) == (0, 0.5, "")


def test_rejects_non_object_dashscope_document(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": 0.5, "document": ""}
                ]
            }
        },
    )

    with pytest.raises(ValueError, match="document must be an object"):
        client.rerank("q", ["a"])


def test_rejects_missing_and_duplicate_result_indices(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"output": {"results": [{"relevance_score": 0.8}]}},
    )
    with pytest.raises(ValueError, match="missing index or relevance_score"):
        client.rerank("q", ["a"])

    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": 0.8},
                    {"index": 0, "relevance_score": 0.2},
                ]
            }
        },
    )
    with pytest.raises(ValueError, match="duplicate index 0"):
        client.rerank("q", ["a"])
