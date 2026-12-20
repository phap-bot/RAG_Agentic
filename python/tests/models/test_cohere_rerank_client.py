import pytest

from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.cohere_rerank_client import CohereRerankClient


def _client(base_url="https://api.cohere.com/v2"):
    return CohereRerankClient(
        Endpoint(base_url=base_url, model="rerank-v4.0-pro"),
        RerankSettings(max_documents=2),
    )


def test_request_body_has_only_declared_fields():
    assert _client().build_request_body("query", ["a", "b"]) == {
        "model": "rerank-v4.0-pro",
        "query": "query",
        "documents": ["a", "b"],
    }


def test_request_body_includes_explicit_optional_settings():
    client = CohereRerankClient(
        Endpoint(base_url="https://api.cohere.com/v2", model="rerank"),
        RerankSettings(
            send_top_n=True,
            send_return_documents=True,
            accepts_truncate_prompt_tokens=True,
            truncate_prompt_tokens=512,
            extra_body={"priority": "low", "model": "override-must-not-win"},
        ),
    )

    assert client.build_request_body("q", ["a", "b"]) == {
        "model": "rerank",
        "query": "q",
        "documents": ["a", "b"],
        "top_n": 2,
        "return_documents": True,
        "truncate_prompt_tokens": 512,
        "priority": "low",
    }


def test_image_rerank_uses_vendor_field_and_suppresses_document_echo(monkeypatch):
    client = CohereRerankClient(
        Endpoint(base_url="https://api.jina.ai/v1", model="jina-reranker-m0"),
        RerankSettings(send_return_documents=True, image_field="image"),
    )
    image = EmbeddingImage(b"image", "image/png")

    assert client.accepts_images()
    assert client.build_image_request_body("query", [image]) == {
        "model": "jina-reranker-m0",
        "query": "query",
        "documents": [{"image": image.data_uri()}],
        "return_documents": False,
    }

    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "results": [{"index": 0, "relevance_score": 0.75}]
        },
    )
    output = client.rerank_images("query", [image])
    assert [(result.index, result.score, result.text) for result in output] == [
        (0, 0.75, "")
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {
            "results": [
                {"index": 1, "relevance_score": 0.9, "document": "b"},
                {"index": 0, "relevance_score": 0.2, "document": {"text": "a"}},
            ]
        },
        [
            {"index": 0, "score": 0.2, "document": "a"},
            {"index": 1, "score": 0.9, "document": "b"},
        ],
    ],
)
def test_decodes_cohere_envelope_or_self_hosted_bare_array(monkeypatch, payload):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: payload,
    )

    output = client.rerank("q", ["a", "b"])

    assert [(item.index, item.score, item.text) for item in output] in (
        [(1, 0.9, "b"), (0, 0.2, "a")],
        [(0, 0.2, "a"), (1, 0.9, "b")],
    )


def test_decodes_null_document_as_empty_text_like_go(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "results": [{"index": 0, "relevance_score": 0.5, "document": None}]
        },
    )

    output = client.rerank("q", ["a"])

    assert [(item.index, item.score, item.text) for item in output] == [(0, 0.5, "")]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"results": [{"relevance_score": 0.3}]}, "missing index"),
        ({"results": [{"index": 2, "score": 0.3}]}, "out of range"),
        ({"results": [{"index": 0}]}, "missing relevance_score or score"),
        ({"items": []}, "expected a results array"),
    ],
)
def test_rejects_malformed_cohere_responses(monkeypatch, payload, message):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: payload,
    )

    with pytest.raises(ValueError, match=message):
        client.rerank("q", ["a"])
