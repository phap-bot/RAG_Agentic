import pytest

from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.nim_rerank_client import NimRerankClient


def _client():
    return NimRerankClient(
        Endpoint(
            url="https://ai.api.nvidia.com/v1/retrieval/nvidia/reranking",
            model="nvidia/nv-rerankqa-mistral-4b-v3",
        ),
        RerankSettings(truncate="END"),
    )


def test_text_request_uses_query_and_passage_objects():
    assert _client().build_request_body("q", ["a", "b"]) == {
        "model": "nvidia/nv-rerankqa-mistral-4b-v3",
        "query": {"text": "q"},
        "passages": [{"text": "a"}, {"text": "b"}],
        "truncate": "END",
    }


def test_image_request_uses_image_data_url_without_empty_text():
    body = _client().build_image_request_body(
        "q", [EmbeddingImage(b"png", "image/png")]
    )

    assert body["passages"] == [{"image": "data:image/png;base64,cG5n"}]


def test_rerank_decodes_logits_and_validates_indexes(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "rankings": [
                {"index": 1, "logit": -1.25},
                {"index": 0, "logit": 0.5},
            ]
        },
    )

    assert [(item.index, item.score) for item in client.rerank("q", ["a", "b"])] == [
        (1, -1.25),
        (0, 0.5),
    ]


def test_rerank_rejects_missing_rankings_index_and_logit(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"rankings": [{"index": 0}]},
    )

    with pytest.raises(ValueError, match="missing index or logit"):
        client.rerank("q", ["a"])
