import pytest

from rag_agentic.models.embedding_contracts import (
    EmbeddingImage,
    EmbeddingsSettings,
    EmbedInputType,
)
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.dashscope_embeddings_client import (
    DashScopeEmbeddingsClient,
)


def _client():
    return DashScopeEmbeddingsClient(
        Endpoint(
            url="https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
            "multimodal-embedding/multimodal-embedding",
            model="tongyi-embedding-vision-plus",
        ),
        EmbeddingsSettings(
            dimensions_field="dimension",
            max_image_bytes=4,
            max_image_batch_size=2,
        ),
        dimensions=1152,
    )


def test_build_request_body_matches_dashscope_native_schema():
    client = _client()

    assert client.build_request_body(["a", "b"], EmbedInputType.DOCUMENT) == {
        "model": "tongyi-embedding-vision-plus",
        "input": {"contents": [{"text": "a"}, {"text": "b"}]},
        "parameters": {"dimension": 1152},
    }


def test_build_request_body_omits_unrequested_dimension():
    client = DashScopeEmbeddingsClient(
        Endpoint(model="model"), EmbeddingsSettings(dimensions_field="dimension")
    )

    assert "parameters" not in client.build_request_body(["a"], "document")


def test_build_image_body_uses_data_uri():
    body = _client().build_image_request_body(
        [EmbeddingImage(b"png", "image/png")], EmbedInputType.DOCUMENT
    )

    assert body["input"]["contents"] == [{"image": "data:image/png;base64,cG5n"}]


def test_embed_decodes_and_places_vectors_by_index(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "output": {
                "embeddings": [
                    {"index": 1, "embedding": [2.0]},
                    {"index": 0, "embedding": [1.0]},
                ]
            }
        },
    )

    assert client.embed_batch(["a", "b"], EmbedInputType.DOCUMENT) == [
        [1.0],
        [2.0],
    ]


def test_embed_surfaces_dashscope_in_body_errors(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "code": "InvalidParameter",
            "message": "contents exceeds 20",
        },
    )

    with pytest.raises(ValueError, match="DashScope embedding error InvalidParameter"):
        client.embed_batch(["a"], EmbedInputType.DOCUMENT)
