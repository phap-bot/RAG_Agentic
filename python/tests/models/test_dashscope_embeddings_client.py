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


def test_embed_uses_settings_path_with_a_base_url(monkeypatch):
    client = DashScopeEmbeddingsClient(
        Endpoint(base_url="https://dashscope.example/root/", model="model"),
        EmbeddingsSettings(path="/custom/multimodal-embedding"),
    )
    requests = []
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda url, *_args, **_kwargs: (
            requests.append(url)
            or {"output": {"embeddings": [{"index": 0, "embedding": [1]}]}}
        ),
    )

    assert client.embed_batch(["text"], EmbedInputType.DOCUMENT) == [[1.0]]
    assert requests == ["https://dashscope.example/root/custom/multimodal-embedding"]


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


@pytest.mark.parametrize(
    ("texts", "response", "message"),
    [
        ([], {"output": ""}, "output must be an object"),
        ([], {"output": {"embeddings": ""}}, "embeddings must be an array"),
        (
            ["a"],
            {"output": {"embeddings": [{"index": 0, "type": 0, "embedding": [1]}]}},
            "embedding type must be a string",
        ),
        (
            ["a"],
            {"output": {"embeddings": [{"index": 1 << 63, "embedding": [1]}]}},
            "index must be an integer",
        ),
        (
            ["a"],
            {"output": {"embeddings": [{"index": 0, "embedding": ""}]}},
            "vector must be an array",
        ),
        ([], {"code": 0, "output": {"embeddings": []}}, "code must be a string"),
        (
            [],
            {"message": [], "output": {"embeddings": []}},
            "message must be a string",
        ),
    ],
)
def test_embed_rejects_malformed_falsey_and_out_of_range_fields(
    monkeypatch, texts, response, message
):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: response,
    )

    with pytest.raises(ValueError, match=message):
        client.embed_batch(texts, EmbedInputType.DOCUMENT)


def test_embed_matches_go_null_zero_values(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "code": None,
            "message": None,
            "output": {"embeddings": [{"index": None, "type": None, "embedding": [1]}]},
        },
    )

    assert client.embed_batch(["a"], EmbedInputType.DOCUMENT) == [[1.0]]
