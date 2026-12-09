import pytest

from rag_agentic.models.embedding_contracts import EmbeddingImage, EmbeddingsSettings
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.ark_embeddings_client import ArkEmbeddingsClient


def _client():
    return ArkEmbeddingsClient(
        Endpoint(
            url="https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal",
            model="doubao-embedding-vision-251215",
        ),
        EmbeddingsSettings(
            send_encoding_format=True,
            dimensions_field="dimensions",
            max_batch_size=1,
        ),
        dimensions=2048,
    )


def test_build_text_body_matches_ark_multimodal_schema():
    assert _client().build_request_body(["你好"], "document") == {
        "model": "doubao-embedding-vision-251215",
        "encoding_format": "float",
        "dimensions": 2048,
        "input": [{"type": "text", "text": "你好"}],
    }


def test_build_image_body_uses_image_url_data_uri():
    body = _client().build_image_request_body(
        [EmbeddingImage(b"png", "image/png")], "document"
    )

    assert body["input"] == [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,cG5n"},
        }
    ]


def test_ark_requires_one_fused_input_per_request():
    with pytest.raises(ValueError, match="one text per request"):
        _client().embed_batch(["a", "b"], "document")


def test_ark_decodes_single_object_and_surfaces_empty_vector(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"data": {"embedding": [1.25, -2]}},
    )

    assert client.embed_batch(["a"], "document") == [[1.25, -2.0]]

    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"data": {"embedding": []}},
    )
    with pytest.raises(ValueError, match="ark embedding returned no vector"):
        client.embed_batch(["a"], "document")


def test_ark_surfaces_error_object(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "error": {"code": "InvalidInput", "message": "bad input"}
        },
    )

    with pytest.raises(ValueError, match="ark embedding error InvalidInput: bad input"):
        client.embed_batch(["a"], "document")
