import pytest

from rag_agentic.models.embedding_contracts import EmbeddingImage, EmbeddingsSettings
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.google_embeddings_client import (
    GoogleEmbeddingsClient,
)


def _client(
    base_url="https://generativelanguage.googleapis.com/v1beta",
    model="gemini-embedding-001",
):
    return GoogleEmbeddingsClient(
        Endpoint(base_url=base_url, model=model),
        EmbeddingsSettings(
            input_type_field="taskType",
            input_type_values={
                "document": "RETRIEVAL_DOCUMENT",
                "query": "RETRIEVAL_QUERY",
            },
            dimensions_field="outputDimensionality",
        ),
        dimensions=768,
    )


def test_build_batch_body_uses_qualified_model_and_nested_config():
    body = _client().build_request_body(["a", "b"], "query")

    assert body == {
        "requests": [
            {
                "model": "models/gemini-embedding-001",
                "content": {"parts": [{"text": "a"}]},
                "embedContentConfig": {
                    "taskType": "RETRIEVAL_QUERY",
                    "outputDimensionality": 768,
                },
            },
            {
                "model": "models/gemini-embedding-001",
                "content": {"parts": [{"text": "b"}]},
                "embedContentConfig": {
                    "taskType": "RETRIEVAL_QUERY",
                    "outputDimensionality": 768,
                },
            },
        ]
    }


def test_embedding_two_omits_task_type_and_normalizes_openai_facade_path():
    client = _client(
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models/gemini-embedding-2",
    )
    client.settings.input_type_field = ""
    body = client.build_request_body(["a"], "document")

    config = body["requests"][0]["embedContentConfig"]
    assert config["outputDimensionality"] == 768
    assert "taskType" not in config
    assert client.url().endswith("/v1beta/models/gemini-embedding-2:batchEmbedContents")


def test_build_image_body_uses_inline_data():
    body = _client().build_image_request_body(
        [EmbeddingImage(b"png", "image/png")], "document"
    )

    assert body["requests"][0]["content"]["parts"] == [
        {"inlineData": {"mimeType": "image/png", "data": "cG5n"}}
    ]


def test_embed_requires_one_positional_vector_per_request(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"embeddings": [{"values": [1.0]}]},
    )

    with pytest.raises(ValueError, match="1 embeddings for 2 inputs"):
        client.embed_batch(["a", "b"], "document")


def test_embed_surfaces_google_error_message(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"error": {"message": "bad request"}},
    )

    with pytest.raises(ValueError, match="gemini embedding error: bad request"):
        client.embed_batch(["a"], "document")


@pytest.mark.parametrize(
    ("texts", "response", "message"),
    [
        ([], {"embeddings": ""}, "embeddings must be an array"),
        (["a"], {"embeddings": [{"values": ""}]}, "values must be an array"),
        (["a"], {"embeddings": [{"values": []}]}, "no embedding returned for input 0"),
    ],
)
def test_embed_rejects_malformed_or_empty_vectors(monkeypatch, texts, response, message):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: response,
    )

    with pytest.raises(ValueError, match=message):
        client.embed_batch(texts, "document")
