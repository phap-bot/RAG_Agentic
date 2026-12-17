import pytest
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from rag_agentic.models.embedding_contracts import (
    EmbeddingAPI,
    EmbeddingImage,
    EmbeddingsSettings,
    EmbedInputType,
)
from rag_agentic.models.endpoint import Endpoint, bearer_auth
from rag_agentic.models.protocols.openai_embeddings_client import (
    OpenAIEmbeddingsClient,
)
from rag_agentic.models.security import set_ssrf_whitelist_from_raw


def _client(settings=None, dimensions=0):
    endpoint = Endpoint(base_url="https://api.example/v1", model="embed-model")
    return OpenAIEmbeddingsClient(
        endpoint,
        settings or EmbeddingsSettings(),
        dimensions=dimensions,
    )


def test_build_text_body_includes_only_cataloged_optional_fields():
    client = _client(
        EmbeddingsSettings(
            api=EmbeddingAPI.OPENAI,
            send_encoding_format=True,
            dimensions_field="dimensions",
            input_type_field="task",
            input_type_values={"document": "search_document"},
            truncate_field="truncate",
            truncate_value="false",
            accepts_truncate_prompt_tokens=True,
            truncate_prompt_tokens=512,
            extra_body={"user": "catalog-user", "model": "override-must-not-win"},
        ),
        dimensions=768,
    )

    body = client.build_request_body(["text"], EmbedInputType.DOCUMENT)

    assert body == {
        "model": "embed-model",
        "input": ["text"],
        "encoding_format": "float",
        "dimensions": 768,
        "task": "search_document",
        "truncate": False,
        "truncate_prompt_tokens": 512,
        "user": "catalog-user",
    }


def test_embed_places_indexed_vectors_back_in_input_order(monkeypatch):
    client = _client()
    requests = []

    def post_json_with_retry(url, body, **kwargs):
        requests.append((url, body, kwargs))
        return {
            "data": [
                {"index": 1, "embedding": [2.0, 2.1]},
                {"index": 0, "embedding": [1.0, 1.1]},
            ]
        }

    monkeypatch.setattr(
        client.endpoint, "post_json_with_retry", post_json_with_retry, raising=False
    )

    vectors = client.embed_batch(["first", "second"], EmbedInputType.DOCUMENT)

    assert vectors[0] == pytest.approx([1.0, 1.1])
    assert vectors[1] == pytest.approx([2.0, 2.1])
    assert requests[0][0] == "https://api.example/v1/embeddings"
    assert requests[0][1] == {"model": "embed-model", "input": ["first", "second"]}
    assert requests[0][2]["label"] == "embedding"


def test_openai_embedding_client_runs_over_the_shared_authenticated_transport():
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured["path"] = self.path
            captured["authorization"] = self.headers.get("Authorization")
            captured["body"] = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"data":[{"index":1,"embedding":[2]},{"index":0,"embedding":[1]}]}'
            )

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    set_ssrf_whitelist_from_raw("127.0.0.1")
    try:
        endpoint = Endpoint(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="wire-model",
            auth=bearer_auth("sk-test"),
        )
        client = OpenAIEmbeddingsClient(
            endpoint,
            EmbeddingsSettings(send_encoding_format=True),
            retry=None,
        )

        assert client.embed_batch(["first", "second"], EmbedInputType.DOCUMENT) == [
            [1.0],
            [2.0],
        ]
        assert captured == {
            "path": "/v1/embeddings",
            "authorization": "Bearer sk-test",
            "body": {
                "model": "wire-model",
                "input": ["first", "second"],
                "encoding_format": "float",
            },
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [2]}],
            "returned twice",
        ),
        ([{"index": 0, "embedding": [1]}], "no embedding returned for input 1"),
        (
            [{"index": 0, "embedding": [1]}, {"index": 4, "embedding": [2]}],
            "out of range",
        ),
        ([{"index": 0, "embedding": []}], "no embedding returned for input 0"),
    ],
)
def test_embed_rejects_incomplete_or_invalid_indexed_responses(
    monkeypatch, data, message
):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"data": data},
        raising=False,
    )

    with pytest.raises(ValueError, match=message):
        client.embed_batch(
            ["one", "two"]
            if len(data) != 1 or message.startswith("no embedding returned for input 1")
            else ["one"],
            EmbedInputType.QUERY,
        )


def test_embed_preserves_positional_responses_without_indices(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"data": [{"embedding": [1]}, {"embedding": [2]}]},
        raising=False,
    )

    assert client.embed_batch(["one", "two"], EmbedInputType.QUERY) == [[1.0], [2.0]]


def test_embed_surfaces_provider_error_and_rejects_non_object_responses(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {"error": {"message": "bad model"}},
        raising=False,
    )
    with pytest.raises(ValueError, match="embedding API error: bad model"):
        client.embed_batch(["one"], EmbedInputType.DOCUMENT)

    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: [],
        raising=False,
    )
    with pytest.raises(ValueError, match="response must be an object"):
        client.embed_batch(["one"], EmbedInputType.DOCUMENT)


def test_message_mode_batches_conversations_when_supported(monkeypatch):
    client = _client(
        EmbeddingsSettings(
            text_as_messages=True, batch_messages=True, image_prompt="describe"
        )
    )
    requests = []
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda url, body, **kwargs: (
            requests.append((url, body))
            or {"data": [{"embedding": [1]}, {"embedding": [2]}]}
        ),
        raising=False,
    )

    client.embed_batch(["one", "two"], EmbedInputType.DOCUMENT)

    assert requests[0][1]["messages"] == [
        [{"role": "user", "content": [{"type": "text", "text": "one"}]}],
        [{"role": "user", "content": [{"type": "text", "text": "two"}]}],
    ]


def test_message_mode_without_batching_sends_one_conversation_per_call(monkeypatch):
    client = _client(EmbeddingsSettings(text_as_messages=True))
    requests = []

    def send(_url, body, **_kwargs):
        requests.append(body)
        return {"data": [{"embedding": [len(requests)]}]}

    monkeypatch.setattr(client.endpoint, "post_json_with_retry", send, raising=False)

    assert client.embed_batch(["one", "two"], EmbedInputType.DOCUMENT) == [[1.0], [2.0]]
    assert [request["messages"][0]["content"][0]["text"] for request in requests] == [
        "one",
        "two",
    ]


def test_image_bodies_follow_declared_object_or_message_shape():
    image = EmbeddingImage(b"png", "image/png")
    object_client = _client(EmbeddingsSettings(image_field="image"))
    assert object_client.build_image_request_body([image], EmbedInputType.DOCUMENT) == {
        "model": "embed-model",
        "input": [{"image": "data:image/png;base64,cG5n"}],
    }

    message_client = _client(
        EmbeddingsSettings(image_format="messages", image_prompt="find related text")
    )
    assert message_client.build_image_message_body(image, EmbedInputType.QUERY) == {
        "model": "embed-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,cG5n"},
                    },
                    {"type": "text", "text": "find related text"},
                ],
            }
        ],
    }


def test_unsupported_image_input_is_reported():
    client = _client()
    assert not client.accepts_images()
    with pytest.raises(ValueError, match="declares no image input"):
        client.embed_images(
            [EmbeddingImage(b"png", "image/png")], EmbedInputType.DOCUMENT
        )


def test_empty_image_batch_follows_go_transport_behavior(monkeypatch):
    object_client = _client(EmbeddingsSettings(image_field="image"))
    requests = []
    monkeypatch.setattr(
        object_client.endpoint,
        "post_json_with_retry",
        lambda url, body, **_kwargs: requests.append((url, body)) or {"data": []},
        raising=False,
    )

    assert object_client.embed_images([], EmbedInputType.DOCUMENT) == []
    assert requests == [
        (
            "https://api.example/v1/embeddings",
            {"model": "embed-model", "input": []},
        )
    ]

    message_client = _client(
        EmbeddingsSettings(image_format="messages", batch_messages=True)
    )
    monkeypatch.setattr(
        message_client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: pytest.fail(
            "Go's messages-format batch returns before making a request"
        ),
        raising=False,
    )
    assert message_client.embed_images([], EmbedInputType.DOCUMENT) == []


def test_zero_request_timeout_remains_unbounded_like_go_http_client():
    client = _client(EmbeddingsSettings(request_timeout_seconds=0))

    assert client.endpoint.client.config.timeout is None
