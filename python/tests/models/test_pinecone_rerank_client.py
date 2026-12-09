import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.pinecone_rerank_client import PineconeRerankClient


def _client(base_url="https://api.pinecone.io", settings=None):
    endpoint = Endpoint(
        base_url=base_url,
        model="bge-reranker-v2-m3",
        auth=lambda headers, _body: headers.update({"Api-Key": "test-key"}),
    )
    return PineconeRerankClient(endpoint, settings or RerankSettings())


def test_pinecone_request_matches_native_rerank_payload():
    client = _client(settings=RerankSettings(truncate="END"))

    assert client.url() == "https://api.pinecone.io/rerank"
    assert client.retry.max_retries == 0
    assert client.build_request_body("Apple", ["fruit", "company"]) == {
        "model": "bge-reranker-v2-m3",
        "query": "Apple",
        "documents": [{"text": "fruit"}, {"text": "company"}],
        "top_n": 2,
        "rank_fields": ["text"],
        "return_documents": False,
        "parameters": {"truncate": "END"},
    }


def test_pinecone_omits_parameters_without_truncation_and_merges_extra_body():
    client = _client(settings=RerankSettings(extra_body={"custom": True, "top_n": 99}))

    body = client.build_request_body("q", ["doc"])

    assert "parameters" not in body
    assert body["custom"] is True
    assert body["top_n"] == 1


def test_pinecone_sends_api_key_version_and_maps_ranked_indexes(monkeypatch):
    import rag_agentic.models.endpoint as endpoint_module
    import rag_agentic.models.http_transport as transport_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(transport_module.security, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(transport_module.security, "is_whitelisted", lambda _host: True)
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["headers"] = dict(self.headers.items())
            received["body"] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"data":[{"index":1,"score":0.9},{"index":0,"score":0.2}]}'
            )

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = _client(f"http://127.0.0.1:{server.server_port}")
    try:
        results = client.rerank("q", ["same", "same"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert [(item.index, item.score, item.text) for item in results] == [
        (1, 0.9, "same"),
        (0, 0.2, "same"),
    ]
    assert received["path"] == "/rerank"
    assert json.loads(received["body"]) == client.build_request_body("q", ["same", "same"])
    assert received["headers"]["Api-Key"] == "test-key"
    assert received["headers"]["X-Pinecone-Api-Version"] == "2026-07"
    assert received["headers"]["User-Agent"] == "WeKnora"


def test_pinecone_does_not_double_rerank_path_when_full_endpoint_is_set():
    assert _client("https://api.pinecone.io/rerank").url() == "https://api.pinecone.io/rerank"


@pytest.mark.parametrize(
    ("payload", "documents", "message"),
    [
        ({}, ["a"], "no data array"),
        ({"data": None}, ["a"], "no data array"),
        ({"data": []}, ["a"], "returned 0 scores"),
        ({"data": [{"index": 0}]}, ["a"], "missing index or score"),
        ({"data": [{"score": 0.5}]}, ["a"], "missing index or score"),
        ({"data": [{"index": -1, "score": 0.5}]}, ["a"], "out of range"),
        ({"data": [{"index": 2, "score": 0.5}]}, ["a"], "out of range"),
        (
            {"data": [{"index": 0, "score": 0.5}, {"index": 0, "score": 0.4}]},
            ["a", "b"],
            "duplicate index",
        ),
        ({"data": [{"index": True, "score": 0.5}]}, ["a"], "index"),
        ({"data": [{"index": 0, "score": True}]}, ["a"], "score"),
        ({"data": [{"index": 0, "score": math.nan}]}, ["a"], "finite"),
    ],
)
def test_pinecone_rejects_malformed_results(monkeypatch, payload, documents, message):
    client = _client()
    monkeypatch.setattr(client.endpoint, "post_json_with_retry", lambda *_args, **_kwargs: payload)

    with pytest.raises(ValueError, match=message):
        client.rerank("q", documents)


def test_pinecone_surfaces_vendor_http_error(monkeypatch):
    from rag_agentic.models.http_transport import HTTPError

    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            HTTPError(400, '{"error":"invalid model"}', {})
        ),
    )
    with pytest.raises(HTTPError, match="invalid model"):
        client.rerank("q", ["doc"])
