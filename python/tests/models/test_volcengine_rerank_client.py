from datetime import datetime, timezone
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.volcengine_rerank_client import (
    DEFAULT_INSTRUCTION,
    VolcengineKnowledgeRerankClient,
    VolcengineKnowledgeIAMAuth,
)


def _client():
    endpoint = Endpoint(
        base_url="https://api-knowledgebase.mlp.cn-beijing.volces.com",
        model="doubao-seed-rerank",
        auth=VolcengineKnowledgeIAMAuth(
            access_key="AKLT-test",
            secret_key="secret-test",
            host="api-knowledgebase.mlp.cn-beijing.volces.com",
        ),
    )
    return VolcengineKnowledgeRerankClient(endpoint, RerankSettings())


def test_volcengine_request_matches_knowledge_service_shape():
    client = _client()

    assert client.url() == (
        "https://api-knowledgebase.mlp.cn-beijing.volces.com"
        "/api/knowledge/service/rerank"
    )
    assert client.build_request_body("q", ["a", "b"]) == {
        "datas": [
            {"query": "q", "content": "a"},
            {"query": "q", "content": "b"},
        ],
        "rerank_model": "doubao-seed-rerank",
        "rerank_instruction": DEFAULT_INSTRUCTION,
    }


def test_volcengine_iam_auth_signs_exact_body_without_exposing_secret(monkeypatch):
    import rag_agentic.models.endpoint as endpoint_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    client = _client()
    request = client.endpoint.new_request(
        client.url(), client.build_request_body("q", ["a"])
    )

    assert request.headers["Authorization"].startswith(
        "HMAC-SHA256 Credential=AKLT-test/"
    )
    assert "secret-test" not in request.headers["Authorization"]
    assert request.headers["X-Date"].endswith("Z")
    assert request.headers["X-Content-Sha256"]
    assert request.headers["Host"] == "api-knowledgebase.mlp.cn-beijing.volces.com"
    assert request.body == b'{"datas":[{"query":"q","content":"a"}],"rerank_model":"doubao-seed-rerank","rerank_instruction":"Whether the document answers the query or matches the content retrieval intent"}'


def test_volcengine_iam_signature_matches_go_v4_canonical_request():
    auth = VolcengineKnowledgeIAMAuth(
        access_key="AKLT-test",
        secret_key="secret-test",
        host="api-knowledgebase.mlp.cn-beijing.volces.com",
    )
    body = (
        b'{"datas":[{"query":"q","content":"a"}],'
        b'"rerank_model":"doubao-seed-rerank",'
        b'"rerank_instruction":"Whether the document answers the query '
        b'or matches the content retrieval intent"}'
    )

    headers = auth.headers_for(
        body, now=datetime(2026, 2, 3, 4, 5, 6, tzinfo=timezone.utc)
    )

    assert headers["Authorization"] == (
        "HMAC-SHA256 Credential=AKLT-test/20260203/cn-beijing/air/request, "
        "SignedHeaders=content-type;host;x-content-sha256;x-date, "
        "Signature=9678b56736e56701fe4fb2e2ee04cbbb75f692338bbfea30faad0b16b3b10c98"
    )


def test_volcengine_client_posts_signed_request_to_local_service(monkeypatch):
    import rag_agentic.models.endpoint as endpoint_module
    import rag_agentic.models.http_transport as transport_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(
        transport_module.security, "validate_url_for_ssrf", lambda _url: None
    )
    monkeypatch.setattr(
        transport_module.security, "is_whitelisted", lambda _host: True
    )
    received = {}
    attempts = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal attempts
            attempts += 1
            received["path"] = self.path
            received["headers"] = dict(self.headers.items())
            received["body"] = self.rfile.read(int(self.headers["Content-Length"]))
            if attempts == 1:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"temporarily unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"code":0,"message":"success","data":{"scores":[0.73]}}'
            )

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host = f"127.0.0.1:{server.server_port}"
    endpoint = Endpoint(
        base_url=f"http://{host}",
        model="doubao-seed-rerank",
        auth=VolcengineKnowledgeIAMAuth(
            access_key="AKLT-test", secret_key="secret-test", host=host
        ),
    )
    client = VolcengineKnowledgeRerankClient(endpoint, RerankSettings())
    try:
        results = client.rerank("q", ["doc"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert results[0].score == pytest.approx(0.73)
    assert attempts == 2
    assert received["path"] == "/api/knowledge/service/rerank"
    assert json.loads(received["body"]) == client.build_request_body("q", ["doc"])
    assert received["headers"]["User-Agent"] == "vikingdb-go-sdk-knowledge/0.0.11"
    assert received["headers"]["Authorization"].startswith(
        "HMAC-SHA256 Credential=AKLT-test/"
    )
    assert "secret-test" not in received["headers"]["Authorization"]
    assert received["headers"]["X-Content-Sha256"] == hashlib.sha256(
        received["body"]
    ).hexdigest()


def test_volcengine_scores_map_back_in_input_order(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: {
            "code": 0,
            "message": "success",
            "data": {"scores": [0.91, 0.27]},
        },
    )

    results = client.rerank("q", ["first", "second"])

    assert [(item.index, item.score, item.text) for item in results] == [
        (0, 0.91, "first"),
        (1, 0.27, "second"),
    ]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"code": 1000030, "message": "quota exceeded", "data": {}}, "quota exceeded"),
        ({"code": 0, "data": None}, "empty response"),
        ({"code": 0, "data": {"scores": [0.5]}}, "score count mismatch"),
        ({"code": 0, "data": {"scores": ["bad"]}}, "score"),
    ],
)
def test_volcengine_rejects_malformed_or_vendor_error_responses(
    monkeypatch, payload, message
):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: payload,
    )

    with pytest.raises(ValueError, match=message):
        client.rerank("q", ["first", "second"])


def test_volcengine_rejects_empty_document_batch():
    with pytest.raises(ValueError, match="datas list is empty"):
        _client().rerank("q", [])


def test_volcengine_sdk_rejects_batches_over_fifty_documents(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint, "post_json_with_retry", lambda *_args, **_kwargs: {}
    )
    with pytest.raises(ValueError, match="datas list too large"):
        client.rerank("q", [f"doc-{index}" for index in range(51)])
