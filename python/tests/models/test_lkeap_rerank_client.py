from datetime import datetime, timezone
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.tencent_lkeap_rerank_client import (
    DEFAULT_MODEL,
    DEFAULT_REGION,
    LkeapRerankClient,
    TencentCloudTC3Auth,
)


def _client(base_url="https://lkeap.tencentcloudapi.com", model=DEFAULT_MODEL):
    auth = TencentCloudTC3Auth(
        secret_id="AKID-test",
        secret_key="secret-test",
        host=base_url.split("://", 1)[-1],
        region=DEFAULT_REGION,
    )
    endpoint = Endpoint(url=base_url, model=model, auth=auth)
    return LkeapRerankClient(endpoint, RerankSettings())


def test_lkeap_builds_tencent_action_request_shape():
    client = _client()

    assert client.build_request_body("q", ["a", "b"]) == {
        "Query": "q",
        "Docs": ["a", "b"],
        "Model": DEFAULT_MODEL,
    }
    assert client.url() == "https://lkeap.tencentcloudapi.com"
    assert client.retry.max_retries == 0


def test_lkeap_defaults_model_when_endpoint_model_is_empty():
    client = _client(model=" ")

    assert client.build_request_body("q", ["a"])["Model"] == DEFAULT_MODEL


def test_tc3_signature_matches_tencent_sdk_v3_canonical_request():
    auth = TencentCloudTC3Auth(
        secret_id="AKID-test",
        secret_key="secret-test",
        host="lkeap.tencentcloudapi.com",
        region="ap-guangzhou",
    )
    body = b'{"Query":"q","Docs":["a","b"],"Model":"lke-reranker-base"}'

    headers = auth.headers_for(
        body, now=datetime(2024, 5, 15, 12, 34, 56, tzinfo=timezone.utc)
    )

    assert headers["Authorization"] == (
        "TC3-HMAC-SHA256 Credential=AKID-test/2024-05-15/lkeap/tc3_request, "
        "SignedHeaders=content-type;host, "
        "Signature=0f00490429325455ba256b90bcfc9e08a55aa8ddfbbab7d8f4a5ec3bd05069f4"
    )


def test_lkeap_posts_tc3_signed_request_to_local_service(monkeypatch):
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
            self.wfile.write(b'{"Response":{"ScoreList":[0.8,0.2]}}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host = f"127.0.0.1:{server.server_port}"
    client = _client(f"http://{host}")
    try:
        results = client.rerank("q", ["first", "second"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert [(item.index, item.score, item.text) for item in results] == [
        (0, 0.8, "first"),
        (1, 0.2, "second"),
    ]
    assert received["path"] == "/"
    assert json.loads(received["body"]) == client.build_request_body("q", ["first", "second"])
    assert received["headers"]["X-TC-Action"] == "RunRerank"
    assert received["headers"]["X-TC-Version"] == "2024-05-22"
    assert received["headers"]["X-TC-Region"] == "ap-guangzhou"
    assert received["headers"]["X-TC-RequestClient"] == "SDK_GO_1.3.103"
    assert received["headers"]["X-TC-Language"] == "zh-CN"
    assert received["headers"]["Authorization"].startswith("TC3-HMAC-SHA256 Credential=AKID-test/")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "empty score list"),
        ({"Response": None}, "empty score list"),
        ({"Response": {}}, "empty score list"),
        ({"Response": {"ScoreList": [0.4]}}, "score count mismatch"),
        ({"Response": {"ScoreList": [0.4, None]}}, "score is missing for document 1"),
    ],
)
def test_lkeap_rejects_invalid_score_response(monkeypatch, payload, message):
    client = _client()
    monkeypatch.setattr(client.endpoint, "post_json_with_retry", lambda *_args, **_kwargs: payload)

    with pytest.raises(ValueError, match=message):
        client.rerank("q", ["a", "b"])
