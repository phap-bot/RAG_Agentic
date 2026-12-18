import json

import pytest

from rag_agentic.models.http_transport import HTTPError
from rag_agentic.models import parser_engine_availability as probes


class Response:
    def __init__(self, status, body=""):
        self.status = status
        self._body = body.encode("utf-8")
        self.closed = False

    def read(self, _size=-1):
        return self._body

    def close(self):
        self.closed = True


class FakeHTTPClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        status, body = self.responses.pop(0)
        if status < 200 or status >= 300:
            raise HTTPError(status, body, {})
        return Response(status, body)


@pytest.fixture(autouse=True)
def allow_fake_test_hosts(monkeypatch):
    monkeypatch.setattr(probes, "validate_url_for_ssrf", lambda _url: None)


def test_ping_mineru_tasks_uses_authenticated_usage_route_and_close_response():
    client = FakeHTTPClient(
        (200, json.dumps({"status": "ok", "version": "4.1.4"})),
        (200, "{}"),
    )

    assert probes.ping_mineru(
        "https://mineru.example/", " api-key ", http_client=client
    ) == (True, "")
    assert [call[1] for call in client.calls] == [
        "https://mineru.example/v1/health",
        "https://mineru.example/v1/usage",
    ]
    assert client.calls[0][2]["headers"] == {"Authorization": "Bearer api-key"}
    assert all(call[2]["timeout"] == 5 for call in client.calls)


def test_ping_mineru_detects_tasks_from_advertised_formats():
    client = FakeHTTPClient(
        (200, json.dumps({
            "status": "ok",
            "version": "1.0.0",
            "features": {"task_output_formats": ["default", "markdown"]},
        })),
        (200, "{}"),
    )

    assert probes.ping_mineru("https://mineru.example", http_client=client) == (True, "")
    assert client.calls[-1][1].endswith("/v1/usage")


def test_ping_mineru_legacy_falls_back_to_docs_and_requires_success():
    client = FakeHTTPClient((404, "missing"), (200, "docs"))
    failed = FakeHTTPClient((404, "missing"), (503, "down"))

    assert probes.ping_mineru("https://mineru.example", http_client=client) == (True, "")
    assert client.calls[-1][1].endswith("/docs")
    assert probes.ping_mineru("https://mineru.example", http_client=failed) == (
        False,
        "MinerU 服务返回状态 503",
    )


def test_ping_mineru_auth_health_errors_are_not_misreported_as_legacy():
    missing_key = FakeHTTPClient((401, '{"error":{"message":"token required"}}'))
    invalid_key = FakeHTTPClient((401, '{"error":{"code":"bad_key","message":"denied"}}'))

    assert probes.ping_mineru(
        "https://mineru.example", http_client=missing_key
    ) == (
        False,
        "MinerU 服务不可用: MinerU service requires authentication, please configure API key",
    )
    assert probes.ping_mineru(
        "https://mineru.example", "wrong", http_client=invalid_key
    ) == (
        False,
        "MinerU 服务不可用: MinerU authentication failed (status 401): bad_key: denied",
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, (False, "MinerU Cloud API Key 无效")), (403, (False, "MinerU Cloud API Key 无效")),
     (400, (True, "")), (200, (True, ""))],
)
def test_ping_mineru_cloud_classifies_auth_responses(status, expected):
    client = FakeHTTPClient((status, "{}"))

    assert probes.ping_mineru_cloud("key", http_client=client) == expected
    method, url, request = client.calls[0]
    assert (method, url) == (
        "POST",
        probes.MINERU_CLOUD_BASE_URL + "/file-urls/batch",
    )
    assert request["headers"] == {
        "Authorization": "Bearer key",
        "Content-Type": "application/json",
    }
    assert request["body"] == b'{"files":[],"model_version":"pipeline"}'
    assert request["timeout"] == 10


def test_ping_paddleocr_vl_accepts_routed_4xx_but_rejects_server_errors():
    available = FakeHTTPClient((405, "method not allowed"))
    unavailable = FakeHTTPClient((503, "down"))

    assert probes.ping_paddleocr_vl(
        "https://paddle.example/", http_client=available
    ) == (True, "")
    assert available.calls[0][1] == "https://paddle.example/layout-parsing"
    assert probes.ping_paddleocr_vl(
        "https://paddle.example", http_client=unavailable
    ) == (False, "PaddleOCR-VL 服务返回状态 503")


def test_ping_paddleocr_vl_rejects_ssrf_before_connecting(monkeypatch):
    client = FakeHTTPClient()

    def reject(_url):
        raise ValueError("private address")

    monkeypatch.setattr(probes, "validate_url_for_ssrf", reject)
    assert probes.ping_paddleocr_vl("http://127.0.0.1", http_client=client) == (
        False,
        "PaddleOCR-VL 端点未通过 SSRF 校验: private address",
    )
    assert client.calls == []
