from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.transport.parser_engines import (
    ParserEnginePrincipal,
    create_parser_engine_router,
)


class Service:
    def __init__(self):
        self.calls = []

    def list_parser_engines(self, tenant_id):
        self.calls.append(("list", tenant_id))
        return {"code": 0, "msg": "success", "data": []}

    def check_parser_engines(self, tenant_id, config):
        self.calls.append(("check", tenant_id, config))
        return {"code": 0, "msg": "success", "data": []}


def _client(principal):
    app = FastAPI()
    service = Service()
    app.include_router(
        create_parser_engine_router(
            service, principal_dependency=lambda: principal
        ),
        prefix="/system",
    )
    return TestClient(app), service


def test_get_uses_authenticated_tenant_identity():
    client, service = _client(ParserEnginePrincipal(tenant_id=41, is_admin=False))
    response = client.get("/system/parser-engines")
    assert response.status_code == 200
    assert response.json() == {"code": 0, "msg": "success", "data": []}
    assert service.calls == [("list", 41)]


def test_check_requires_admin_before_parsing_body():
    client, service = _client(ParserEnginePrincipal(tenant_id=8, is_admin=False))
    response = client.post(
        "/system/parser-engines/check",
        content="not-json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 403
    assert response.json() == {"code": 1, "msg": "admin access required"}
    assert service.calls == []


def test_check_malformed_body_uses_go_error_envelope():
    client, service = _client(ParserEnginePrincipal(tenant_id=8, is_admin=True))
    response = client.post(
        "/system/parser-engines/check",
        content="{broken",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json() == {"code": 1, "msg": "请求体格式错误"}
    assert service.calls == []


def test_check_parses_config_and_passes_authenticated_tenant():
    client, service = _client(ParserEnginePrincipal(tenant_id=8, is_admin=True))
    response = client.post(
        "/system/parser-engines/check",
        json={"mineru_api_key": "***", "future_field": "ignored"},
    )
    assert response.status_code == 200
    assert service.calls[0][0:2] == ("check", 8)
    assert service.calls[0][2].mineru_api_key == "***"
