from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.model_service import ModelNotFoundError
from rag_agentic.transport.model_debug import (
    ModelDebugPrincipal,
    create_model_debug_router,
)


class _Model:
    def __init__(self):
        self.lookups = []

    def get_model_by_id(self, tenant_id, model_id):
        self.lookups.append(("model", tenant_id, model_id))
        return {
            "id": model_id,
            "name": "chat-model",
            "type": "KnowledgeQA",
            "source": "remote",
            "status": "active",
            "parameters": {"provider": "openai", "api_key": "private"},
        }

    def get_chat_model(self, tenant_id, model_id):
        self.lookups.append(("chat", tenant_id, model_id))
        return _Chat()


class _Chat:
    def chat_stream(self, messages, options):
        return iter(())


class _MissingModel(_Model):
    def get_model_by_id(self, tenant_id, model_id):
        raise ModelNotFoundError()


def _app(principal, service=None, *, max_file_bytes=None):
    app = FastAPI()

    def current_principal():
        return principal

    app.include_router(
        create_model_debug_router(
            service or _Model(),
            principal_dependency=current_principal,
            max_file_bytes=max_file_bytes,
        ),
        prefix="/models",
    )
    return app


def test_debug_route_uses_authenticated_tenant_and_go_result_envelope():
    service = _Model()
    client = TestClient(_app(ModelDebugPrincipal(tenant_id=17, is_admin=True), service))

    response = client.post(
        "/models/m-1/debug",
        data={"input": "hello", "options": '{"temperature":0}'},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["ok"] is True
    assert body["data"]["request"]["model_id"] == "m-1"
    assert service.lookups == [("model", 17, "m-1"), ("chat", 17, "m-1")]


def test_debug_route_rejects_non_admin_before_reading_request():
    service = _Model()
    client = TestClient(_app(ModelDebugPrincipal(tenant_id=17, is_admin=False), service))

    response = client.post(
        "/models/m-1/debug",
        content=b"this is not multipart",
        headers={"content-type": "text/plain"},
    )

    assert response.status_code == 403
    assert response.json() == {
        "success": False,
        "error": {"code": 1002, "message": "admin access required", "details": None},
    }
    assert service.lookups == []


def test_debug_route_enforces_actual_body_limit_without_content_length():
    client = TestClient(
        _app(
            ModelDebugPrincipal(tenant_id=17, is_admin=True),
            max_file_bytes=8,
        )
    )
    boundary = "rag-agentic-test-boundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\n"
        + "x" * (1024 * 1024 + 1)
        + f"\r\n--{boundary}--\r\n"
    ).encode()
    response = client.post(
        "/models/m-1/debug",
        content=body,
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 400
    assert response.json() == {
        "success": False,
        "error": {
            "code": 1000,
            "message": "file cannot exceed 0 MB",
            "details": None,
        },
    }


def test_debug_route_maps_missing_model_to_go_not_found_envelope():
    client = TestClient(
        _app(
            ModelDebugPrincipal(tenant_id=17, is_admin=True),
            _MissingModel(),
        )
    )

    response = client.post("/models/missing/debug", data={"input": "hello"})

    assert response.status_code == 404
    assert response.json() == {
        "success": False,
        "error": {"code": 1003, "message": "Model not found", "details": None},
    }
