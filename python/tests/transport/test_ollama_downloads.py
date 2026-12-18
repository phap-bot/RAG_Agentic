from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.ollama_download_service import OllamaDownloadService
from rag_agentic.transport.ollama_downloads import (
    OllamaDownloadPrincipal,
    create_ollama_download_router,
)


class Ollama:
    is_available = True

    def start_service(self):
        pass

    def get_version(self):
        return "0.5.0"

    def is_model_available(self, name):
        return name == "installed"

    def list_models_detailed(self):
        return []


def _client(*, admin=True):
    app = FastAPI()
    app.include_router(
        create_ollama_download_router(
            OllamaDownloadService(Ollama()),
            principal_dependency=lambda: OllamaDownloadPrincipal(is_admin=admin),
        ),
        prefix="/api/v1/initialization",
    )
    return TestClient(app)


def test_status_and_inventory_routes_match_go_response_shape():
    client = _client()
    status = client.get("/api/v1/initialization/ollama/status")
    assert status.status_code == 200
    assert status.json() == {
        "success": True,
        "data": {
            "available": True,
            "version": "0.5.0",
            "baseUrl": "http://host.docker.internal:11434",
        },
    }
    check = client.post("/api/v1/initialization/ollama/models/check", json={"models": ["installed", "missing"]})
    assert check.json() == {"success": True, "data": {"models": {"installed": True, "missing": False}}}
    assert client.get("/api/v1/initialization/ollama/models").json() == {"success": True, "data": {"models": []}}


def test_download_request_validation_and_missing_task_errors():
    client = _client()
    response = client.post("/api/v1/initialization/ollama/models/check", json={"models": "bad"})
    assert response.status_code == 400
    assert response.json()["success"] is False
    missing = client.get("/api/v1/initialization/ollama/download/progress/missing")
    assert missing.status_code == 404
    assert missing.json()["error"]["message"] == "下载任务不存在"


def test_download_existing_model_returns_completed_without_task():
    response = _client().post(
        "/api/v1/initialization/ollama/models/download", json={"modelName": "installed"}
    )
    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "message": "模型已存在",
        "data": {"modelName": "installed", "status": "completed", "progress": 100.0},
    }


def test_model_check_and_download_require_admin_but_status_allows_viewer():
    client = _client(admin=False)
    assert client.get("/api/v1/initialization/ollama/status").status_code == 200
    check = client.post("/api/v1/initialization/ollama/models/check", json={"models": []})
    download = client.post("/api/v1/initialization/ollama/models/download", json={"modelName": "model"})
    assert check.status_code == download.status_code == 403
    assert check.json() == {"success": False, "error": {"code": 1002, "message": "admin access required", "details": None}}
