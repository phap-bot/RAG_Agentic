from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.memory_consolidation import MemoryConsolidationResult
from rag_agentic.application.memory_extraction_runtime import MemoryConsolidationDisabledError
from rag_agentic.models.memory import MemoryScope
from rag_agentic.transport.memory import MemoryAPIPrincipal, create_memory_router


class _Runtime:
    def __init__(self, result=None, error=None):
        self.result = result or MemoryConsolidationResult(merged=1, reviewed=8)
        self.error = error
        self.scopes = []

    def consolidate_now(self, scope):
        self.scopes.append(scope)
        if self.error is not None:
            raise self.error
        return self.result


def _client(runtime, principal):
    app = FastAPI()
    app.include_router(
        create_memory_router(
            runtime,
            principal_dependency=lambda: principal,
        )
    )
    return TestClient(app)


def test_memory_consolidate_uses_only_trusted_principal_scope():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    response = client.post(
        "/memory/consolidate",
        json={"tenant_id": 99, "subject_id": "other-user", "force": False},
    )

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "data": {
            "merged": 1,
            "demoted": 0,
            "expired": 0,
            "reviewed": 8,
            "candidates": 0,
        },
    }
    assert runtime.scopes == [MemoryScope(7, "user:alice")]


def test_memory_consolidate_rejects_missing_or_disabled_memory_principals():
    runtime = _Runtime(error=MemoryConsolidationDisabledError("memory is disabled"))
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=0, subject_id=""))

    unauthorized = client.post("/memory/consolidate")
    assert unauthorized.status_code == 401
    assert runtime.scopes == []

    client = _client(
        runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice")
    )
    disabled = client.post("/memory/consolidate")
    assert disabled.status_code == 400
    assert disabled.json()["detail"] == "memory is disabled"
