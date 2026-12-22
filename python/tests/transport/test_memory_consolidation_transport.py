from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.memory_consolidation import MemoryConsolidationResult
from rag_agentic.application.memory_extraction_runtime import MemoryConsolidationDisabledError
from rag_agentic.models.memory import MemoryItem, MemoryScope
from rag_agentic.transport.memory import MemoryAPIPrincipal, create_memory_router


class _Runtime:
    def __init__(self, result=None, error=None):
        self.result = result or MemoryConsolidationResult(merged=1, reviewed=8)
        self.error = error
        self.scopes = []
        self.repository = _Repository()

    def consolidate_now(self, scope):
        self.scopes.append(scope)
        if self.error is not None:
            raise self.error
        return self.result


class _Repository:
    def __init__(self):
        self.calls = []

    def list_items(self, scope, *, status, limit, offset):
        self.calls.append((scope, status, limit, offset))
        item = MemoryItem(
            id="memory-1",
            tenant_id=scope.tenant_id,
            subject_id=scope.subject_id,
            kind="fact",
            content="Uses Python",
        )
        return [item], 1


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


def test_memory_list_items_uses_principal_and_bounds_pagination():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    response = client.get(
        "/memory/items?status=active&limit=900&offset=-2&subject_id=other-user"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["total"] == 1
    assert body["data"][0]["subject_id"] == "user:alice"
    assert body["data"][0]["kind"] == "fact"
    assert runtime.repository.calls == [(MemoryScope(7, "user:alice"), "active", 50, 0)]


def test_memory_list_items_rejects_unsupported_status_and_uses_go_parse_defaults():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    invalid = client.get("/memory/items?status=deleted")
    assert invalid.status_code == 400
    assert runtime.repository.calls == []

    response = client.get("/memory/items?limit=invalid&offset=invalid")
    assert response.status_code == 200
    assert runtime.repository.calls == [(MemoryScope(7, "user:alice"), "", 50, 0)]
