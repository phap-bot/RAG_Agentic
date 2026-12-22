from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.memory_consolidation import MemoryConsolidationResult
from rag_agentic.application.memory_extraction_runtime import MemoryConsolidationDisabledError
from rag_agentic.application.memory_item_management import MemoryItemSensitiveContentError
from rag_agentic.models.memory import (
    MemoryItem,
    MemoryScope,
    MemorySettings,
    MemoryTopicView,
    MemoryDocView,
)
from rag_agentic.transport.memory import MemoryAPIPrincipal, create_memory_router


class _Runtime:
    def __init__(self, result=None, error=None):
        self.result = result or MemoryConsolidationResult(merged=1, reviewed=8)
        self.error = error
        self.scopes = []
        self.write_calls = []
        self.repository = _Repository()
        self.settings = MemorySettings(
            workspace_enabled=True,
            user_enabled=True,
            effective=True,
            write_mode="auto",
            item_count=3,
            max_items=80,
        )

    def consolidate_now(self, scope):
        self.scopes.append(scope)
        if self.error is not None:
            raise self.error
        return self.result

    def create_item(self, scope, kind, content, importance):
        self.write_calls.append(("create", scope, kind, content, importance))
        if self.error is not None:
            raise self.error
        return MemoryItem(
            id="memory-created",
            tenant_id=scope.tenant_id,
            subject_id=scope.subject_id,
            kind=kind or "fact",
            content=content,
            origin="manual",
            status="active",
        )

    def update_item(self, scope, item_id, content, importance):
        self.write_calls.append(("update", scope, item_id, content, importance))
        if self.error is not None:
            raise self.error
        return MemoryItem(
            id=item_id,
            tenant_id=scope.tenant_id,
            subject_id=scope.subject_id,
            kind="fact",
            content=content,
            origin="manual",
            status="active",
        )

    def delete_item(self, scope, item_id):
        self.write_calls.append(("delete", scope, item_id))
        if self.error is not None:
            raise self.error

    def confirm_item(self, scope, item_id):
        self.write_calls.append(("confirm", scope, item_id))
        if self.error is not None:
            raise self.error
        return MemoryItem(
            id=item_id,
            tenant_id=scope.tenant_id,
            subject_id=scope.subject_id,
            kind="fact",
            content="Confirmed",
            status="active",
        )

    def reject_item(self, scope, item_id):
        self.write_calls.append(("reject", scope, item_id))
        if self.error is not None:
            raise self.error

    def get_settings(self, _scope):
        return self.settings

    def set_enabled(self, _scope, enabled):
        self.settings = MemorySettings(
            workspace_enabled=True,
            user_enabled=enabled,
            effective=enabled,
            write_mode="auto",
            item_count=3,
            max_items=80,
        )
        return self.settings

    def clear_memories(self, _scope):
        return 4

    def list_topics(self, scope, *, limit, offset):
        self.write_calls.append(("topics", scope, limit, offset))
        return [
            MemoryTopicView(
                id="topic-1",
                topic="PostgreSQL",
                aliases=("Postgres",),
                hits=2,
                threshold=3,
                last_seen_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        ], 1

    def promote_topic(self, scope, topic_id):
        self.write_calls.append(("promote-topic", scope, topic_id))
        if self.error is not None:
            raise self.error
        return MemoryItem(
            id="interest-1",
            tenant_id=scope.tenant_id,
            subject_id=scope.subject_id,
            kind="interest",
            content="PostgreSQL",
            topic="PostgreSQL",
            origin="manual",
        )

    def delete_topic(self, scope, topic_id):
        self.write_calls.append(("delete-topic", scope, topic_id))
        if self.error is not None:
            raise self.error

    def list_documents(self, scope, *, limit, offset):
        self.write_calls.append(("documents", scope, limit, offset))
        return [MemoryDocView("aff-1", "doc-1", "kb-1", "Runbook", 2, datetime(2026, 1, 1, tzinfo=timezone.utc))], 1

    def delete_document(self, scope, affinity_id):
        self.write_calls.append(("delete-document", scope, affinity_id))
        if self.error is not None:
            raise self.error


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
    assert disabled.json() == {
        "success": False,
        "error": {"code": 1000, "message": "memory is disabled"},
    }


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
    assert invalid.json()["error"]["code"] == 1000
    assert runtime.repository.calls == []

    response = client.get("/memory/items?limit=invalid&offset=invalid")
    assert response.status_code == 200
    assert runtime.repository.calls == [(MemoryScope(7, "user:alice"), "", 50, 0)]


def test_manual_item_routes_use_only_trusted_principal_scope():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    created = client.post(
        "/memory/items",
        json={
            "kind": "fact",
            "content": "Uses Python",
            "importance": 4,
            "tenant_id": 99,
            "subject_id": "other-user",
        },
    )
    updated = client.put(
        "/memory/items/memory-created",
        json={"content": "Uses Python 3.13", "importance": 5},
    )

    assert created.status_code == 200
    assert created.json()["data"]["subject_id"] == "user:alice"
    assert updated.status_code == 200
    assert runtime.write_calls == [
        ("create", MemoryScope(7, "user:alice"), "fact", "Uses Python", 4),
        ("update", MemoryScope(7, "user:alice"), "memory-created", "Uses Python 3.13", 5),
    ]


def test_manual_item_routes_map_sensitive_input_and_missing_items():
    runtime = _Runtime(error=MemoryItemSensitiveContentError("mostly sensitive"))
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))
    rejected = client.post("/memory/items", json={"content": "token", "importance": 3})
    assert rejected.status_code == 400
    assert rejected.json()["error"]["message"] == "mostly sensitive"

    runtime.error = LookupError("memory item not found")
    missing = client.put(
        "/memory/items/missing", json={"content": "new content", "importance": 3}
    )
    assert missing.status_code == 404
    assert missing.json()["error"] == {"code": 1003, "message": "memory not found"}


def test_manual_item_routes_match_go_json_binding_failures():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    wrong_field_type = client.post(
        "/memory/items", json={"content": 7, "importance": 3}
    )
    wrong_integer_type = client.put(
        "/memory/items/item-1", json={"content": "text", "importance": 3.5}
    )
    malformed = client.post(
        "/memory/items",
        content="{bad json",
        headers={"content-type": "application/json"},
    )

    assert wrong_field_type.status_code == 400
    assert wrong_integer_type.status_code == 400
    assert malformed.status_code == 400
    assert wrong_field_type.json()["error"]["code"] == 1010
    assert malformed.json()["error"]["code"] == 1010


def test_manual_item_lifecycle_routes_use_principal_scope_and_go_responses():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    confirmed = client.post("/memory/items/pending-item/confirm")
    rejected = client.post("/memory/items/pending-item/reject")
    deleted = client.delete("/memory/items/manual-item")

    assert confirmed.status_code == 200
    assert confirmed.json()["data"]["status"] == "active"
    assert rejected.json() == {"success": True}
    assert deleted.json() == {"success": True}
    assert runtime.write_calls == [
        ("confirm", MemoryScope(7, "user:alice"), "pending-item"),
        ("reject", MemoryScope(7, "user:alice"), "pending-item"),
        ("delete", MemoryScope(7, "user:alice"), "manual-item"),
    ]


def test_memory_settings_and_clear_routes_match_go_response_shapes():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    settings = client.get("/memory/settings")
    updated = client.put("/memory/settings", json={"enabled": False})
    missing_enabled = client.put("/memory/settings", json={})
    null_enabled = client.put("/memory/settings", json={"enabled": None})
    cleared = client.delete("/memory/items")

    assert settings.status_code == 200
    assert settings.json()["data"] == {
        "workspace_enabled": True,
        "user_enabled": True,
        "effective": True,
        "write_mode": "auto",
        "item_count": 3,
        "max_items": 80,
    }
    assert updated.status_code == 200
    assert updated.json()["data"]["effective"] is False
    assert missing_enabled.status_code == 400
    assert missing_enabled.json()["error"] == {
        "code": 1000,
        "message": "enabled is required",
    }
    assert null_enabled.json() == missing_enabled.json()
    assert cleared.json() == {"success": True, "removed": 4}


def test_topic_routes_preserve_view_shape_and_principal_scope():
    runtime = _Runtime()
    client = _client(runtime, MemoryAPIPrincipal(tenant_id=7, subject_id="user:alice"))

    topics = client.get("/memory/topics?limit=250&offset=-8&subject_id=other-user")
    promoted = client.post("/memory/topics/topic-1/promote")
    deleted = client.delete("/memory/topics/topic-1")
    documents = client.get("/memory/documents?limit=500&offset=-4&subject_id=spoof")
    deleted_document = client.delete("/memory/documents/aff-1")

    assert topics.status_code == 200
    assert topics.json() == {
        "success": True,
        "data": [
            {
                "id": "topic-1",
                "topic": "PostgreSQL",
                "aliases": ["Postgres"],
                "hits": 2,
                "threshold": 3,
                "last_seen_at": "2026-01-01T00:00:00Z",
            }
        ],
        "total": 1,
    }
    assert promoted.status_code == 200
    assert promoted.json()["data"]["kind"] == "interest"
    assert deleted.json() == {"success": True}
    assert documents.json() == {
        "success": True,
        "data": [{
            "id": "aff-1", "knowledge_id": "doc-1", "knowledge_base_id": "kb-1",
            "title": "Runbook", "hits": 2, "last_used_at": "2026-01-01T00:00:00Z",
        }],
        "total": 1,
    }
    assert deleted_document.json() == {"success": True}
    assert runtime.write_calls == [
        ("topics", MemoryScope(7, "user:alice"), 50, 0),
        ("promote-topic", MemoryScope(7, "user:alice"), "topic-1"),
        ("delete-topic", MemoryScope(7, "user:alice"), "topic-1"),
        ("documents", MemoryScope(7, "user:alice"), 50, 0),
        ("delete-document", MemoryScope(7, "user:alice"), "aff-1"),
    ]
