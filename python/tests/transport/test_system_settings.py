from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.transport.system_settings import (
    SYSTEM_SETTINGS_MANAGE_CAPABILITY,
    SYSTEM_SETTINGS_READ_CAPABILITY,
    SystemSettingsPrincipal,
    SystemSettingsUserLabel,
    create_system_settings_router,
)


class Service:
    def __init__(self):
        self.rows = [
            {
                "key": "model.max_concurrency",
                "value": 8,
                "value_type": "int",
                "category": "worker",
                "description": "limit",
                "is_secret": False,
                "requires_restart": False,
                "last_modified_by": "",
                "enum": [],
            }
        ]
        self.calls = []

    def list(self):
        return [dict(row) for row in self.rows]

    def get(self, key):
        self.calls.append(("get", key))
        for row in self.rows:
            if row["key"] == key:
                return dict(row)
        raise ValueError(f"unknown setting key {key!r}")

    def update(self, key, value, *, actor_id=""):
        self.calls.append(("update", key, value, actor_id))
        row = self.get(key)
        row["value"] = value
        row["last_modified_by"] = actor_id
        return row

    def reset(self, key, *, actor_id=""):
        self.calls.append(("reset", key, actor_id))


def _client(principal, *, user_label_lookup=None):
    app = FastAPI()
    service = Service()
    app.include_router(
        create_system_settings_router(
            service,
            principal_dependency=lambda: principal,
            user_label_lookup=user_label_lookup,
        ),
        prefix="/api/v1",
    )
    return TestClient(app), service


def test_system_admin_can_list_get_update_and_reset_settings():
    client, service = _client(
        SystemSettingsPrincipal(system_admin=True, user_id="admin-1")
    )

    listed = client.get("/api/v1/system/admin/settings")
    single = client.get("/api/v1/system/admin/settings/model.max_concurrency")
    updated = client.put(
        "/api/v1/system/admin/settings/model.max_concurrency", json={"value": 12}
    )
    reset = client.delete("/api/v1/system/admin/settings/model.max_concurrency")

    assert listed.status_code == 200
    assert listed.json()[0]["value"] == 8
    assert single.json()["key"] == "model.max_concurrency"
    assert updated.json()["value"] == 12
    assert reset.json() == {"success": True}
    assert ("update", "model.max_concurrency", 12, "admin-1") in service.calls
    assert service.calls[-1] == ("reset", "model.max_concurrency", "admin-1")


def test_api_key_settings_capabilities_separate_read_and_manage():
    reader, _ = _client(
        SystemSettingsPrincipal(
            api_key_scoped=True,
            api_key_capabilities=frozenset({SYSTEM_SETTINGS_READ_CAPABILITY}),
        )
    )
    manager, service = _client(
        SystemSettingsPrincipal(
            user_id="key-owner",
            api_key_scoped=True,
            api_key_capabilities=frozenset({SYSTEM_SETTINGS_MANAGE_CAPABILITY}),
        )
    )

    assert reader.get("/api/v1/system/admin/settings").status_code == 200
    assert reader.put(
        "/api/v1/system/admin/settings/model.max_concurrency", json={"value": 10}
    ).status_code == 403
    assert manager.get("/api/v1/system/admin/settings").status_code == 200
    changed = manager.put(
        "/api/v1/system/admin/settings/model.max_concurrency", json={"value": 10}
    )
    assert changed.status_code == 200
    assert service.calls[-2] == ("update", "model.max_concurrency", 10, "key-owner")


def test_system_settings_reject_unauthorized_and_invalid_update_bodies():
    client, service = _client(SystemSettingsPrincipal(system_admin=False))

    denied = client.get("/api/v1/system/admin/settings")
    write_denied = client.put(
        "/api/v1/system/admin/settings/model.max_concurrency", json={"value": 8}
    )

    assert denied.status_code == 403
    assert write_denied.status_code == 403
    assert service.calls == []

    admin, service = _client(SystemSettingsPrincipal(system_admin=True))
    missing_value = admin.put(
        "/api/v1/system/admin/settings/model.max_concurrency", json={}
    )
    malformed = admin.put(
        "/api/v1/system/admin/settings/model.max_concurrency",
        content="{broken",
        headers={"content-type": "application/json"},
    )
    assert missing_value.status_code == 400
    assert missing_value.json() == {"error": "value is required"}
    assert malformed.status_code == 400
    assert service.calls == []


def test_summary_filters_registered_settings_and_returns_404_for_unknown_key():
    client, _ = _client(SystemSettingsPrincipal(system_admin=True))

    all_summaries = client.get("/api/v1/system/admin/settings-summary")
    one_summary = client.get(
        "/api/v1/system/admin/settings-summary?key=model.max_concurrency"
    )
    missing = client.get(
        "/api/v1/system/admin/settings-summary?key=unknown.key"
    )

    assert all_summaries.status_code == 200
    assert all_summaries.json()[0]["value_json"] == "8"
    assert len(one_summary.json()) == 1
    assert missing.status_code == 404


def test_summary_endpoint_remains_system_admin_only_for_api_keys():
    client, _ = _client(
        SystemSettingsPrincipal(
            api_key_scoped=True,
            api_key_capabilities=frozenset({SYSTEM_SETTINGS_READ_CAPABILITY}),
        )
    )
    response = client.get("/api/v1/system/admin/settings-summary")
    assert response.status_code == 403


def test_modified_by_names_are_batch_enriched_with_username_then_email_fallback():
    calls = []

    def lookup(user_ids):
        calls.append(user_ids)
        return {
            "user-a": SystemSettingsUserLabel(username="alice"),
            "user-b": SystemSettingsUserLabel(email="bob@example.com"),
        }

    client, service = _client(
        SystemSettingsPrincipal(system_admin=True), user_label_lookup=lookup
    )
    service.rows.extend(
        [
            {
                "key": "sandbox.docker_enabled",
                "value": False,
                "last_modified_by": "user-a",
            },
            {
                "key": "auth.complex_password_enabled",
                "value": True,
                "last_modified_by": "user-b",
            },
        ]
    )

    response = client.get("/api/v1/system/admin/settings")
    by_key = {row["key"]: row for row in response.json()}

    assert calls == [{"user-a", "user-b"}]
    assert by_key["sandbox.docker_enabled"]["last_modified_by_name"] == "alice"
    assert (
        by_key["auth.complex_password_enabled"]["last_modified_by_name"]
        == "bob@example.com"
    )
