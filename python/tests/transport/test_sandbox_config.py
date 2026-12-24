from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.repository.tenant_sandbox_config import TenantSandboxConfigEntity
from rag_agentic.application.sandbox_template_catalog_service import (
    SandboxTemplateCatalogService,
)
from rag_agentic.application.tenant_sandbox_config_service import TenantSandboxConfigService
from rag_agentic.transport.sandbox_config import (
    SandboxConfigPrincipal,
    create_sandbox_config_router,
)


class MemoryRepository:
    def __init__(self) -> None:
        self.rows: dict[tuple[int, str], TenantSandboxConfigEntity] = {}

    def create(self, entity: TenantSandboxConfigEntity) -> None:
        self.rows[(entity.tenant_id, entity.id)] = entity

    def get_by_id(self, tenant_id: int, config_id: str):
        return self.rows.get((tenant_id, config_id))

    def list_by_tenant(self, tenant_id: int):
        return [row for (owner, _), row in self.rows.items() if owner == tenant_id]

    def update(self, entity: TenantSandboxConfigEntity) -> None:
        self.rows[(entity.tenant_id, entity.id)] = entity

    def soft_delete(self, tenant_id: int, config_id: str) -> None:
        self.rows.pop((tenant_id, config_id), None)

    def set_cordon(self, tenant_id: int, config_id: str, at) -> None:
        entity = self.get_by_id(tenant_id, config_id)
        if entity is None or entity.cordoned_at is not None:
            raise RuntimeError("sandbox config is being modified")
        entity.cordoned_at = at

    def refresh_cordon(self, tenant_id: int, config_id: str, previous, next_at) -> None:
        entity = self.get_by_id(tenant_id, config_id)
        if entity is None or entity.cordoned_at != previous:
            raise RuntimeError("sandbox config is being modified")
        entity.cordoned_at = next_at

    def clear_cordon_if(self, tenant_id: int, config_id: str, at) -> None:
        entity = self.get_by_id(tenant_id, config_id)
        if entity is not None and entity.cordoned_at == at:
            entity.cordoned_at = None

    def delete_with_user_machines(self, tenant_id: int, config_id: str, _allocations) -> None:
        self.soft_delete(tenant_id, config_id)


def _client(
    principal: SandboxConfigPrincipal,
    *,
    template_service: SandboxTemplateCatalogService | None = None,
    **service_options,
):
    repository = MemoryRepository()
    service = TenantSandboxConfigService(
        repository,
        aes_key_provider=lambda: b"k" * 32,
        docker_enabled=lambda: True,
        user_allocation_available=lambda: True,
        **service_options,
    )

    def identity() -> SandboxConfigPrincipal:
        return principal

    app = FastAPI()
    app.include_router(
        create_sandbox_config_router(
            service, principal_dependency=identity, template_service=template_service
        )
    )
    return TestClient(app), repository


def _config(api_key: str = "stored-secret") -> dict[str, object]:
    return {
        "sandbox_type": "e2b",
        "e2b": {"api_key": api_key, "template_id": "template"},
    }


def test_sandbox_config_crud_masks_credentials_and_uses_tenant_scope():
    client, _repository = _client(
        SandboxConfigPrincipal(tenant_id=7, can_view=True, can_manage=True)
    )
    created = client.post(
        "/sandbox-configs",
        json={"name": "Production", "description": "primary", "config": _config()},
    )
    assert created.status_code == 201
    payload = created.json()
    assert payload["success"] is True
    config_id = payload["data"]["id"]
    assert payload["data"]["config"]["e2b"]["api_key"] == "***"
    assert payload["data"]["description"] == "primary"

    listing = client.get("/sandbox-configs")
    assert listing.status_code == 200
    assert listing.json()["workspace_scripts_disabled"] is False
    assert len(listing.json()["data"]) == 1
    assert client.get(f"/sandbox-configs/{config_id}").json()["data"]["id"] == config_id

    updated = client.put(
        f"/sandbox-configs/{config_id}",
        json={
            "name": "Production v2",
            "description": "rotated form",
            "config": _config("***"),
        },
    )
    assert updated.status_code == 200
    assert updated.json()["data"]["config"]["e2b"]["api_key"] == "***"

    assert client.get(f"/sandbox-configs/{config_id}").status_code == 200
    other_tenant, _ = _client(
        SandboxConfigPrincipal(tenant_id=8, can_view=True, can_manage=True)
    )
    assert other_tenant.get(f"/sandbox-configs/{config_id}").status_code == 404


def test_sandbox_config_transport_enforces_view_manage_and_full_access_key():
    viewer, _ = _client(SandboxConfigPrincipal(tenant_id=1, can_view=True, can_manage=False))
    assert viewer.get("/sandbox-configs").status_code == 200
    assert viewer.post(
        "/sandbox-configs", json={"name": "x", "config": _config()}
    ).status_code == 403

    scoped_key, _ = _client(
        SandboxConfigPrincipal(
            tenant_id=1,
            can_view=True,
            can_manage=True,
            api_key_scoped=True,
            api_key_full_access=False,
        )
    )
    assert scoped_key.get("/sandbox-configs").status_code == 403


def test_sandbox_config_transport_returns_bad_request_and_not_found_envelopes():
    client, _ = _client(SandboxConfigPrincipal(tenant_id=2, can_view=True, can_manage=True))
    invalid = client.post("/sandbox-configs", json={"name": ""})
    assert invalid.status_code == 400
    assert invalid.json()["success"] is False
    assert invalid.json()["error"]["code"] == 1000
    assert client.get("/sandbox-configs/missing").status_code == 404


def test_workspace_policy_transport_only_allows_admin_toggle():
    admin, _ = _client(
        SandboxConfigPrincipal(tenant_id=3, can_view=True, can_manage=True)
    )
    enabled = admin.put(
        "/sandbox-configs/workspace-policy", json={"scripts_disabled": True}
    )
    assert enabled.status_code == 200
    assert enabled.json()["workspace_scripts_disabled"] is True
    assert admin.get("/sandbox-configs").json()["workspace_scripts_disabled"] is True

    disabled = admin.put(
        "/sandbox-configs/workspace-policy", json={"scripts_disabled": False}
    )
    assert disabled.status_code == 200
    assert admin.get("/sandbox-configs").json()["workspace_scripts_disabled"] is False

    viewer, _ = _client(
        SandboxConfigPrincipal(tenant_id=3, can_view=True, can_manage=False)
    )
    assert viewer.put(
        "/sandbox-configs/workspace-policy", json={"scripts_disabled": True}
    ).status_code == 403


def test_inventory_endpoint_is_admin_only_and_reports_provider_state():
    admin, _ = _client(
        SandboxConfigPrincipal(tenant_id=3, can_view=True, can_manage=True),
        sandbox_inventory_loader=lambda *_args: [
            {"weknora_session_id": "session-4", "weknora_allocation": "user"}
        ],
        agent_names_loader=lambda *_args: ["agent-a"],
    )
    created = admin.post(
        "/sandbox-configs",
        json={
            "name": "main",
            "config": {
                "sandbox_type": "e2b",
                "e2b": {"api_key": "secret", "template_id": "tpl"},
            },
        },
    )
    config_id = created.json()["data"]["id"]
    inventory = admin.get(f"/sandbox-configs/{config_id}/sandboxes")
    assert inventory.status_code == 200
    assert inventory.json()["data"] == {
        "sandbox_count": 1,
        "session_ids": ["session-4"],
        "agent_names": ["agent-a"],
        "user_sandbox_count": 1,
    }

    viewer, _ = _client(SandboxConfigPrincipal(tenant_id=3, can_view=True, can_manage=False))
    assert viewer.get(f"/sandbox-configs/{config_id}/sandboxes").status_code == 403


def test_delete_endpoint_requires_force_for_unverifiable_and_blocks_live_inventory():
    unknown, _ = _client(
        SandboxConfigPrincipal(tenant_id=5, can_view=True, can_manage=True),
        sandbox_inventory_loader=lambda *_args: (_ for _ in ()).throw(
            ConnectionError("provider down")
        ),
    )
    created = unknown.post(
        "/sandbox-configs",
        json={
            "name": "unknown",
            "config": {"sandbox_type": "e2b", "e2b": {"api_key": "secret", "template_id": "tpl"}},
        },
    )
    config_id = created.json()["data"]["id"]
    assert unknown.delete(f"/sandbox-configs/{config_id}").status_code == 409
    assert unknown.delete(f"/sandbox-configs/{config_id}?force=true").status_code == 200

    live, _ = _client(
        SandboxConfigPrincipal(tenant_id=5, can_view=True, can_manage=True),
        sandbox_inventory_loader=lambda *_args: [
            {"weknora_session_id": "active-session"}
        ],
    )
    created_live = live.post(
        "/sandbox-configs",
        json={
            "name": "live",
            "config": {"sandbox_type": "e2b", "e2b": {"api_key": "secret", "template_id": "tpl"}},
        },
    )
    live_id = created_live.json()["data"]["id"]
    response = live.delete(f"/sandbox-configs/{live_id}?force=true")
    assert response.status_code == 409
    assert response.json()["error"]["data"]["session_ids"] == ["active-session"]


def test_template_query_route_requires_admin_and_returns_provider_catalog():
    from rag_agentic.application.sandbox_template_catalog_service import (
        SandboxTemplateCatalogService as CatalogService,
    )
    from rag_agentic.sandbox.template_catalog import RemoteTemplate

    class Catalog:
        def list_templates(self):
            return [RemoteTemplate("tpl", "weknora", "ready", standard=True)]

        def ensure_standard_template(self):
            return None

        def replace_standard_template(self):
            return None

        def delete_superseded_standard_templates(self, _keep_id: str):
            return None

    repo = MemoryRepository()
    template_service = CatalogService(repo, lambda _effective: Catalog())
    admin, _ = _client(
        SandboxConfigPrincipal(tenant_id=6, can_view=True, can_manage=True),
        template_service=template_service,
    )
    response = admin.post(
        "/sandbox-configs/templates/query",
        json={
            "config": {
                "sandbox_type": "e2b",
                "e2b": {"api_key": "secret", "template_id": "tpl"},
            }
        },
    )
    assert response.status_code == 200
    assert response.json()["data"]["standard_template_id"] == "tpl"
    assert response.json()["data"]["templates"][0]["standard"] is True

    viewer, _ = _client(
        SandboxConfigPrincipal(tenant_id=6, can_view=True, can_manage=False),
        template_service=template_service,
    )
    assert viewer.post("/sandbox-configs/templates/query", json={}).status_code == 403
