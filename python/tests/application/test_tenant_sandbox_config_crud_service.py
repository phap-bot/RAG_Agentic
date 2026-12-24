from __future__ import annotations

from rag_agentic.application.repository.tenant_sandbox_config import TenantSandboxConfigEntity
from rag_agentic.application.tenant_sandbox_config_service import (
    CreateSandboxConfigInput,
    NamedSandboxBackendUnsupportedError,
    SandboxConfigBadRequestError,
    SandboxConfigNameRequiredError,
    TenantSandboxConfigService,
    UpdateSandboxConfigInput,
    SandboxConfigNotFoundError,
    SandboxInventoryUnverifiableError,
    SandboxSnapshotReleaseFailedError,
    SandboxesStillLiveError,
)
from rag_agentic.sandbox.config_merge import REDACTED_SECRET_PLACEHOLDER
from rag_agentic.sandbox.tenant_config import (
    E2BSandboxConfig,
    SANDBOX_WORKSPACE_POLICY_CONFIG_NAME,
    TenantSandboxConfig,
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


def _e2b(api_key: str = "secret") -> TenantSandboxConfig:
    return TenantSandboxConfig(
        sandbox_type="e2b",
        e2b=E2BSandboxConfig(api_key=api_key, template_id="template"),
    )


def _service(repo: MemoryRepository) -> TenantSandboxConfigService:
    return TenantSandboxConfigService(
        repo,
        aes_key_provider=lambda: b"k" * 32,
        docker_enabled=lambda: True,
        user_allocation_available=lambda: True,
    )


def test_create_trims_name_scopes_entity_and_serializes_config():
    repo = MemoryRepository()
    entity = _service(repo).create(
        42, CreateSandboxConfigInput("  production  ", "primary", _e2b())
    )

    assert entity.tenant_id == 42
    assert entity.name == "production"
    assert entity.description == "primary"
    assert entity.sandbox_type == "e2b"
    assert entity.config["e2b"]["api_key"] == "secret"
    assert repo.get_by_id(42, entity.id) is entity


def test_create_rejects_missing_name_and_non_named_backend():
    service = _service(MemoryRepository())
    try:
        service.create(1, CreateSandboxConfigInput(" ", config=_e2b()))
    except SandboxConfigNameRequiredError:
        pass
    else:
        raise AssertionError("blank name was accepted")

    unsupported = TenantSandboxConfig(sandbox_type="host")
    try:
        service.create(1, CreateSandboxConfigInput("local", config=unsupported))
    except NamedSandboxBackendUnsupportedError:
        pass
    else:
        raise AssertionError("host backend was accepted as a named config")


def test_list_and_get_hide_workspace_policy_rows_and_are_tenant_scoped():
    repo = MemoryRepository()
    regular = TenantSandboxConfigEntity("a", 1, "main", "e2b")
    policy = TenantSandboxConfigEntity(
        "b", 1, SANDBOX_WORKSPACE_POLICY_CONFIG_NAME, ""
    )
    foreign = TenantSandboxConfigEntity("c", 2, "foreign", "e2b")
    for row in (regular, policy, foreign):
        repo.create(row)

    service = _service(repo)
    assert service.list(1) == [regular]
    assert service.get(1, "b") is None
    assert service.get(2, "a") is None
    assert service.get(2, "c") is foreign


def test_update_preserves_redacted_secret_and_go_name_description_semantics():
    repo = MemoryRepository()
    entity = TenantSandboxConfigEntity(
        "a", 1, "before", "e2b", config=_e2b("persisted-secret").to_json_dict()
    )
    repo.create(entity)
    incoming = _e2b(REDACTED_SECRET_PLACEHOLDER)

    updated = _service(repo).update(
        1, "a", UpdateSandboxConfigInput(" ", "updated description", incoming)
    )

    assert updated is entity
    assert updated.name == "before"  # Go keeps the stored name for a blank update.
    assert updated.description == "updated description"
    assert updated.config["e2b"]["api_key"] == "persisted-secret"


def test_update_hides_missing_and_refuses_workspace_policy_row():
    repo = MemoryRepository()
    policy = TenantSandboxConfigEntity(
        "policy", 1, SANDBOX_WORKSPACE_POLICY_CONFIG_NAME, ""
    )
    repo.create(policy)
    service = _service(repo)

    assert service.update(1, "missing", UpdateSandboxConfigInput()) is None
    try:
        service.update(1, "policy", UpdateSandboxConfigInput())
    except SandboxConfigBadRequestError as exc:
        assert str(exc) == "workspace policy cannot be edited here"
    else:
        raise AssertionError("workspace policy row was editable")


def test_workspace_policy_toggle_is_idempotent_and_tenant_scoped():
    repo = MemoryRepository()
    service = _service(repo)

    service.set_workspace_scripts_disabled(11, True)
    service.set_workspace_scripts_disabled(11, True)
    service.set_workspace_scripts_disabled(12, True)
    assert service.workspace_scripts_disabled(11) is True
    assert service.workspace_scripts_disabled(12) is True
    assert len(repo.list_by_tenant(11)) == 1

    service.set_workspace_scripts_disabled(11, False)
    assert service.workspace_scripts_disabled(11) is False
    assert service.workspace_scripts_disabled(12) is True


def test_inventory_maps_remote_metadata_and_reports_unverifiable_provider():
    repo = MemoryRepository()
    config = _service(repo).create(
        9, CreateSandboxConfigInput("main", config=_e2b())
    )
    inventory_service = TenantSandboxConfigService(
        repo,
        aes_key_provider=lambda: b"k" * 32,
        docker_enabled=lambda: True,
        user_allocation_available=lambda: True,
        sandbox_inventory_loader=lambda tenant_id, config_id, _cfg: [
            {"weknora_session_id": "session-1"},
            {"weknora_allocation": "user"},
            {"weknora_session_id": "session-2", "weknora_allocation": "user"},
        ],
        agent_names_loader=lambda tenant_id, config_id: ["research-agent"],
    )

    inventory = inventory_service.inventory(9, config.id)
    assert inventory.sandbox_count == 3
    assert inventory.session_ids == ("session-1", "session-2")
    assert inventory.user_sandbox_count == 2
    assert inventory.agent_names == ("research-agent",)
    assert inventory.unverifiable is False

    unreachable = TenantSandboxConfigService(
        repo,
        sandbox_inventory_loader=lambda *_args: (_ for _ in ()).throw(
            ConnectionError("provider unavailable")
        ),
    ).inventory(9, config.id)
    assert unreachable.sandbox_count == 0
    assert unreachable.unverifiable is True
    try:
        inventory_service.inventory(9, "missing")
    except SandboxConfigNotFoundError:
        pass
    else:
        raise AssertionError("missing tenant config did not return not found")


class FakeBarrier:
    def __init__(self) -> None:
        self.checked = 0
        self.released = 0
        self.sealed = 0

    def check(self) -> None:
        self.checked += 1

    def release(self) -> None:
        self.released += 1

    def seal(self) -> None:
        self.sealed += 1


def test_delete_requires_force_for_unknown_inventory_but_never_for_live_sandboxes():
    repo = MemoryRepository()
    entity = _service(repo).create(21, CreateSandboxConfigInput("main", config=_e2b()))
    barrier = FakeBarrier()
    service = TenantSandboxConfigService(
        repo,
        sandbox_inventory_loader=lambda *_args: (_ for _ in ()).throw(
            ConnectionError("provider down")
        ),
        create_barrier_factory=lambda *_args: barrier,
    )
    try:
        service.delete(21, entity.id)
    except SandboxInventoryUnverifiableError:
        pass
    else:
        raise AssertionError("unverifiable inventory was deleted without force")
    assert repo.get_by_id(21, entity.id) is entity
    assert barrier.released == 1
    assert entity.cordoned_at is None

    live_service = TenantSandboxConfigService(
        repo,
        sandbox_inventory_loader=lambda *_args: [{"weknora_session_id": "live"}],
        create_barrier_factory=lambda *_args: barrier,
    )
    try:
        live_service.delete(21, entity.id, force=True)
    except SandboxesStillLiveError as exc:
        assert exc.inventory.session_ids == ("live",)
    else:
        raise AssertionError("force deleted a verified live sandbox")
    assert repo.get_by_id(21, entity.id) is entity


def test_delete_force_seals_admission_and_soft_deletes_after_snapshot_hook():
    repo = MemoryRepository()
    entity = _service(repo).create(22, CreateSandboxConfigInput("main", config=_e2b()))
    barrier = FakeBarrier()
    calls = []
    service = TenantSandboxConfigService(
        repo,
        sandbox_inventory_loader=lambda *_args: (_ for _ in ()).throw(
            ConnectionError("provider down")
        ),
        create_barrier_factory=lambda *_args: barrier,
        snapshot_release=lambda tenant_id, config_id, row, force: calls.append(
            (tenant_id, config_id, row.id, force)
        ),
    )

    service.delete(22, entity.id, force=True)

    assert repo.get_by_id(22, entity.id) is None
    assert calls == [(22, entity.id, entity.id, True)]
    assert barrier.checked == 1
    assert barrier.sealed == 1
    assert barrier.released == 0


def test_delete_refuses_snapshot_release_failure_unless_force_is_set():
    repo = MemoryRepository()
    entity = _service(repo).create(23, CreateSandboxConfigInput("main", config=_e2b()))
    service = TenantSandboxConfigService(
        repo,
        sandbox_inventory_loader=lambda *_args: [],
        snapshot_release=lambda *_args: (_ for _ in ()).throw(
            RuntimeError("snapshot still exists")
        ),
    )
    try:
        service.delete(23, entity.id)
    except SandboxSnapshotReleaseFailedError:
        pass
    else:
        raise AssertionError("snapshot failure did not block deletion")
    assert repo.get_by_id(23, entity.id) is entity

    service.delete(23, entity.id, force=True)
    assert repo.get_by_id(23, entity.id) is None
