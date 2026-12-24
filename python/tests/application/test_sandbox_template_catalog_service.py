from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import sleep

import pytest

from rag_agentic.application.repository.tenant_sandbox_config import TenantSandboxConfigEntity
from rag_agentic.application.sandbox_template_catalog_service import (
    QuerySandboxTemplatesInput,
    SandboxTemplateCatalogService,
)
from rag_agentic.application.tenant_sandbox_config_service import (
    SandboxConfigBadRequestError,
    SandboxConfigNotFoundError,
)
from rag_agentic.sandbox.template_catalog import RemoteTemplate
from rag_agentic.sandbox.tenant_config import E2BSandboxConfig, TenantSandboxConfig


class MemoryRepository:
    def __init__(self, *entities: TenantSandboxConfigEntity) -> None:
        self.rows = {(entity.tenant_id, entity.id): entity for entity in entities}
        self.fail_updates = False

    def get_by_id(self, tenant_id: int, config_id: str):
        return self.rows.get((tenant_id, config_id))

    def list_by_tenant(self, tenant_id: int):
        return [entity for (owner, _), entity in self.rows.items() if owner == tenant_id]

    def update(self, entity: TenantSandboxConfigEntity) -> None:
        if self.fail_updates:
            raise RuntimeError("database unavailable")
        self.rows[(entity.tenant_id, entity.id)] = entity


class FakeCatalog:
    def __init__(self, templates=(), standard=None, desktop=None) -> None:
        self.templates = list(templates)
        self.standard = standard
        self.desktop = desktop
        self.ensure_calls = 0
        self.replace_calls = 0
        self.deleted_standard: list[str] = []
        self.deleted_desktop: list[str] = []

    def list_templates(self):
        return list(self.templates)

    def ensure_standard_template(self):
        self.ensure_calls += 1
        return self.standard

    def replace_standard_template(self):
        self.replace_calls += 1
        return self.standard

    def delete_superseded_standard_templates(self, keep_id: str):
        self.deleted_standard.append(keep_id)

    def ensure_desktop_template(self):
        return self.desktop

    def replace_desktop_template(self):
        return self.desktop

    def delete_superseded_desktop_templates(self, keep_id: str):
        self.deleted_desktop.append(keep_id)


def _config(template_id: str = "") -> TenantSandboxConfig:
    return TenantSandboxConfig(
        sandbox_type="e2b",
        e2b=E2BSandboxConfig(
            api_key="stored-secret",
            template_id=template_id,
            sandbox_domain="e2b.app",
        ),
    )


def _entity(config_id: str, config: TenantSandboxConfig) -> TenantSandboxConfigEntity:
    return TenantSandboxConfigEntity(
        config_id, 8, config_id, "e2b", config=config.to_json_dict()
    )


def test_query_ensures_missing_standard_template_and_returns_sorted_catalog():
    catalog = FakeCatalog(
        templates=[RemoteTemplate("user", "z-user")],
        standard=RemoteTemplate("standard", "weknora", "ready", standard=True),
    )
    service = SandboxTemplateCatalogService(
        MemoryRepository(), lambda _effective: catalog
    )

    result = service.query(
        8,
        QuerySandboxTemplatesInput(
            config=_config(), ensure_standard=True
        ),
    )

    assert result.standard_template_id == "standard"
    assert result.provisioned is True
    assert [item.id for item in result.templates] == ["standard", "user"]
    assert catalog.ensure_calls == 1


def test_replace_requires_config_id_and_persists_ready_id_before_retiring_old():
    stored = _entity("cfg-1", _config("old"))
    repo = MemoryRepository(stored)
    catalog = FakeCatalog(
        templates=[RemoteTemplate("old", "weknora", "ready", standard=True)],
        standard=RemoteTemplate("new", "weknora-v2", "ready", standard=True),
    )
    guarded = []
    service = SandboxTemplateCatalogService(
        repo,
        lambda _effective: catalog,
        replace_guard=lambda tenant, config: guarded.append((tenant, config.e2b.api_key)),
    )

    with pytest.raises(SandboxConfigBadRequestError, match="config_id is required"):
        service.query(8, QuerySandboxTemplatesInput(config=_config(), replace_standard=True))

    result = service.query(
        8,
        QuerySandboxTemplatesInput(config=_config("***"), config_id="cfg-1", replace_standard=True),
    )
    assert result.standard_template_id == "new"
    assert result.provisioned is True
    assert [item.id for item in result.templates] == ["new"]
    assert stored.config["e2b"]["template_id"] == "new"
    assert catalog.deleted_standard == ["new"]
    assert guarded == [(8, "stored-secret")]


def test_building_replacement_keeps_current_spawn_id_and_failed_ensure_is_not_provisioned():
    stored = _entity("cfg-2", _config("old"))
    repo = MemoryRepository(stored)
    catalog = FakeCatalog(
        templates=[RemoteTemplate("old", "weknora", "ready", standard=True)],
        standard=RemoteTemplate("new", "weknora-v2", "building", standard=True),
    )
    service = SandboxTemplateCatalogService(repo, lambda _effective: catalog)

    result = service.query(
        8,
        QuerySandboxTemplatesInput(config_id="cfg-2", replace_standard=True),
    )

    assert result.provisioned is True
    assert result.standard_template_id == "old"
    assert stored.config["e2b"]["template_id"] == "old"
    assert catalog.deleted_standard == []

    failed_catalog = FakeCatalog(
        templates=[RemoteTemplate("failed", "weknora", "failed", standard=True)],
        standard=RemoteTemplate("failed-2", "weknora", "failed", standard=True),
    )
    failed_result = SandboxTemplateCatalogService(
        MemoryRepository(), lambda _effective: failed_catalog
    ).query(8, QuerySandboxTemplatesInput(config=_config(), ensure_standard=True))
    assert failed_result.provisioned is False
    assert failed_result.standard_template_id == ""


def test_query_hides_missing_config_and_refuses_unsupported_backends():
    service = SandboxTemplateCatalogService(MemoryRepository(), lambda _effective: FakeCatalog())
    with pytest.raises(SandboxConfigNotFoundError):
        service.query(8, QuerySandboxTemplatesInput(config_id="missing"))
    with pytest.raises(SandboxConfigBadRequestError, match="only supports"):
        service.query(
            8,
            QuerySandboxTemplatesInput(
                config=TenantSandboxConfig(sandbox_type="host")
            ),
        )


def test_desktop_ensure_is_best_effort_and_replacement_persists_before_cleanup():
    stored = _entity("cfg-desktop", _config("old"))
    repo = MemoryRepository(stored)
    catalog = FakeCatalog(
        templates=[RemoteTemplate("old", "weknora", "ready", standard=True)],
        desktop=RemoteTemplate("desktop-new", "weknora-desktop", "ready", desktop=True),
    )
    service = SandboxTemplateCatalogService(repo, lambda _effective: catalog)

    result = service.query(
        8,
        QuerySandboxTemplatesInput(config_id="cfg-desktop", replace_desktop=True),
    )

    assert result.desktop_template_id == "desktop-new"
    assert result.provisioned is True
    assert catalog.deleted_desktop == ["desktop-new"]

    class DesktopFailure(FakeCatalog):
        def ensure_desktop_template(self):
            raise RuntimeError("builder busy")

    best_effort = DesktopFailure(templates=[RemoteTemplate("standard", "weknora", "ready", standard=True)])
    result = SandboxTemplateCatalogService(
        MemoryRepository(), lambda _effective: best_effort
    ).query(8, QuerySandboxTemplatesInput(config=_config(), ensure_desktop=True))
    assert result.desktop_template_id == ""
    assert result.provisioned is False


def test_failed_template_id_persistence_keeps_old_spawn_template_and_catalog_entries():
    stored = _entity("cfg-persist", _config("old"))
    repo = MemoryRepository(stored)
    repo.fail_updates = True
    catalog = FakeCatalog(
        templates=[RemoteTemplate("old", "weknora", "ready", standard=True)],
        standard=RemoteTemplate("new", "weknora-v2", "ready", standard=True),
    )

    result = SandboxTemplateCatalogService(repo, lambda _effective: catalog).query(
        8,
        QuerySandboxTemplatesInput(config_id="cfg-persist", replace_standard=True),
    )

    assert result.standard_template_id == "old"
    assert {item.id for item in result.templates} == {"old", "new"}
    assert stored.config["e2b"]["template_id"] == "old"
    assert catalog.deleted_standard == []


def test_concurrent_standard_ensure_is_singleflight_per_tenant_cluster():
    started = Event()
    release = Event()
    catalog = FakeCatalog(standard=RemoteTemplate("standard", "weknora", "ready", standard=True))

    def ensure():
        catalog.ensure_calls += 1
        started.set()
        release.wait(timeout=2)
        return catalog.standard

    catalog.ensure_standard_template = ensure
    service = SandboxTemplateCatalogService(MemoryRepository(), lambda _effective: catalog)
    request = QuerySandboxTemplatesInput(config=_config(), ensure_standard=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(service.query, 8, request)
        assert started.wait(timeout=1)
        second = pool.submit(service.query, 8, request)
        sleep(0.05)
        release.set()
        first_result = first.result(timeout=2)
        second_result = second.result(timeout=2)

    assert first_result.standard_template_id == second_result.standard_template_id == "standard"
    assert catalog.ensure_calls == 1
