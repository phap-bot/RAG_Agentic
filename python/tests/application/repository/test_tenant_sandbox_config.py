from datetime import datetime, timedelta, timezone
import json

import pytest
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.sandbox_allocation import (
    SandboxAllocationRepository,
    machines,
    metadata as allocation_metadata,
)
from rag_agentic.application.repository.tenant_sandbox_config import (
    SANDBOX_CORDON_LEASE,
    SandboxConfigCordonedError,
    TenantSandboxConfigEntity,
    TenantSandboxConfigRepository,
    metadata,
)


def make_repository():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE UNIQUE INDEX uq_tenant_sandbox_configs_tenant_name "
                "ON tenant_sandbox_configs (tenant_id, name) WHERE deleted_at IS NULL"
            )
        )
    factory = sessionmaker(engine)
    return TenantSandboxConfigRepository(factory), factory


def config_entity(config_id, tenant_id, name="prod", *, created_at=None, config=None):
    return TenantSandboxConfigEntity(
        id=config_id,
        tenant_id=tenant_id,
        name=name,
        sandbox_type="e2b",
        config=config or {"sandbox_type": "e2b"},
        created_at=created_at or datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=created_at or datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def test_repository_scopes_reads_lists_and_deletes_by_tenant():
    repository, _ = make_repository()
    repository.create(config_entity("cfg-a", 7))
    repository.create(config_entity("cfg-b", 8))

    assert repository.get_by_id(7, "cfg-a").id == "cfg-a"
    assert repository.get_by_id(7, "cfg-b") is None
    assert repository.get_by_id(7, "missing") is None
    assert [row.id for row in repository.list_by_tenant(7)] == ["cfg-a"]
    assert [row.id for row in repository.list_all()] == ["cfg-a", "cfg-b"]

    repository.soft_delete(7, "cfg-a")

    assert repository.get_by_id(7, "cfg-a") is None
    assert [row.id for row in repository.list_all()] == ["cfg-b"]


def test_delete_with_user_machines_scopes_and_removes_rows_in_shared_transaction():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    allocation_metadata.create_all(engine)
    factory = sessionmaker(engine)
    repository = TenantSandboxConfigRepository(factory)
    allocations = SandboxAllocationRepository(factory)
    repository.create(config_entity("cfg-a", 7))
    with factory.begin() as db:
        db.execute(
            insert(machines).values(
                machine_digest="machine-a",
                owner_tenant_id=7,
                owner_id="user-a",
                config_tenant_id=7,
                config_id="cfg-a",
            )
        )

    repository.delete_with_user_machines(7, "cfg-a", allocations)

    assert repository.get_by_id(7, "cfg-a") is None
    with factory() as db:
        assert db.execute(select(machines)).mappings().all() == []


def test_repository_enforces_active_name_uniqueness_per_tenant():
    repository, _ = make_repository()
    repository.create(config_entity("cfg-a", 7))

    try:
        repository.create(config_entity("cfg-b", 7))
    except Exception:
        pass
    else:
        raise AssertionError("duplicate active name should be rejected")

    repository.create(config_entity("cfg-c", 8))


def test_update_changes_mutable_fields_but_preserves_cordon():
    repository, _ = make_repository()
    entity = config_entity("cfg-a", 7)
    repository.create(entity)
    held = datetime(2026, 1, 2, tzinfo=timezone.utc)
    repository.set_cordon(7, "cfg-a", held)

    entity.name = "renamed"
    entity.description = "updated"
    entity.config = {"user_sandbox_empty_retention_days": 14}
    entity.cordoned_at = None
    repository.update(entity)
    found = repository.get_by_id(7, "cfg-a")

    assert found.name == "renamed"
    assert found.description == "updated"
    assert found.config == {"user_sandbox_empty_retention_days": 14}
    assert found.cordoned_at == held
    assert found.updated_at > entity.updated_at


def test_cordon_uses_lease_and_compare_and_swap_stamps():
    repository, _ = make_repository()
    repository.create(config_entity("cfg-a", 7))
    held = datetime(2026, 1, 2, tzinfo=timezone.utc)
    next_at = held + timedelta(seconds=30)

    repository.set_cordon(7, "cfg-a", held)
    assert repository.get_by_id(7, "cfg-a").is_cordoned(held + timedelta(seconds=1))
    with pytest.raises(SandboxConfigCordonedError):
        repository.set_cordon(7, "cfg-a", held + timedelta(seconds=10))

    repository.refresh_cordon(7, "cfg-a", held, next_at)
    with pytest.raises(SandboxConfigCordonedError):
        repository.refresh_cordon(7, "cfg-a", held, next_at + timedelta(minutes=1))
    repository.clear_cordon_if(7, "cfg-a", held)
    assert repository.get_by_id(7, "cfg-a").cordoned_at == next_at
    repository.clear_cordon_if(7, "cfg-a", next_at)
    assert repository.get_by_id(7, "cfg-a").cordoned_at is None

    expired = next_at + SANDBOX_CORDON_LEASE + timedelta(seconds=1)
    repository.set_cordon(7, "cfg-a", expired)
    assert repository.get_by_id(7, "cfg-a").cordoned_at == expired


def test_config_codec_encrypts_only_secret_fields_without_mutating_input(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", "k" * 32)
    repository, factory = make_repository()
    config = {
        "e2b": {"api_key": "provider-key", "api_url": "https://sandbox.invalid"},
        "env_vars": {"HF_TOKEN": "env-secret"},
        "network": {
            "cube_rules": [{"inject": [{"header": "Authorization", "secret": "cube-secret"}]}],
            "e2b_host_rules": [{"headers": {"Authorization": "host-secret"}}],
            "allow_out": ["example.invalid"],
        },
    }
    original = json.loads(json.dumps(config))
    repository.create(config_entity("cfg-a", 7, config=config))

    with factory() as db:
        raw = db.execute(
            text("SELECT config FROM tenant_sandbox_configs WHERE id = 'cfg-a'")
        ).scalar_one()

    assert "provider-key" not in raw
    assert "env-secret" not in raw
    assert "cube-secret" not in raw
    assert "host-secret" not in raw
    assert "HF_TOKEN" in raw
    assert config == original
    assert repository.get_by_id(7, "cfg-a").config == original


def test_codec_blanks_undecryptable_secrets_but_keeps_nonsecret_config(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", "k" * 32)
    repository, factory = make_repository()
    repository.create(config_entity("cfg-a", 7, config={"e2b": {"api_key": "safe"}}))
    with factory.begin() as db:
        db.execute(
            text("UPDATE tenant_sandbox_configs SET config = :config WHERE id = 'cfg-a'"),
            {
                "config": json.dumps(
                    {
                        "sandbox_type": "e2b",
                        "e2b": {"api_key": "enc:v1:invalid"},
                        "user_sandbox_empty_retention_days": 14,
                    }
                )
            },
        )

    found = repository.get_by_id(7, "cfg-a")

    assert found.config["e2b"]["api_key"] == ""
    assert found.config["user_sandbox_empty_retention_days"] == 14
