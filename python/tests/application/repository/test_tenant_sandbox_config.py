from datetime import datetime, timezone

from sqlalchemy import create_engine, insert, update
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.tenant_sandbox_config import (
    TenantSandboxConfigReader,
    metadata,
    tenant_sandbox_configs,
)


def make_repository():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    factory = sessionmaker(engine)
    return TenantSandboxConfigReader(factory), factory


def test_get_by_id_returns_config_scoped_to_tenant():
    repository, factory = make_repository()
    with factory.begin() as db:
        db.execute(
            insert(tenant_sandbox_configs),
            [
                {
                    "id": "cfg-a",
                    "tenant_id": 7,
                    "config": {"user_sandbox_empty_retention_days": 14},
                },
                {
                    "id": "cfg-b",
                    "tenant_id": 8,
                    "config": {"user_sandbox_empty_retention_days": 30},
                },
            ],
        )

    found = repository.get_by_id(7, "cfg-a")

    assert found is not None
    assert found.id == "cfg-a"
    assert found.tenant_id == 7
    assert found.config == {"user_sandbox_empty_retention_days": 14}
    assert repository.get_by_id(7, "cfg-b") is None
    assert repository.get_by_id(8, "missing") is None


def test_get_by_id_hides_soft_deleted_config():
    repository, factory = make_repository()
    with factory.begin() as db:
        db.execute(
            insert(tenant_sandbox_configs).values(
                id="cfg-deleted",
                tenant_id=7,
                config={"user_sandbox_empty_retention_days": 1},
            )
        )
        db.execute(
            update(tenant_sandbox_configs)
            .where(tenant_sandbox_configs.c.id == "cfg-deleted")
            .values(deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
        )

    assert repository.get_by_id(7, "cfg-deleted") is None


def test_get_by_id_allows_null_config_payload():
    repository, factory = make_repository()
    with factory.begin() as db:
        db.execute(
            insert(tenant_sandbox_configs).values(id="cfg-null", tenant_id=7, config=None)
        )

    found = repository.get_by_id(7, "cfg-null")

    assert found is not None
    assert found.config is None
