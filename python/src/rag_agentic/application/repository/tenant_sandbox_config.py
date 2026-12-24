"""Tenant-scoped reads of sandbox config fields needed by backend services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import BigInteger, Column, DateTime, JSON, MetaData, String, Table, select
from sqlalchemy.orm import Session, sessionmaker


metadata = MetaData()
tenant_sandbox_configs = Table(
    "tenant_sandbox_configs",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("config", JSON),
    Column("deleted_at", DateTime(timezone=True)),
)


@dataclass(frozen=True, slots=True)
class TenantSandboxConfigSnapshot:
    id: str
    tenant_id: int
    config: dict[str, Any] | None


class TenantSandboxConfigReader:
    """Read a live sandbox config without crossing tenant boundaries."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def get_by_id(self, tenant_id: int, config_id: str) -> TenantSandboxConfigSnapshot | None:
        with self._session_factory() as db:
            row = db.execute(
                select(
                    tenant_sandbox_configs.c.id,
                    tenant_sandbox_configs.c.tenant_id,
                    tenant_sandbox_configs.c.config,
                ).where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                )
            ).mappings().first()
        if row is None:
            return None
        config = row["config"]
        if config is not None and not isinstance(config, dict):
            raise TypeError("tenant sandbox config must be a JSON object")
        return TenantSandboxConfigSnapshot(
            id=str(row["id"]),
            tenant_id=int(row["tenant_id"]),
            config=config,
        )


__all__ = [
    "TenantSandboxConfigReader",
    "TenantSandboxConfigSnapshot",
    "metadata",
    "tenant_sandbox_configs",
]
