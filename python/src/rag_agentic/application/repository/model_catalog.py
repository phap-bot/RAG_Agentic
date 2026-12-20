"""SQL persistence for the singleton platform model catalog overlay.

Ports ``internal/application/repository/model_catalog_config.go``. Runtime
deployment configuration is kept outside this table; the stored overlay and
bounded history contain only console-managed catalog data.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone

from sqlalchemy import BigInteger, Column, DateTime, Integer, MetaData, String, Table, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON


metadata = MetaData()
_json = JSON().with_variant(JSONB(), "postgresql")
_id_type = BigInteger().with_variant(Integer(), "sqlite")

model_catalog_configs = Table(
    "model_catalog_configs",
    metadata,
    Column("id", _id_type, primary_key=True),
    Column("version", BigInteger, nullable=False, default=0),
    Column("overlay", _json, nullable=False),
    Column("history", _json, nullable=False),
    Column("updated_by", String(36), nullable=False, default=""),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


class CatalogVersionConflictError(RuntimeError):
    """A catalog publish was based on a stale version."""


class ModelCatalogRepositoryError(RuntimeError):
    """The persisted model catalog could not be read or written."""


class SQLModelCatalogRepository:
    """Read the singleton catalog row and replace it with optimistic locking."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get(self) -> dict[str, object]:
        try:
            with self._sessions() as session:
                row = session.execute(
                    select(model_catalog_configs).where(model_catalog_configs.c.id == 1)
                ).mappings().first()
        except Exception as exc:
            raise ModelCatalogRepositoryError("get model catalog") from exc
        if row is None:
            raise ModelCatalogRepositoryError("model catalog singleton row is missing")
        return dict(row)

    def version(self) -> int:
        try:
            with self._sessions() as session:
                version = session.execute(
                    select(model_catalog_configs.c.version).where(
                        model_catalog_configs.c.id == 1
                    )
                ).scalar_one_or_none()
        except Exception as exc:
            raise ModelCatalogRepositoryError("read model catalog version") from exc
        if version is None:
            raise ModelCatalogRepositoryError("model catalog singleton row is missing")
        return int(version)

    def save(self, expected_version: int, row: Mapping[str, object]) -> None:
        values = {
            "version": row["version"],
            "overlay": row["overlay"],
            "history": row["history"],
            "updated_by": row.get("updated_by", ""),
            "updated_at": row.get("updated_at", datetime.now(timezone.utc)),
        }
        try:
            with self._sessions.begin() as session:
                result = session.execute(
                    update(model_catalog_configs)
                    .where(
                        model_catalog_configs.c.id == 1,
                        model_catalog_configs.c.version == expected_version,
                    )
                    .values(**values)
                )
        except Exception as exc:
            raise ModelCatalogRepositoryError("save model catalog") from exc
        if result.rowcount != 1:
            raise CatalogVersionConflictError(
                "model catalog changed; reload and preview again"
            )


__all__ = [
    "CatalogVersionConflictError",
    "ModelCatalogRepositoryError",
    "SQLModelCatalogRepository",
    "metadata",
    "model_catalog_configs",
]
