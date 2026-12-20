"""SQL persistence for platform-wide runtime settings.

Ports ``internal/application/repository/system_setting.go``. Settings are
global to the deployment and deliberately have no tenant scope.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import logging

from sqlalchemy import (
    Boolean,
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON


logger = logging.getLogger(__name__)
metadata = MetaData()
_json = JSON().with_variant(JSONB(), "postgresql")
_id_type = BigInteger().with_variant(Integer(), "sqlite")

system_settings = Table(
    "system_settings",
    metadata,
    Column("id", _id_type, primary_key=True, autoincrement=True),
    Column("key", String(128), nullable=False, unique=True),
    Column("value", _json, nullable=False),
    Column("value_type", String(16), nullable=False),
    Column("category", String(32), nullable=False),
    Column("description", Text, nullable=False, default=""),
    Column("is_secret", Boolean, nullable=False, default=False),
    Column("requires_restart", Boolean, nullable=False, default=False),
    Column("last_modified_by", String(36), nullable=False, default=""),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
Index("idx_system_settings_category", system_settings.c.category)


class SystemSettingRepositoryError(RuntimeError):
    """A system setting could not be read or written."""


class SQLSystemSettingRepository:
    """Read and upsert the deployment-wide ``system_settings`` table."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get(self, key: str) -> dict[str, object] | None:
        try:
            with self._sessions() as session:
                row = session.execute(
                    select(system_settings).where(system_settings.c.key == key)
                ).mappings().first()
        except Exception as exc:
            raise SystemSettingRepositoryError("get system setting") from exc
        return dict(row) if row is not None else None

    def list(self) -> list[dict[str, object]]:
        try:
            with self._sessions() as session:
                rows = session.execute(
                    select(system_settings).order_by(
                        system_settings.c.category.asc(), system_settings.c.key.asc()
                    )
                ).mappings().all()
        except Exception as exc:
            raise SystemSettingRepositoryError("list system settings") from exc
        return [dict(row) for row in rows]

    def upsert(self, setting: Mapping[str, object]) -> None:
        values = dict(setting)
        values.setdefault("description", "")
        values.setdefault("is_secret", False)
        values.setdefault("requires_restart", False)
        values.setdefault("last_modified_by", "")
        now = datetime.now(timezone.utc)
        values.setdefault("created_at", now)
        values["updated_at"] = now
        dialect = self._dialect()
        try:
            with self._sessions.begin() as session:
                if dialect == "postgresql":
                    statement = pg_insert(system_settings).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[system_settings.c.key],
                        set_={
                            name: getattr(statement.excluded, name)
                            for name in (
                                "value",
                                "value_type",
                                "category",
                                "description",
                                "is_secret",
                                "requires_restart",
                                "last_modified_by",
                                "updated_at",
                            )
                        },
                    )
                    session.execute(statement)
                elif dialect == "sqlite":
                    statement = sqlite_insert(system_settings).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[system_settings.c.key],
                        set_={
                            name: getattr(statement.excluded, name)
                            for name in (
                                "value",
                                "value_type",
                                "category",
                                "description",
                                "is_secret",
                                "requires_restart",
                                "last_modified_by",
                                "updated_at",
                            )
                        },
                    )
                    session.execute(statement)
                else:
                    existing = session.execute(
                        select(system_settings.c.key).where(
                            system_settings.c.key == values["key"]
                        )
                    ).first()
                    if existing is None:
                        session.execute(insert(system_settings).values(**values))
                    else:
                        mutable = {
                            name: values[name]
                            for name in (
                                "value",
                                "value_type",
                                "category",
                                "description",
                                "is_secret",
                                "requires_restart",
                                "last_modified_by",
                                "updated_at",
                            )
                        }
                        session.execute(
                            update(system_settings)
                            .where(system_settings.c.key == values["key"])
                            .values(**mutable)
                        )
        except Exception as exc:
            raise SystemSettingRepositoryError("upsert system setting") from exc

    def delete(self, key: str) -> bool:
        try:
            with self._sessions.begin() as session:
                result = session.execute(
                    delete(system_settings).where(system_settings.c.key == key)
                )
        except Exception as exc:
            raise SystemSettingRepositoryError("delete system setting") from exc
        return result.rowcount > 0

    def _dialect(self) -> str:
        bind = self._sessions.kw.get("bind")
        return bind.dialect.name if bind is not None else ""
