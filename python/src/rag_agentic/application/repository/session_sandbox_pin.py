"""Persist the tenant-owned sandbox configuration pinned to a session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import BigInteger, Column, DateTime, MetaData, String, Table, or_, select, update
from sqlalchemy.orm import Session, sessionmaker


metadata = MetaData()
sessions = Table(
    "sessions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False, default=0),
    Column("user_id", String(512)),
    Column("sandbox_config_id", String(255)),
    Column("sandbox_config_tenant_id", BigInteger, nullable=False, default=0),
    Column("deleted_at", DateTime(timezone=True)),
)


@dataclass(frozen=True, slots=True)
class SandboxPin:
    """Address of the backend that currently owns a session sandbox."""

    config_id: str = ""
    tenant_id: int = 0

    @property
    def is_zero(self) -> bool:
        return not self.config_id.strip()

    def tenant_or(self, session_tenant_id: int) -> int:
        return self.tenant_id or session_tenant_id


class SessionSandboxPinner:
    """Read and conditionally claim the session's sandbox configuration."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def read(self, session_id: str) -> SandboxPin:
        with self._session_factory() as db:
            row = db.execute(
                select(sessions.c.sandbox_config_id, sessions.c.sandbox_config_tenant_id).where(
                    sessions.c.id == session_id,
                    sessions.c.deleted_at.is_(None),
                )
            ).first()
        return _pin_from_row(row)

    def pin(self, session_id: str, pin: SandboxPin) -> SandboxPin:
        config_id = pin.config_id.strip()
        if not config_id:
            return SandboxPin()
        normalized = SandboxPin(config_id=config_id, tenant_id=pin.tenant_id)

        for _ in range(2):
            with self._session_factory.begin() as db:
                result = db.execute(
                    update(sessions)
                    .where(
                        sessions.c.id == session_id,
                        sessions.c.deleted_at.is_(None),
                        or_(
                            sessions.c.sandbox_config_id.is_(None),
                            sessions.c.sandbox_config_id == "",
                        ),
                    )
                    .values(
                        sandbox_config_id=normalized.config_id,
                        sandbox_config_tenant_id=normalized.tenant_id,
                    )
                )
                claimed = result.rowcount > 0
            if claimed:
                return normalized

            existing, found = self._read_with_presence(session_id)
            if not found:
                raise LookupError(f"cannot pin sandbox config {config_id!r}: session {session_id!r} not found")
            if not existing.is_zero:
                return existing
        raise RuntimeError(
            f"cannot pin sandbox config {config_id!r}: lost session {session_id!r} claim race twice"
        )

    def clear(self, session_id: str) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                update(sessions)
                .where(sessions.c.id == session_id)
                .values(sandbox_config_id=None, sandbox_config_tenant_id=0)
            )

    def record_owner(self, session_id: str, tenant_id: int) -> None:
        if tenant_id <= 0 or not session_id.strip():
            return
        with self._session_factory.begin() as db:
            db.execute(
                update(sessions)
                .where(
                    sessions.c.id == session_id,
                    sessions.c.sandbox_config_tenant_id == 0,
                    sessions.c.sandbox_config_id.is_not(None),
                    sessions.c.sandbox_config_id != "",
                    sessions.c.deleted_at.is_(None),
                )
                .values(sandbox_config_tenant_id=tenant_id)
            )

    def _read_with_presence(self, session_id: str) -> tuple[SandboxPin, bool]:
        with self._session_factory() as db:
            row = db.execute(
                select(sessions.c.sandbox_config_id, sessions.c.sandbox_config_tenant_id).where(
                    sessions.c.id == session_id,
                    sessions.c.deleted_at.is_(None),
                )
            ).first()
        return _pin_from_row(row), row is not None


def _pin_from_row(row: Any) -> SandboxPin:
    if row is None:
        return SandboxPin()
    config_id, tenant_id = row
    return SandboxPin(
        config_id=str(config_id or ""),
        tenant_id=int(tenant_id) if tenant_id is not None and int(tenant_id) > 0 else 0,
    )


__all__ = ["SandboxPin", "SessionSandboxPinner"]
