"""SQL lookup for one user and tenant membership, matching Go repository Get."""

from __future__ import annotations

from sqlalchemy import BigInteger, Column, DateTime, Integer, MetaData, String, Table, select
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.tenant_membership import TenantMembership


metadata = MetaData()
tenant_members = Table(
    "tenant_members",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("user_id", String(36), nullable=False),
    Column("tenant_id", Integer, nullable=False),
    Column("role", String(20), nullable=False),
    Column("status", String(20), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)


class TenantMembershipRepositoryError(RuntimeError):
    """A tenant membership lookup failed at the SQL boundary."""


class SQLTenantMembershipLookup:
    """Read the live row for a (user, tenant) pair from tenant_members."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_membership(self, user_id: str, tenant_id: int) -> TenantMembership | None:
        statement = select(
            tenant_members.c.role,
            tenant_members.c.status,
        ).where(
            tenant_members.c.user_id == user_id,
            tenant_members.c.tenant_id == tenant_id,
            tenant_members.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                row = session.execute(statement).first()
        except Exception as exc:
            raise TenantMembershipRepositoryError("read tenant membership") from exc
        if row is None:
            return None
        return TenantMembership(user_id, tenant_id, row.role, row.status)


__all__ = [
    "SQLTenantMembershipLookup",
    "TenantMembershipRepositoryError",
    "metadata",
    "tenant_members",
]
