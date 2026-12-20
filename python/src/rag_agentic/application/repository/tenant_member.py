"""SQL lookup for one user and tenant membership, matching Go repository Get."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    func,
    insert,
    select,
)
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.tenant_membership import (
    TenantMembership,
    TenantMembershipRepository,
)


metadata = MetaData()
tenant_members = Table(
    "tenant_members",
    metadata,
    Column(
        "id",
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    ),
    Column("user_id", String(36), nullable=False),
    Column("tenant_id", Integer, nullable=False),
    Column("role", String(20), nullable=False),
    Column("status", String(20), nullable=False),
    Column("invited_by", String(36)),
    Column(
        "joined_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column(
        "created_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column(
        "updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column("deleted_at", DateTime(timezone=True)),
)
Index(
    "idx_tenant_members_user_tenant_unique",
    tenant_members.c.user_id,
    tenant_members.c.tenant_id,
    unique=True,
    postgresql_where=tenant_members.c.deleted_at.is_(None),
    sqlite_where=tenant_members.c.deleted_at.is_(None),
)


class TenantMembershipRepositoryError(RuntimeError):
    """A tenant membership operation failed at the SQL boundary."""


class SQLTenantMembershipRepository(TenantMembershipRepository):
    """Read live tenant_members rows using Go repository query semantics."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_membership(self, user_id: str, tenant_id: int) -> TenantMembership | None:
        statement = self._live_memberships().where(
            tenant_members.c.user_id == user_id,
            tenant_members.c.tenant_id == tenant_id,
        )
        try:
            with self._sessions() as session:
                row = session.execute(statement).first()
        except Exception as exc:
            raise TenantMembershipRepositoryError("read tenant membership") from exc
        if row is None:
            return None
        return self._membership(row)

    def create_membership(
        self,
        user_id: str,
        tenant_id: int,
        role: str,
        status: str,
        invited_by: str | None,
        joined_at: datetime,
    ) -> TenantMembership:
        created_at = datetime.now(timezone.utc)
        statement = insert(tenant_members).values(
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            status=status,
            invited_by=invited_by,
            joined_at=joined_at,
            created_at=created_at,
            updated_at=created_at,
        )
        try:
            with self._sessions.begin() as session:
                result = session.execute(statement)
                membership_id = result.inserted_primary_key[0]
        except Exception as exc:
            raise TenantMembershipRepositoryError("create tenant membership") from exc
        return TenantMembership(
            id=membership_id,
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            status=status,
            invited_by=invited_by,
            joined_at=joined_at,
            created_at=created_at,
            updated_at=created_at,
        )

    def list_by_user(self, user_id: str) -> list[TenantMembership]:
        statement = (
            self._live_memberships()
            .where(tenant_members.c.user_id == user_id)
            .order_by(tenant_members.c.joined_at.asc(), tenant_members.c.id.asc())
        )
        return self._list(statement, "list memberships by user")

    def list_by_tenant(self, tenant_id: int) -> list[TenantMembership]:
        statement = (
            self._live_memberships()
            .where(tenant_members.c.tenant_id == tenant_id)
            .order_by(tenant_members.c.joined_at.asc(), tenant_members.c.id.asc())
        )
        return self._list(statement, "list memberships by tenant")

    def has_any_active_members(self, tenant_id: int) -> bool:
        statement = (
            select(tenant_members.c.id)
            .where(
                tenant_members.c.tenant_id == tenant_id,
                tenant_members.c.status == "active",
                tenant_members.c.deleted_at.is_(None),
            )
            .limit(1)
        )
        try:
            with self._sessions() as session:
                return session.execute(statement).first() is not None
        except Exception as exc:
            raise TenantMembershipRepositoryError(
                "check active tenant memberships"
            ) from exc

    @staticmethod
    def _live_memberships():
        return select(
            tenant_members.c.id,
            tenant_members.c.user_id,
            tenant_members.c.tenant_id,
            tenant_members.c.role,
            tenant_members.c.status,
            tenant_members.c.invited_by,
            tenant_members.c.joined_at,
            tenant_members.c.created_at,
            tenant_members.c.updated_at,
        ).where(tenant_members.c.deleted_at.is_(None))

    @staticmethod
    def _membership(row) -> TenantMembership:
        joined_at = _as_utc(row.joined_at)
        created_at = _as_utc(row.created_at)
        updated_at = _as_utc(row.updated_at)
        return TenantMembership(
            id=row.id,
            user_id=row.user_id,
            tenant_id=row.tenant_id,
            role=row.role,
            status=row.status,
            invited_by=row.invited_by,
            joined_at=joined_at,
            created_at=created_at,
            updated_at=updated_at,
        )

    def _list(self, statement, operation: str) -> list[TenantMembership]:
        try:
            with self._sessions() as session:
                rows = session.execute(statement).all()
        except Exception as exc:
            raise TenantMembershipRepositoryError(operation) from exc
        return [self._membership(row) for row in rows]


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "SQLTenantMembershipRepository",
    "TenantMembershipRepositoryError",
    "metadata",
    "tenant_members",
]
