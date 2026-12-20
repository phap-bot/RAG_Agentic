"""Tenant membership SQL persistence matching Go repository semantics."""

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
    and_,
    func,
    insert,
    or_,
    select,
    update,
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
user_metadata = MetaData()
users = Table(
    "users",
    user_metadata,
    Column("id", String(36), primary_key=True),
    Column("username", String(100), nullable=False),
    Column("email", String(255), nullable=False),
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


class TenantMembershipRowNotFoundError(TenantMembershipRepositoryError):
    """A live membership row disappeared before a required mutation."""


class TenantMembershipLastOwnerError(TenantMembershipRepositoryError):
    """An owner mutation would leave no other active owner in the tenant."""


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

    def update_role(self, user_id: str, tenant_id: int, role: str) -> None:
        statement = (
            update(tenant_members)
            .where(
                tenant_members.c.user_id == user_id,
                tenant_members.c.tenant_id == tenant_id,
                tenant_members.c.deleted_at.is_(None),
            )
            .values(role=role, updated_at=datetime.now(timezone.utc))
        )
        try:
            with self._sessions.begin() as session:
                result = session.execute(statement)
                if result.rowcount == 0:
                    raise TenantMembershipRowNotFoundError(
                        "tenant membership not found"
                    )
        except TenantMembershipRepositoryError:
            raise
        except Exception as exc:
            raise TenantMembershipRepositoryError(
                "update tenant membership role"
            ) from exc

    def soft_delete(self, user_id: str, tenant_id: int) -> None:
        statement = (
            update(tenant_members)
            .where(
                tenant_members.c.user_id == user_id,
                tenant_members.c.tenant_id == tenant_id,
                tenant_members.c.deleted_at.is_(None),
            )
            .values(deleted_at=datetime.now(timezone.utc))
        )
        try:
            with self._sessions.begin() as session:
                session.execute(statement)
        except Exception as exc:
            raise TenantMembershipRepositoryError(
                "soft-delete tenant membership"
            ) from exc

    def demote_owner_atomically(
        self, user_id: str, tenant_id: int, new_role: str
    ) -> None:
        other_owners = self._other_active_owners_statement(user_id, tenant_id)
        target = (
            update(tenant_members)
            .where(
                tenant_members.c.user_id == user_id,
                tenant_members.c.tenant_id == tenant_id,
                tenant_members.c.deleted_at.is_(None),
            )
            .values(role=new_role, updated_at=datetime.now(timezone.utc))
        )
        self._mutate_owner_atomically(other_owners, target, "demote tenant owner")

    def remove_owner_atomically(self, user_id: str, tenant_id: int) -> None:
        other_owners = self._other_active_owners_statement(user_id, tenant_id)
        target = (
            update(tenant_members)
            .where(
                tenant_members.c.user_id == user_id,
                tenant_members.c.tenant_id == tenant_id,
                tenant_members.c.deleted_at.is_(None),
            )
            .values(deleted_at=datetime.now(timezone.utc))
        )
        self._mutate_owner_atomically(other_owners, target, "remove tenant owner")

    @staticmethod
    def _other_active_owners_statement(user_id: str, tenant_id: int):
        return (
            select(tenant_members.c.id)
            .where(
                tenant_members.c.tenant_id == tenant_id,
                tenant_members.c.user_id != user_id,
                tenant_members.c.role == "owner",
                tenant_members.c.status == "active",
                tenant_members.c.deleted_at.is_(None),
            )
            .with_for_update()
        )

    def _mutate_owner_atomically(self, other_owners, target, operation: str) -> None:
        try:
            with self._sessions.begin() as session:
                locked = session.execute(other_owners).all()
                if not locked:
                    raise TenantMembershipLastOwnerError(
                        "cannot demote or remove the last active owner of the tenant"
                    )
                result = session.execute(target)
                if result.rowcount == 0:
                    raise TenantMembershipRowNotFoundError(
                        "tenant membership not found"
                    )
        except TenantMembershipRepositoryError:
            raise
        except Exception as exc:
            raise TenantMembershipRepositoryError(operation) from exc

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

    def count_filtered_by_tenant(self, tenant_id: int, search: str) -> int:
        from_clause, filters = self._tenant_search_scope(tenant_id, search)
        statement = select(func.count()).select_from(from_clause).where(*filters)
        try:
            with self._sessions() as session:
                return session.execute(statement).scalar_one()
        except Exception as exc:
            raise TenantMembershipRepositoryError("count tenant memberships") from exc

    def list_paged_by_tenant(
        self, tenant_id: int, search: str, offset: int, limit: int
    ) -> list[TenantMembership]:
        from_clause, filters = self._tenant_search_scope(tenant_id, search)
        statement = (
            select(*self._membership_columns())
            .select_from(from_clause)
            .where(*filters)
            .order_by(tenant_members.c.joined_at.asc(), tenant_members.c.id.asc())
            .offset(offset)
            .limit(limit)
        )
        return self._list(statement, "list paged tenant memberships")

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
        return select(*SQLTenantMembershipRepository._membership_columns()).where(
            tenant_members.c.deleted_at.is_(None)
        )

    @staticmethod
    def _membership_columns():
        return (
            tenant_members.c.id,
            tenant_members.c.user_id,
            tenant_members.c.tenant_id,
            tenant_members.c.role,
            tenant_members.c.status,
            tenant_members.c.invited_by,
            tenant_members.c.joined_at,
            tenant_members.c.created_at,
            tenant_members.c.updated_at,
        )

    @staticmethod
    def _tenant_search_scope(tenant_id: int, search: str):
        search = search.strip()
        filters = [
            tenant_members.c.tenant_id == tenant_id,
            tenant_members.c.deleted_at.is_(None),
        ]
        from_clause = tenant_members
        if search:
            from_clause = tenant_members.join(
                users,
                and_(
                    users.c.id == tenant_members.c.user_id,
                    users.c.deleted_at.is_(None),
                ),
            )
            pattern = f"%{_escape_like_keyword(search)}%"
            filters.append(
                or_(
                    func.lower(users.c.email).like(func.lower(pattern), escape="\\"),
                    func.lower(users.c.username).like(func.lower(pattern), escape="\\"),
                )
            )
        return from_clause, filters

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
    "TenantMembershipLastOwnerError",
    "TenantMembershipRowNotFoundError",
    "TenantMembershipRepositoryError",
    "metadata",
    "tenant_members",
    "user_metadata",
    "users",
]


def _escape_like_keyword(keyword: str) -> str:
    return keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
