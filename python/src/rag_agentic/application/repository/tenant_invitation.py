"""SQL persistence for the tenant invitation lifecycle."""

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
    update,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.tenant_invitation import (
    INVITATION_EXPIRED,
    INVITATION_PENDING,
    PendingInvitationExistsError,
    TenantInvitation,
    TenantInvitationNotFoundError,
)


metadata = MetaData()
tenant_invitations = Table(
    "tenant_invitations",
    metadata,
    Column(
        "id",
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    ),
    Column("tenant_id", Integer, nullable=False),
    Column("invitee_user_id", String(36), nullable=False, server_default=""),
    Column("invited_by", String(36)),
    Column("role", String(20), nullable=False),
    Column("status", String(20), nullable=False, server_default=INVITATION_PENDING),
    Column("message", String(500)),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("responded_at", DateTime(timezone=True)),
    Column(
        "created_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column(
        "updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column("deleted_at", DateTime(timezone=True)),
    Column("token", String(64), nullable=False, server_default=""),
    Column("accepted_count", Integer, nullable=False, server_default="0"),
)
Index(
    "idx_tenant_invitations_unique_pending",
    tenant_invitations.c.tenant_id,
    tenant_invitations.c.invitee_user_id,
    unique=True,
    postgresql_where=(
        (tenant_invitations.c.status == INVITATION_PENDING)
        & tenant_invitations.c.deleted_at.is_(None)
        & (tenant_invitations.c.invitee_user_id != "")
    ),
    sqlite_where=(
        (tenant_invitations.c.status == INVITATION_PENDING)
        & tenant_invitations.c.deleted_at.is_(None)
        & (tenant_invitations.c.invitee_user_id != "")
    ),
)
Index(
    "idx_tenant_invitations_token",
    tenant_invitations.c.token,
    unique=True,
    postgresql_where=(
        (tenant_invitations.c.token != "") & tenant_invitations.c.deleted_at.is_(None)
    ),
    sqlite_where=(
        (tenant_invitations.c.token != "") & tenant_invitations.c.deleted_at.is_(None)
    ),
)
Index(
    "idx_tenant_invitations_tenant",
    tenant_invitations.c.tenant_id,
    postgresql_where=tenant_invitations.c.deleted_at.is_(None),
    sqlite_where=tenant_invitations.c.deleted_at.is_(None),
)
Index(
    "idx_tenant_invitations_invitee",
    tenant_invitations.c.invitee_user_id,
    postgresql_where=tenant_invitations.c.deleted_at.is_(None),
    sqlite_where=tenant_invitations.c.deleted_at.is_(None),
)


class TenantInvitationRepositoryError(RuntimeError):
    """A tenant invitation SQL operation failed."""


class SQLTenantInvitationRepository:
    """Persist invitations with the same filters and transitions as Go/GORM."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def create(self, invitation: TenantInvitation) -> None:
        if not invitation.status:
            invitation.status = INVITATION_PENDING
        if invitation.expires_at.tzinfo is not None:
            invitation.expires_at = invitation.expires_at.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        values = {
            "tenant_id": invitation.tenant_id,
            "invitee_user_id": invitation.invitee_user_id,
            "invited_by": invitation.invited_by,
            "role": invitation.role,
            "status": invitation.status,
            "message": invitation.message or None,
            "expires_at": invitation.expires_at,
            "responded_at": invitation.responded_at,
            "created_at": invitation.created_at or now,
            "updated_at": invitation.updated_at or now,
            "token": invitation.token,
            "accepted_count": invitation.accepted_count,
        }
        try:
            with self._sessions.begin() as session:
                if invitation.invitee_user_id:
                    existing = session.execute(
                        select(tenant_invitations.c.id)
                        .where(
                            tenant_invitations.c.tenant_id == invitation.tenant_id,
                            tenant_invitations.c.invitee_user_id
                            == invitation.invitee_user_id,
                            tenant_invitations.c.status == INVITATION_PENDING,
                            tenant_invitations.c.deleted_at.is_(None),
                        )
                        .limit(1)
                    ).first()
                    if existing is not None:
                        raise PendingInvitationExistsError(
                            "a pending invitation already exists for this tenant and user"
                        )
                result = session.execute(insert(tenant_invitations).values(**values))
                invitation.id = result.inserted_primary_key[0]
                invitation.created_at = values["created_at"]
                invitation.updated_at = values["updated_at"]
        except PendingInvitationExistsError:
            raise
        except IntegrityError as exc:
            if invitation.invitee_user_id and _is_pending_unique_conflict(exc):
                raise PendingInvitationExistsError(
                    "a pending invitation already exists for this tenant and user"
                ) from exc
            raise TenantInvitationRepositoryError("create tenant invitation") from exc
        except Exception as exc:
            raise TenantInvitationRepositoryError("create tenant invitation") from exc

    def get_by_id(self, invitation_id: int) -> TenantInvitation | None:
        return self._get(
            select(*_columns()).where(
                tenant_invitations.c.id == invitation_id,
                tenant_invitations.c.deleted_at.is_(None),
            ),
            "get tenant invitation",
        )

    def get_pending_by_pair(
        self, tenant_id: int, invitee_user_id: str
    ) -> TenantInvitation | None:
        return self._get(
            select(*_columns()).where(
                tenant_invitations.c.tenant_id == tenant_id,
                tenant_invitations.c.invitee_user_id == invitee_user_id,
                tenant_invitations.c.status == INVITATION_PENDING,
                tenant_invitations.c.deleted_at.is_(None),
            ),
            "get pending tenant invitation",
        )

    def get_active_by_token(self, token: str) -> TenantInvitation | None:
        if not token:
            return None
        return self._get(
            select(*_columns()).where(
                tenant_invitations.c.token == token,
                tenant_invitations.c.status == INVITATION_PENDING,
                tenant_invitations.c.deleted_at.is_(None),
            ),
            "get invitation by token",
        )

    def list_by_tenant(
        self, tenant_id: int, include_terminal: bool
    ) -> list[TenantInvitation]:
        return self._list(
            self._tenant_scope(tenant_id, include_terminal).order_by(
                tenant_invitations.c.id.desc()
            ),
            "list tenant invitations",
        )

    def count_by_tenant_list(self, tenant_id: int, include_terminal: bool) -> int:
        statement = (
            select(func.count())
            .select_from(tenant_invitations)
            .where(
                tenant_invitations.c.tenant_id == tenant_id,
                tenant_invitations.c.deleted_at.is_(None),
            )
        )
        if not include_terminal:
            statement = statement.where(
                tenant_invitations.c.status == INVITATION_PENDING
            )
        try:
            with self._sessions() as session:
                return session.execute(statement).scalar_one()
        except Exception as exc:
            raise TenantInvitationRepositoryError("count tenant invitations") from exc

    def list_by_tenant_page(
        self, tenant_id: int, include_terminal: bool, offset: int, limit: int
    ) -> list[TenantInvitation]:
        return self._list(
            self._tenant_scope(tenant_id, include_terminal)
            .order_by(tenant_invitations.c.id.desc())
            .offset(offset)
            .limit(limit),
            "list tenant invitation page",
        )

    def list_by_invitee(
        self, invitee_user_id: str, include_terminal: bool
    ) -> list[TenantInvitation]:
        statement = select(*_columns()).where(
            tenant_invitations.c.invitee_user_id == invitee_user_id,
            tenant_invitations.c.deleted_at.is_(None),
        )
        if not include_terminal:
            statement = statement.where(
                tenant_invitations.c.status == INVITATION_PENDING
            )
        return self._list(
            statement.order_by(tenant_invitations.c.id.desc()),
            "list invitations by invitee",
        )

    def count_pending_by_invitee(self, invitee_user_id: str) -> int:
        statement = (
            select(func.count())
            .select_from(tenant_invitations)
            .where(
                tenant_invitations.c.invitee_user_id == invitee_user_id,
                tenant_invitations.c.status == INVITATION_PENDING,
                tenant_invitations.c.deleted_at.is_(None),
            )
        )
        try:
            with self._sessions() as session:
                return session.execute(statement).scalar_one()
        except Exception as exc:
            raise TenantInvitationRepositoryError(
                "count pending invitations by invitee"
            ) from exc

    def mark_status_if_pending(
        self, invitation_id: int, status: str, responded_at: datetime
    ) -> None:
        statement = (
            update(tenant_invitations)
            .where(
                tenant_invitations.c.id == invitation_id,
                tenant_invitations.c.status == INVITATION_PENDING,
                tenant_invitations.c.deleted_at.is_(None),
            )
            .values(
                status=status,
                responded_at=_as_utc(responded_at),
                updated_at=datetime.now(timezone.utc),
            )
        )
        try:
            with self._sessions.begin() as session:
                result = session.execute(statement)
                if result.rowcount == 0:
                    raise TenantInvitationNotFoundError(
                        "pending tenant invitation not found"
                    )
        except TenantInvitationNotFoundError:
            raise
        except Exception as exc:
            raise TenantInvitationRepositoryError(
                "mark tenant invitation status"
            ) from exc

    def sweep_expired(self, now: datetime) -> int:
        now = _as_utc(now)
        statement = (
            update(tenant_invitations)
            .where(
                tenant_invitations.c.status == INVITATION_PENDING,
                tenant_invitations.c.expires_at < now,
                tenant_invitations.c.deleted_at.is_(None),
            )
            .values(
                status=INVITATION_EXPIRED,
                responded_at=now,
                updated_at=datetime.now(timezone.utc),
            )
        )
        try:
            with self._sessions.begin() as session:
                return session.execute(statement).rowcount
        except Exception as exc:
            raise TenantInvitationRepositoryError(
                "sweep expired tenant invitations"
            ) from exc

    def increment_accepted_count(self, invitation_id: int) -> None:
        statement = (
            update(tenant_invitations)
            .where(
                tenant_invitations.c.id == invitation_id,
                tenant_invitations.c.deleted_at.is_(None),
            )
            .values(accepted_count=tenant_invitations.c.accepted_count + 1)
        )
        try:
            with self._sessions.begin() as session:
                if session.execute(statement).rowcount == 0:
                    raise TenantInvitationNotFoundError("tenant invitation not found")
        except TenantInvitationNotFoundError:
            raise
        except Exception as exc:
            raise TenantInvitationRepositoryError(
                "increment accepted invitation count"
            ) from exc

    def _tenant_scope(self, tenant_id: int, include_terminal: bool):
        statement = select(*_columns()).where(
            tenant_invitations.c.tenant_id == tenant_id,
            tenant_invitations.c.deleted_at.is_(None),
        )
        if not include_terminal:
            statement = statement.where(
                tenant_invitations.c.status == INVITATION_PENDING
            )
        return statement

    def _get(self, statement, operation: str) -> TenantInvitation | None:
        try:
            with self._sessions() as session:
                row = session.execute(statement).first()
        except Exception as exc:
            raise TenantInvitationRepositoryError(operation) from exc
        return _invitation(row) if row is not None else None

    def _list(self, statement, operation: str) -> list[TenantInvitation]:
        try:
            with self._sessions() as session:
                rows = session.execute(statement).all()
        except Exception as exc:
            raise TenantInvitationRepositoryError(operation) from exc
        return [_invitation(row) for row in rows]


def _columns():
    return (
        tenant_invitations.c.id,
        tenant_invitations.c.tenant_id,
        tenant_invitations.c.invitee_user_id,
        tenant_invitations.c.invited_by,
        tenant_invitations.c.role,
        tenant_invitations.c.status,
        tenant_invitations.c.message,
        tenant_invitations.c.expires_at,
        tenant_invitations.c.responded_at,
        tenant_invitations.c.created_at,
        tenant_invitations.c.updated_at,
        tenant_invitations.c.token,
        tenant_invitations.c.accepted_count,
    )


def _invitation(row) -> TenantInvitation:
    return TenantInvitation(
        id=row.id,
        tenant_id=row.tenant_id,
        invitee_user_id=row.invitee_user_id,
        invited_by=row.invited_by,
        role=row.role,
        status=row.status,
        message=row.message or "",
        expires_at=_as_utc(row.expires_at),
        responded_at=_as_utc(row.responded_at) if row.responded_at else None,
        created_at=_as_utc(row.created_at),
        updated_at=_as_utc(row.updated_at),
        token=row.token,
        accepted_count=row.accepted_count,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _is_pending_unique_conflict(error: IntegrityError) -> bool:
    message = str(error.orig).lower()
    return "idx_tenant_invitations_unique_pending" in message or (
        "unique constraint failed: tenant_invitations.tenant_id" in message
        and "tenant_invitations.invitee_user_id" in message
    )


__all__ = [
    "SQLTenantInvitationRepository",
    "TenantInvitationRepositoryError",
    "metadata",
    "tenant_invitations",
]
