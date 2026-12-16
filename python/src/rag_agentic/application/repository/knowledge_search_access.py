"""SQL organization-share lookup for knowledge-search authorization."""

from __future__ import annotations

from sqlalchemy import BigInteger, Column, DateTime, MetaData, String, Table, and_, select
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.repository.knowledge_search import KnowledgeSearchStorageError

metadata = MetaData()

organizations = Table(
    "organizations",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("deleted_at", DateTime(timezone=True)),
)

organization_tenant_members = Table(
    "organization_tenant_members",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("organization_id", String(36), nullable=False),
    Column("tenant_id", BigInteger, nullable=False),
    Column("role", String(32), nullable=False),
)

kb_shares = Table(
    "kb_shares",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("organization_id", String(36), nullable=False),
    Column("source_tenant_id", BigInteger, nullable=False),
    Column("permission", String(32), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)

_ROLE_LEVEL = {"viewer": 1, "editor": 2, "admin": 3}
_TENANT_ROLE_LEVEL = {"viewer": 1, "contributor": 2, "admin": 3, "owner": 4}


class SQLKnowledgeBaseSharePermissionLookup:
    """Resolve the strongest active shared-KB role for one caller tenant.

    Each active share must still have its source tenant in the organization,
    and the requesting tenant must be a member as well. Organization soft
    deletion and soft-deleted KB share rows are excluded like GORM defaults.
    """

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def effective_role_for(
        self,
        knowledge_base_id: str,
        caller_tenant_id: int,
        caller_tenant_role: str,
    ) -> str | None:
        if (
            not knowledge_base_id
            or caller_tenant_id <= 0
            or caller_tenant_role not in _TENANT_ROLE_LEVEL
        ):
            return None

        source_members = organization_tenant_members.alias("share_source_member")
        caller_members = organization_tenant_members.alias("share_caller_member")
        statement = (
            select(kb_shares.c.permission, caller_members.c.role)
            .select_from(
                kb_shares.join(
                    organizations,
                    and_(
                        organizations.c.id == kb_shares.c.organization_id,
                        organizations.c.deleted_at.is_(None),
                    ),
                )
                .join(
                    source_members,
                    and_(
                        source_members.c.organization_id == kb_shares.c.organization_id,
                        source_members.c.tenant_id == kb_shares.c.source_tenant_id,
                    ),
                )
                .join(
                    caller_members,
                    and_(
                        caller_members.c.organization_id == kb_shares.c.organization_id,
                        caller_members.c.tenant_id == caller_tenant_id,
                    ),
                )
            )
            .where(
                kb_shares.c.knowledge_base_id == knowledge_base_id,
                kb_shares.c.deleted_at.is_(None),
            )
        )
        try:
            with self._sessions() as session:
                role_rows = session.execute(statement).all()
        except Exception as exc:
            raise KnowledgeSearchStorageError("resolve shared KB permission") from exc

        highest = 0
        for share_role, organization_role in role_rows:
            share_level = _ROLE_LEVEL.get(share_role or "", 0)
            member_level = _ROLE_LEVEL.get(organization_role or "", 0)
            effective = min(share_level, member_level)
            if effective == 0:
                continue
            if caller_tenant_role == "viewer":
                effective = min(effective, _ROLE_LEVEL["viewer"])
            highest = max(highest, effective)
        return next((role for role, level in _ROLE_LEVEL.items() if level == highest), None)
