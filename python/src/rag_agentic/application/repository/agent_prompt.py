"""SQLAlchemy repositories for durable agent prompts and paused runs.

Queries preserve compare-and-set status changes, owner/lease fences, ordering,
and conditional snapshot deletion from ``agent_prompt_repository.go``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    and_,
    delete,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.models.agent_prompt import (
    PROMPT_ANSWERED,
    PROMPT_EXECUTING,
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    AgentPrompt,
    AgentPromptTransition,
    AgentRunSuspension,
)
from rag_agentic.models.agent_grant import AgentGrant, GrantScope


metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
agent_prompts = Table(
    "agent_prompts",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("user_id", String(512), nullable=False, default=""),
    Column("session_id", String(36), nullable=False),
    Column("assistant_message_id", String(36), nullable=False, default=""),
    Column("request_id", String(128), nullable=False, default=""),
    Column("kind", String(32), nullable=False),
    Column("tool_call_id", String(255), nullable=False, default=""),
    Column("suspendable", Boolean, nullable=False, default=False),
    Column("request", _json_type),
    Column("response", _json_type),
    Column("status", String(32), nullable=False),
    Column("close_reason", Text, nullable=False, default=""),
    Column("resolved_by", String(512), nullable=False, default=""),
    Column("resolved_at", DateTime(timezone=True)),
    Column("owner_instance", String(64), nullable=False, default=""),
    Column("lease_until", DateTime(timezone=True)),
    Column("expires_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
Index("idx_agent_prompts_session_status", agent_prompts.c.session_id, agent_prompts.c.status)
Index("idx_agent_prompts_status_lease", agent_prompts.c.status, agent_prompts.c.lease_until)
Index("idx_agent_prompts_status_expires", agent_prompts.c.status, agent_prompts.c.expires_at)
Index("idx_agent_prompts_message", agent_prompts.c.assistant_message_id)

agent_run_suspensions = Table(
    "agent_run_suspensions",
    metadata,
    Column("assistant_message_id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("session_id", String(36), nullable=False),
    Column("prompt_id", String(36), nullable=False),
    Column("snapshot_version", Integer, nullable=False),
    Column("snapshot", _json_type, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
Index("idx_agent_run_suspensions_session", agent_run_suspensions.c.session_id)

agent_grants = Table(
    "agent_grants",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("user_id", String(128), nullable=False),
    Column("scope", String(16), nullable=False),
    Column("scope_id", String(64), nullable=False),
    Column("grant_key", String(512), nullable=False),
    Column("label", Text, nullable=False, default=""),
    Column("binding_hash", String(64), nullable=False, default=""),
    Column("risk", String(16), nullable=False, default="write"),
    Column("prompt_id", String(36), nullable=False, default=""),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("last_used_at", DateTime(timezone=True)),
    Column("expires_at", DateTime(timezone=True)),
    Column("revoked_at", DateTime(timezone=True)),
    UniqueConstraint(
        "tenant_id", "user_id", "scope", "scope_id", "grant_key",
        name="idx_agent_grants_key",
    ),
)
Index("idx_agent_grants_scope", agent_grants.c.tenant_id, agent_grants.c.scope, agent_grants.c.scope_id)

_LEASED_STATUSES = (PROMPT_PENDING, PROMPT_ANSWERED, PROMPT_EXECUTING)


class AgentPromptRepositoryError(RuntimeError):
    """Database operation failed while persisting an agent prompt."""


class AgentGrantRepositoryError(RuntimeError):
    """Database operation failed while persisting an agent grant."""


class SQLAgentGrantRepository:
    """Durable remembered grants with owner-scoped revoke and upsert."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._sessions = sessions
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def find_grant(
        self, tenant_id: int, user_id: str, scope: GrantScope, key: str,
    ) -> AgentGrant | None:
        try:
            with self._sessions() as session:
                row = session.execute(
                    select(agent_grants).where(
                        agent_grants.c.tenant_id == tenant_id,
                        agent_grants.c.user_id == user_id,
                        agent_grants.c.scope == scope.scope,
                        agent_grants.c.scope_id == scope.scope_id,
                        agent_grants.c.grant_key == key,
                    )
                ).mappings().first()
        except Exception as exc:
            raise AgentGrantRepositoryError("find agent grant") from exc
        return AgentGrant.from_wire(dict(row)) if row is not None else None

    def save_grant(self, grant: AgentGrant | None) -> None:
        if (
            grant is None or grant.tenant_id == 0 or not grant.user_id
            or not grant.scope or not grant.scope_id or not grant.grant_key
        ):
            raise ValueError("agent grant identity is required")
        grant.assign_id()
        if not grant.risk:
            grant.risk = "write"
        now = self._clock()
        if grant.created_at == datetime.min.replace(tzinfo=timezone.utc):
            grant.created_at = now
        grant.updated_at = now
        values = _grant_values(grant)
        try:
            with self._sessions() as session, session.begin():
                dialect = session.bind.dialect.name if session.bind is not None else ""
                if dialect == "postgresql":
                    statement = postgres_insert(agent_grants).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[
                            agent_grants.c.tenant_id,
                            agent_grants.c.user_id,
                            agent_grants.c.scope,
                            agent_grants.c.scope_id,
                            agent_grants.c.grant_key,
                        ],
                        set_=_grant_update_values(statement.excluded, now),
                    )
                elif dialect == "sqlite":
                    statement = sqlite_insert(agent_grants).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[
                            agent_grants.c.tenant_id,
                            agent_grants.c.user_id,
                            agent_grants.c.scope,
                            agent_grants.c.scope_id,
                            agent_grants.c.grant_key,
                        ],
                        set_=_grant_update_values(statement.excluded, now),
                    )
                else:
                    raise ValueError(f"unsupported SQL dialect for agent grants: {dialect}")
                session.execute(statement)
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise AgentGrantRepositoryError("save agent grant") from exc

    def touch_grant(self, grant_id: str, at: datetime) -> None:
        try:
            with self._sessions() as session, session.begin():
                session.execute(
                    update(agent_grants).where(agent_grants.c.id == grant_id).values(last_used_at=at)
                )
        except Exception as exc:
            raise AgentGrantRepositoryError("touch agent grant") from exc

    def list_grants(self, tenant_id: int, user_id: str, scope: str, scope_id: str) -> list[AgentGrant]:
        try:
            with self._sessions() as session:
                rows = session.execute(
                    select(agent_grants).where(
                        agent_grants.c.tenant_id == tenant_id,
                        agent_grants.c.user_id == user_id,
                        agent_grants.c.scope == scope,
                        agent_grants.c.scope_id == scope_id,
                        agent_grants.c.revoked_at.is_(None),
                    ).order_by(agent_grants.c.created_at.desc())
                ).mappings().all()
        except Exception as exc:
            raise AgentGrantRepositoryError("list agent grants") from exc
        return [AgentGrant.from_wire(dict(row)) for row in rows]

    def revoke_grant(self, tenant_id: int, user_id: str, grant_id: str, at: datetime) -> bool:
        try:
            with self._sessions() as session, session.begin():
                result = session.execute(
                    update(agent_grants).where(
                        agent_grants.c.id == grant_id,
                        agent_grants.c.tenant_id == tenant_id,
                        agent_grants.c.user_id == user_id,
                        agent_grants.c.revoked_at.is_(None),
                    ).values(revoked_at=at, updated_at=at)
                )
                return result.rowcount > 0
        except Exception as exc:
            raise AgentGrantRepositoryError("revoke agent grant") from exc

    def delete_scopes(self, tenant_id: int, scope: str, scope_ids: Sequence[str]) -> None:
        if not scope_ids:
            return
        try:
            with self._sessions() as session, session.begin():
                session.execute(delete(agent_grants).where(
                    agent_grants.c.tenant_id == tenant_id,
                    agent_grants.c.scope == scope,
                    agent_grants.c.scope_id.in_(list(scope_ids)),
                ))
        except Exception as exc:
            raise AgentGrantRepositoryError("delete agent grant scopes") from exc


class SQLAgentPromptRepository:
    """Synchronous, dialect-portable implementation of the Go prompt repository."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._sessions = sessions
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def create(self, row: AgentPrompt | None) -> None:
        if row is None:
            raise ValueError("agent prompt row is nil")
        row.assign_id()
        now = self._clock()
        if row.created_at == datetime.min.replace(tzinfo=timezone.utc):
            row.created_at = now
        row.updated_at = now
        try:
            with self._sessions() as session, session.begin():
                session.execute(insert(agent_prompts).values(**_prompt_values(row)))
        except Exception as exc:
            raise AgentPromptRepositoryError("create agent prompt") from exc

    def get(self, prompt_id: str) -> AgentPrompt | None:
        try:
            with self._sessions() as session:
                result = session.execute(
                    select(agent_prompts).where(agent_prompts.c.id == prompt_id)
                )
                row = result.mappings().first()
        except Exception as exc:
            raise AgentPromptRepositoryError("get agent prompt") from exc
        return AgentPrompt.from_wire(dict(row)) if row is not None else None

    def transition(
        self, prompt_id: str, transition: AgentPromptTransition
    ) -> bool:
        transition.validate()
        updates: dict[str, Any] = {"status": transition.to_status, "updated_at": self._clock()}
        if transition.response is not None:
            updates["response"] = transition.response
        for field_name, column_name in (
            ("close_reason", "close_reason"),
            ("resolved_by", "resolved_by"),
            ("resolved_at", "resolved_at"),
            ("expires_at", "expires_at"),
            ("owner", "owner_instance"),
            ("lease_until", "lease_until"),
        ):
            value = getattr(transition, field_name)
            if value is not None:
                updates[column_name] = value

        conditions = [
            agent_prompts.c.id == prompt_id,
            agent_prompts.c.status.in_(transition.from_statuses),
        ]
        if transition.unexpired_at is not None:
            conditions.append(
                or_(
                    agent_prompts.c.expires_at.is_(None),
                    agent_prompts.c.expires_at > transition.unexpired_at,
                )
            )
        if transition.expected_owner is not None:
            conditions.append(agent_prompts.c.owner_instance == transition.expected_owner)
        if transition.lease_before is not None:
            conditions.append(agent_prompts.c.lease_until < transition.lease_before)
        try:
            with self._sessions() as session, session.begin():
                result = session.execute(
                    update(agent_prompts).where(and_(*conditions)).values(**updates)
                )
                return result.rowcount == 1
        except Exception as exc:
            raise AgentPromptRepositoryError("transition agent prompt") from exc

    def renew_lease(self, prompt_id: str, owner: str, until: datetime) -> bool:
        try:
            with self._sessions() as session, session.begin():
                result = session.execute(
                    update(agent_prompts)
                    .where(
                        agent_prompts.c.id == prompt_id,
                        agent_prompts.c.status.in_(_LEASED_STATUSES),
                        agent_prompts.c.owner_instance == owner,
                    )
                    .values(lease_until=until, updated_at=self._clock())
                )
                return result.rowcount == 1
        except Exception as exc:
            raise AgentPromptRepositoryError("renew agent prompt lease") from exc

    def list_stale_leases(
        self, statuses: Sequence[str], before: datetime, limit: int
    ) -> list[AgentPrompt]:
        statement = (
            select(agent_prompts)
            .where(agent_prompts.c.status.in_(list(statuses)), agent_prompts.c.lease_until < before)
            .order_by(agent_prompts.c.lease_until)
            .limit(limit)
        )
        return self._list(statement, "list stale agent prompts")

    def list_expired(self, before: datetime, limit: int) -> list[AgentPrompt]:
        statement = (
            select(agent_prompts)
            .where(agent_prompts.c.status == PROMPT_SUSPENDED, agent_prompts.c.expires_at < before)
            .order_by(agent_prompts.c.expires_at)
            .limit(limit)
        )
        return self._list(statement, "list expired agent prompts")

    def list_by_session(self, session_id: str, statuses: Sequence[str]) -> list[AgentPrompt]:
        statement = (
            select(agent_prompts)
            .where(agent_prompts.c.session_id == session_id, agent_prompts.c.status.in_(list(statuses)))
            .order_by(agent_prompts.c.created_at)
        )
        return self._list(statement, "list session agent prompts")

    def list_by_messages(
        self, session_id: str, message_ids: Sequence[str], statuses: Sequence[str]
    ) -> list[AgentPrompt]:
        if not message_ids:
            return []
        statement = (
            select(agent_prompts)
            .where(
                agent_prompts.c.session_id == session_id,
                agent_prompts.c.assistant_message_id.in_(list(message_ids)),
                agent_prompts.c.status.in_(list(statuses)),
            )
            .order_by(agent_prompts.c.created_at)
        )
        return self._list(statement, "list message agent prompts")

    def _list(self, statement, operation: str) -> list[AgentPrompt]:
        try:
            with self._sessions() as session:
                result = session.execute(statement)
                rows = result.mappings().all()
        except Exception as exc:
            raise AgentPromptRepositoryError(operation) from exc
        return [AgentPrompt.from_wire(dict(row)) for row in rows]


class SQLAgentRunSuspensionRepository:
    """Implementation of the conditional run-snapshot repository."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._sessions = sessions
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def save(self, row: AgentRunSuspension | None) -> None:
        if row is None or row.assistant_message_id == "":
            raise ValueError("agent run suspension requires an assistant message id")
        now = self._clock()
        if row.created_at == datetime.min.replace(tzinfo=timezone.utc):
            row.created_at = now
        row.updated_at = now
        values = _suspension_values(row)
        try:
            with self._sessions() as session, session.begin():
                dialect = session.bind.dialect.name if session.bind is not None else ""
                if dialect == "postgresql":
                    statement = postgres_insert(agent_run_suspensions).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[agent_run_suspensions.c.assistant_message_id],
                        set_={
                            key: getattr(statement.excluded, key)
                            for key in (
                                "tenant_id",
                                "session_id",
                                "prompt_id",
                                "snapshot_version",
                                "snapshot",
                                "updated_at",
                            )
                        },
                    )
                elif dialect == "sqlite":
                    statement = sqlite_insert(agent_run_suspensions).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[agent_run_suspensions.c.assistant_message_id],
                        set_={
                            key: getattr(statement.excluded, key)
                            for key in (
                                "tenant_id",
                                "session_id",
                                "prompt_id",
                                "snapshot_version",
                                "snapshot",
                                "updated_at",
                            )
                        },
                    )
                else:
                    raise ValueError(f"unsupported SQL dialect for suspension upsert: {dialect}")
                session.execute(statement)
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise AgentPromptRepositoryError("save agent run suspension") from exc

    def get(self, assistant_message_id: str) -> AgentRunSuspension | None:
        try:
            with self._sessions() as session:
                result = session.execute(
                    select(agent_run_suspensions).where(
                        agent_run_suspensions.c.assistant_message_id == assistant_message_id
                    )
                )
                row = result.mappings().first()
        except Exception as exc:
            raise AgentPromptRepositoryError("get agent run suspension") from exc
        return AgentRunSuspension.from_wire(dict(row)) if row is not None else None

    def delete(self, assistant_message_id: str, prompt_id: str) -> None:
        try:
            with self._sessions() as session, session.begin():
                session.execute(
                    delete(agent_run_suspensions).where(
                        agent_run_suspensions.c.assistant_message_id == assistant_message_id,
                        agent_run_suspensions.c.prompt_id == prompt_id,
                    )
                )
        except Exception as exc:
            raise AgentPromptRepositoryError("delete agent run suspension") from exc


def _prompt_values(row: AgentPrompt) -> dict[str, Any]:
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "user_id": row.user_id,
        "session_id": row.session_id,
        "assistant_message_id": row.assistant_message_id,
        "request_id": row.request_id,
        "kind": row.kind,
        "tool_call_id": row.tool_call_id,
        "suspendable": row.suspendable,
        "request": row.request,
        "response": row.response,
        "status": row.status,
        "close_reason": row.close_reason,
        "resolved_by": row.resolved_by,
        "resolved_at": row.resolved_at,
        "owner_instance": row.owner_instance,
        "lease_until": row.lease_until,
        "expires_at": row.expires_at,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _suspension_values(row: AgentRunSuspension) -> dict[str, Any]:
    return {
        "assistant_message_id": row.assistant_message_id,
        "tenant_id": row.tenant_id,
        "session_id": row.session_id,
        "prompt_id": row.prompt_id,
        "snapshot_version": row.snapshot_version,
        "snapshot": row.snapshot,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _grant_values(row: AgentGrant) -> dict[str, Any]:
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "user_id": row.user_id,
        "scope": row.scope,
        "scope_id": row.scope_id,
        "grant_key": row.grant_key,
        "label": row.label,
        "binding_hash": row.binding_hash,
        "risk": row.risk,
        "prompt_id": row.prompt_id,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "last_used_at": row.last_used_at,
        "expires_at": row.expires_at,
        "revoked_at": row.revoked_at,
    }


def _grant_update_values(excluded, now: datetime) -> dict[str, Any]:
    return {
        "label": excluded.label,
        "binding_hash": excluded.binding_hash,
        "risk": excluded.risk,
        "prompt_id": excluded.prompt_id,
        "created_at": excluded.created_at,
        "updated_at": now,
        "last_used_at": None,
        "expires_at": excluded.expires_at,
        "revoked_at": None,
    }
