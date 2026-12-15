"""SQLAlchemy persistence for durable, version-fenced agent collaboration."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from threading import Event

from sqlalchemy import BigInteger, Column, DateTime, Index, String, Table, Text, select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.agent_collaboration import CollaborationGroup, CollaborationMember, CollaborationScope

logger = logging.getLogger(__name__)

MAX_AGGREGATE_BYTES = 32 << 20
COLLABORATION_HORIZON = timedelta(hours=1)
MAX_CHANGE_ATTEMPTS = 60
_COMPACTED_RESULT = (
    '{"result":{"error":"collaboration history limit reached; '
    'the complete result is in the child conversation"}}'
)


class CollaborationStoreError(RuntimeError):
    """Base class for collaboration persistence errors."""


class CollaborationConflict(CollaborationStoreError):
    """The aggregate revision or an execution lease changed concurrently."""


class CollaborationClosed(CollaborationStoreError):
    """The group no longer accepts new work."""


class CollaborationScopeError(CollaborationStoreError):
    """The requested tenant/user/session scope does not own this group."""


class CollaborationHistoryLimit(CollaborationStoreError):
    """The aggregate reached its bounded storage limit."""


class _MutationFailure(Exception):
    def __init__(self, cause: Exception) -> None:
        super().__init__(str(cause))
        self.cause = cause


collaborations = Table(
    "agent_collaborations",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("user_id", String(64), nullable=False),
    Column("session_id", String(36), nullable=False),
    Column("status", String(32), nullable=False),
    Column("version", BigInteger, nullable=False),
    Column("data", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
Index("idx_agent_collaborations_status", collaborations.c.status, collaborations.c.updated_at)
Index(
    "idx_agent_collaborations_owner",
    collaborations.c.tenant_id, collaborations.c.user_id, collaborations.c.session_id,
)
Index(
    "idx_agent_collaborations_active_parent",
    collaborations.c.tenant_id, collaborations.c.user_id, collaborations.c.session_id,
    unique=True,
    sqlite_where=collaborations.c.status.in_(["active", "cancelling"]),
    postgresql_where=collaborations.c.status.in_(["active", "cancelling"]),
)


def _json_bytes(group: CollaborationGroup) -> bytes:
    wire = group.to_storage_wire()
    if group.requests is not None:
        wire["Requests"] = dict(sorted(group.requests.items()))
    encoded = json.dumps(wire, ensure_ascii=False, separators=(",", ":"))
    # Go's encoding/json escapes HTML-sensitive characters and JavaScript line separators.
    encoded = (encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
               .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    return encoded.encode("utf-8")


def _decode_group(raw: str, revision: int) -> CollaborationGroup:
    try:
        value = json.loads(raw)
        return CollaborationGroup.from_storage_wire(value, revision=revision)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CollaborationStoreError("decode collaboration aggregate") from exc


def _cancel_group(group: CollaborationGroup) -> None:
    group.cancel()


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + "\n[truncated; full result is in the child conversation]"


def _compact_closed(group: CollaborationGroup) -> None:
    group.parent_wait = None
    for member in group.members or []:
        member.mail = []
        for run in member.runs or []:
            run.result.answer = ""
            run.result.evidence = ""
            run.query = _truncate(run.query, 2000)
    for event in group.events or []:
        if len(event.content.encode("utf-8")) <= 4096:
            continue
        if event.content.startswith('{"result"'):
            event.content = _COMPACTED_RESULT
        else:
            event.content = _truncate(event.content, 2000)


class SQLAgentCollaborationStore:
    """Single-document aggregate store with optimistic version checks.

    Mutation callbacks may be invoked again after a database race. They must
    only update the supplied group and must not perform external side effects.
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        clock: Callable[[], datetime] | None = None,
        on_status: Callable[[CollaborationGroup], None] | None = None,
        max_aggregate_bytes: int = MAX_AGGREGATE_BYTES,
    ) -> None:
        if max_aggregate_bytes < 1:
            raise ValueError("max aggregate size must be positive")
        self._sessions = sessions
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.on_status = on_status
        self.max_aggregate_bytes = max_aggregate_bytes

    def ensure(self, scope: CollaborationScope, members: list[CollaborationMember] | None = None) -> None:
        if not scope.id or not scope.session_id or not scope.user_id or scope.tenant_id == 0:
            raise CollaborationScopeError("collaboration is outside the caller's scope")
        now = self._clock()
        group = CollaborationGroup(
            scope=scope, status="active", members=members, requests={}, deadline=now + COLLABORATION_HORIZON,
        )
        values = {
            "id": scope.id, "tenant_id": scope.tenant_id, "user_id": scope.user_id,
            "session_id": scope.session_id, "status": group.status, "version": 1,
            "data": _json_bytes(group).decode("utf-8"), "updated_at": now,
        }
        try:
            with self._sessions() as session, session.begin():
                dialect = session.bind.dialect.name if session.bind is not None else ""
                if dialect == "sqlite":
                    statement = sqlite_insert(collaborations).values(**values).on_conflict_do_nothing(index_elements=[collaborations.c.id])
                elif dialect == "postgresql":
                    statement = postgres_insert(collaborations).values(**values).on_conflict_do_nothing(index_elements=[collaborations.c.id])
                else:
                    raise ValueError(f"unsupported SQL dialect for collaboration store: {dialect}")
                session.execute(statement)
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise CollaborationStoreError("ensure collaboration") from exc
        # Reading after insert also verifies that an existing ID belongs to this exact scope.
        self.read(scope)

    def read(self, scope: CollaborationScope) -> CollaborationGroup:
        try:
            with self._sessions() as session:
                row = session.execute(select(collaborations).where(
                    collaborations.c.id == scope.id,
                    collaborations.c.tenant_id == scope.tenant_id,
                    collaborations.c.user_id == scope.user_id,
                    collaborations.c.session_id == scope.session_id,
                )).mappings().first()
        except Exception as exc:
            raise CollaborationStoreError("read collaboration") from exc
        if row is None:
            raise CollaborationScopeError("collaboration is outside the caller's scope")
        return _decode_group(row["data"], row["version"])

    def change(
        self,
        scope: CollaborationScope,
        mutate: Callable[[CollaborationGroup], None],
        *,
        parent_owner: str | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        force_close = False
        for attempt in range(MAX_CHANGE_ATTEMPTS):
            if cancellation_event is not None and cancellation_event.is_set():
                raise CollaborationStoreError("collaboration change canceled")
            try:
                with self._sessions() as session, session.begin():
                    row = session.execute(select(collaborations).where(
                        collaborations.c.id == scope.id,
                        collaborations.c.tenant_id == scope.tenant_id,
                        collaborations.c.user_id == scope.user_id,
                        collaborations.c.session_id == scope.session_id,
                    )).mappings().first()
                    if row is None:
                        raise CollaborationScopeError("collaboration is outside the caller's scope")
                    group = _decode_group(row["data"], row["version"])
                    before = group.status_view().to_wire()
                    before_revision = group.revision
                    old_parent_message = group.parent_message_id
                    if force_close:
                        if group.status == "active":
                            _cancel_group(group)
                    else:
                        if parent_owner is not None and (
                            group.parent_owner != parent_owner or self._clock() > group.parent_lease
                        ):
                            raise CollaborationConflict("collaboration changed; refresh its state")
                        try:
                            mutate(group)
                        except Exception as exc:
                            raise _MutationFailure(exc) from exc

                    payload = _json_bytes(group)
                    if len(payload) > self.max_aggregate_bytes:
                        if group.status == "active" and not force_close:
                            force_close = True
                            continue
                        _compact_closed(group)
                        payload = _json_bytes(group)
                        if len(payload) > self.max_aggregate_bytes:
                            raise CollaborationHistoryLimit("collaboration history limit reached")

                    if payload.decode("utf-8") == row["data"] and group.status == row["status"]:
                        if force_close:
                            raise CollaborationHistoryLimit("collaboration history limit reached")
                        return
                    now = self._clock()
                    result = session.execute(update(collaborations).where(
                        collaborations.c.id == row["id"], collaborations.c.version == row["version"],
                    ).values(
                        data=payload.decode("utf-8"), status=group.status,
                        version=row["version"] + 1, updated_at=now,
                    ))
                    if result.rowcount != 1:
                        continue
                    group.revision = row["version"] + 1
                    after = group.status_view().to_wire()
                    after["revision"] = before_revision
                    publish_status = old_parent_message != group.parent_message_id or before != after

                # The update is committed before observer code runs, and callback failures do not undo it.
                if publish_status and self.on_status is not None:
                    try:
                        self.on_status(group)
                    except Exception:
                        logger.warning("collaboration status callback failed", exc_info=True)
                if force_close:
                    raise CollaborationHistoryLimit("collaboration history limit reached")
                return
            except (CollaborationConflict, CollaborationClosed, CollaborationScopeError, CollaborationHistoryLimit):
                raise
            except _MutationFailure as exc:
                raise exc.cause
            except OperationalError as exc:
                message = str(exc).lower()
                if "locked" not in message and "busy" not in message:
                    raise CollaborationStoreError("change collaboration") from exc
            except Exception as exc:
                raise CollaborationStoreError("change collaboration") from exc
            delay_ms = min(attempt + 1, 20)
            if cancellation_event is not None and cancellation_event.wait(delay_ms / 1000):
                raise CollaborationStoreError("collaboration change canceled")
            if cancellation_event is None:
                time.sleep(delay_ms / 1000)
        raise CollaborationConflict("collaboration changed; refresh its state")

    def pending(self) -> list[CollaborationScope]:
        try:
            with self._sessions() as session:
                rows = session.execute(select(
                    collaborations.c.tenant_id, collaborations.c.user_id,
                    collaborations.c.session_id, collaborations.c.id,
                ).where(collaborations.c.status.in_(["active", "cancelling"])).order_by(
                    collaborations.c.updated_at,
                )).mappings().all()
        except Exception as exc:
            raise CollaborationStoreError("list pending collaborations") from exc
        return [CollaborationScope(
            tenant_id=row["tenant_id"], user_id=row["user_id"],
            session_id=row["session_id"], id=row["id"],
        ) for row in rows]

    def active_for_parent(self, scope: CollaborationScope) -> CollaborationScope | None:
        """Find the active aggregate for this tenant/user/session owner."""
        try:
            with self._sessions() as session:
                row = session.execute(select(collaborations.c.id).where(
                    collaborations.c.tenant_id == scope.tenant_id,
                    collaborations.c.user_id == scope.user_id,
                    collaborations.c.session_id == scope.session_id,
                    collaborations.c.status == "active",
                ).order_by(collaborations.c.updated_at.desc()).limit(1)).first()
        except Exception as exc:
            raise CollaborationStoreError("find active collaboration") from exc
        if row is None:
            return None
        return CollaborationScope(
            tenant_id=scope.tenant_id, user_id=scope.user_id,
            session_id=scope.session_id, id=row[0],
        )

    def latest_for_parent(self, scope: CollaborationScope) -> CollaborationGroup | None:
        """Read the newest prior aggregate, regardless of terminal status."""
        try:
            with self._sessions() as session:
                row = session.execute(select(
                    collaborations.c.data, collaborations.c.version,
                ).where(
                    collaborations.c.tenant_id == scope.tenant_id,
                    collaborations.c.user_id == scope.user_id,
                    collaborations.c.session_id == scope.session_id,
                    collaborations.c.id != scope.id,
                ).order_by(collaborations.c.updated_at.desc()).limit(1)).mappings().first()
        except Exception as exc:
            raise CollaborationStoreError("find prior collaboration") from exc
        if row is None:
            return None
        return _decode_group(row["data"], row["version"])
