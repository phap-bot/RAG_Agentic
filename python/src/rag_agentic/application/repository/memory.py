"""Tenant-scoped memory reads ported from Go's memory repository."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence
import uuid

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    JSON,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    and_,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.models.memory import (
    MEMORY_ORIGIN_EXPLICIT,
    MEMORY_STATUS_ACTIVE,
    RESIDENT_MEMORY_KINDS,
    MemoryExtractionState,
    MemoryItem,
    MemoryScope,
    MemorySubject,
)

metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")

memory_subjects = Table(
    "memory_subjects",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("enabled", Boolean, nullable=False, default=True),
    Column("block_text", Text, nullable=False, default=""),
    Column("block_updated_at", DateTime(timezone=True)),
    Column("item_count", Integer, nullable=False, default=0),
    Column("last_extracted_at", DateTime(timezone=True)),
    Column("extract_cursor", DateTime(timezone=True)),
    Column("extraction_state", _json_type),
    Column("extract_scheduled_at", DateTime(timezone=True)),
    Column("consolidated_at", DateTime(timezone=True)),
    Column("forced_consolidated_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    UniqueConstraint("tenant_id", "subject_id", name="idx_memory_subjects_scope"),
)

memory_items = Table(
    "memory_items",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("kind", String(32), nullable=False),
    Column("content", Text, nullable=False),
    Column("topic", String(255), nullable=False, default=""),
    Column("normalized_key", String(255), nullable=False, default=""),
    Column("importance", Integer, nullable=False, default=3),
    Column("origin", String(16), nullable=False, default="extracted"),
    Column("status", String(16), nullable=False, default="active"),
    Column("source_session_id", String(36)),
    Column("source_message_id", String(36)),
    Column("valid_from", DateTime(timezone=True), nullable=False),
    Column("invalid_at", DateTime(timezone=True)),
    Column("expires_at", DateTime(timezone=True)),
    Column("replaces_id", String(36), nullable=False, default=""),
    Column("superseded_by", String(36)),
    Column("last_used_at", DateTime(timezone=True)),
    Column("use_count", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
)
Index("idx_memory_items_scope", memory_items.c.tenant_id, memory_items.c.subject_id, memory_items.c.status)
Index("idx_memory_items_key", memory_items.c.tenant_id, memory_items.c.subject_id, memory_items.c.normalized_key)


class MemoryGenerationChangedError(RuntimeError):
    """A clear or disable advanced the subject fence during a memory write."""


class MemorySubjectNotFoundError(LookupError):
    """A fenced memory write targeted a subject that no longer exists."""


class MemoryRepository:
    """SQL adapter that applies tenant+subject scope to every operation."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_subject(self, scope: MemoryScope) -> MemorySubject | None:
        self._require_scope(scope)
        statement = select(memory_subjects).where(
            memory_subjects.c.tenant_id == scope.tenant_id,
            memory_subjects.c.subject_id == scope.subject_id,
        )
        with self._sessions() as session:
            row = session.execute(statement).mappings().first()
        return _subject(row) if row is not None else None

    def ensure_subject(self, scope: MemoryScope) -> MemorySubject:
        """Create the subject once under its unique scope, then return its row."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        values = {
            "id": str(uuid.uuid4()),
            "tenant_id": scope.tenant_id,
            "subject_id": scope.subject_id,
            "enabled": True,
            "block_text": "",
            "item_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        with self._sessions() as session:
            with session.begin():
                dialect = session.get_bind().dialect.name
                if dialect == "sqlite":
                    statement = sqlite_insert(memory_subjects).values(**values).on_conflict_do_nothing(
                        index_elements=[memory_subjects.c.tenant_id, memory_subjects.c.subject_id]
                    )
                elif dialect == "postgresql":
                    statement = pg_insert(memory_subjects).values(**values).on_conflict_do_nothing(
                        index_elements=[memory_subjects.c.tenant_id, memory_subjects.c.subject_id]
                    )
                elif dialect in {"mysql", "mariadb"}:
                    statement = mysql_insert(memory_subjects).values(**values).on_duplicate_key_update(
                        id=memory_subjects.c.id
                    )
                else:
                    statement = insert(memory_subjects).values(**values)
                    # Other dialects use a nested transaction so a concurrent
                    # unique-key winner does not poison the outer transaction.
                    try:
                        with session.begin_nested():
                            session.execute(statement)
                    except Exception as exc:
                        if not isinstance(exc, IntegrityError):
                            raise
                if dialect in {"sqlite", "postgresql", "mysql", "mariadb"}:
                    session.execute(statement)
                row = session.execute(
                    select(memory_subjects).where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                ).mappings().first()
                if row is None:
                    raise RuntimeError("memory subject vanished after upsert")
                result = _subject(row)
        return result

    def update_subject_enabled(self, scope: MemoryScope, enabled: bool) -> None:
        """Opt out by advancing the generation and clearing a stale lease."""
        self.ensure_subject(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                row = session.execute(
                    select(memory_subjects)
                    .where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                    .with_for_update()
                ).mappings().first()
                if row is None:
                    raise MemorySubjectNotFoundError("memory subject not found")
                values: dict[str, object] = {"enabled": enabled, "updated_at": now}
                if bool(row["enabled"]) and not enabled:
                    values["extraction_state"] = {
                        "generation": str(uuid.uuid4()),
                        "lease_id": "",
                        "lease_until": None,
                    }
                    values["extract_scheduled_at"] = None
                session.execute(
                    update(memory_subjects)
                    .where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                    .values(**values)
                )

    def update_subject_block(self, scope: MemoryScope, block: str, item_count: int) -> None:
        """Store rendered resident context, enforcing a supplied clear fence."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                if scope.generation is not None:
                    row = session.execute(
                        select(memory_subjects)
                        .where(
                            memory_subjects.c.tenant_id == scope.tenant_id,
                            memory_subjects.c.subject_id == scope.subject_id,
                        )
                        .with_for_update()
                    ).mappings().first()
                    if row is None:
                        raise MemorySubjectNotFoundError("memory subject not found")
                    state = _extraction_state(row["extraction_state"])
                    if state.generation != scope.generation:
                        raise MemoryGenerationChangedError("memory generation changed")
                session.execute(
                    update(memory_subjects)
                    .where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                    .values(
                        block_text=block,
                        block_updated_at=now,
                        item_count=item_count,
                        updated_at=now,
                    )
                )

    def list_active_by_kinds(
        self, scope: MemoryScope, kinds: Sequence[str], limit: int = 0
    ) -> list[MemoryItem]:
        self._require_scope(scope)
        if not kinds:
            return []
        now = datetime.now(timezone.utc)
        statement = (
            select(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.status == MEMORY_STATUS_ACTIVE,
                memory_items.c.kind.in_(tuple(kinds)),
                or_(memory_items.c.expires_at.is_(None), memory_items.c.expires_at > now),
            )
            .order_by(memory_items.c.importance.desc(), memory_items.c.valid_from.desc())
        )
        if limit > 0:
            statement = statement.limit(limit)
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_item(row) for row in rows]

    def list_active_resident(self, scope: MemoryScope, limit: int = 0) -> list[MemoryItem]:
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        statement = (
            select(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.status == MEMORY_STATUS_ACTIVE,
                or_(
                    memory_items.c.kind.in_(RESIDENT_MEMORY_KINDS),
                    memory_items.c.origin == MEMORY_ORIGIN_EXPLICIT,
                ),
                or_(memory_items.c.expires_at.is_(None), memory_items.c.expires_at > now),
            )
            .order_by(memory_items.c.importance.desc(), memory_items.c.valid_from.desc())
        )
        if limit > 0:
            statement = statement.limit(limit)
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_item(row) for row in rows]

    def list_items(
        self, scope: MemoryScope, *, status: str = "", limit: int = 50, offset: int = 0
    ) -> tuple[list[MemoryItem], int]:
        self._require_scope(scope)
        filters = [
            memory_items.c.tenant_id == scope.tenant_id,
            memory_items.c.subject_id == scope.subject_id,
        ]
        if status:
            filters.append(memory_items.c.status == status)
        predicate = and_(*filters)
        total_statement = select(func.count()).select_from(memory_items).where(predicate)
        if limit <= 0:
            limit = 50
        statement = (
            select(memory_items)
            .where(predicate)
            .order_by(memory_items.c.valid_from.desc(), memory_items.c.id.desc())
            .limit(limit)
            .offset(max(0, offset))
        )
        with self._sessions() as session:
            total = int(session.execute(total_statement).scalar_one())
            rows = session.execute(statement).mappings().all()
        return [_item(row) for row in rows], total

    @staticmethod
    def _require_scope(scope: MemoryScope) -> None:
        if not scope.valid:
            raise ValueError("memory scope requires a positive tenant and subject id")


def _subject(row: object) -> MemorySubject:
    return MemorySubject(
        id=str(row["id"]),
        tenant_id=int(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        enabled=bool(row["enabled"]),
        block_text=str(row["block_text"] or ""),
        item_count=int(row["item_count"] or 0),
        extract_cursor=row["extract_cursor"],
        extraction_state=_extraction_state(row["extraction_state"]),
        extract_scheduled_at=row["extract_scheduled_at"],
    )


def _extraction_state(value: object) -> MemoryExtractionState:
    if isinstance(value, dict):
        lease_until = value.get("lease_until")
        if isinstance(lease_until, str):
            try:
                lease_until = datetime.fromisoformat(lease_until.replace("Z", "+00:00"))
            except ValueError:
                lease_until = None
        return MemoryExtractionState(
            generation=str(value.get("generation") or ""),
            lease_id=str(value.get("lease_id") or ""),
            lease_until=lease_until if isinstance(lease_until, datetime) else None,
        )
    return MemoryExtractionState()


def _item(row: object) -> MemoryItem:
    return MemoryItem(
        id=str(row["id"]),
        tenant_id=int(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        kind=str(row["kind"]),
        content=str(row["content"]),
        topic=str(row["topic"] or ""),
        normalized_key=str(row["normalized_key"] or ""),
        importance=int(row["importance"] or 0),
        origin=str(row["origin"] or ""),
        status=str(row["status"] or ""),
        source_session_id=row["source_session_id"],
        source_message_id=row["source_message_id"],
        valid_from=row["valid_from"],
        invalid_at=row["invalid_at"],
        expires_at=row["expires_at"],
        replaces_id=str(row["replaces_id"] or ""),
        superseded_by=row["superseded_by"],
        last_used_at=row["last_used_at"],
        use_count=int(row["use_count"] or 0),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


__all__ = [
    "MemoryGenerationChangedError",
    "MemoryRepository",
    "MemorySubjectNotFoundError",
    "memory_items",
    "memory_subjects",
    "metadata",
]
