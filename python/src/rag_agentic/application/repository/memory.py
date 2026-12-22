"""Tenant-scoped memory reads ported from Go's memory repository."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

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
    func,
    or_,
    select,
)
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.models.memory import (
    MEMORY_ORIGIN_EXPLICIT,
    MEMORY_STATUS_ACTIVE,
    RESIDENT_MEMORY_KINDS,
    MemoryItem,
    MemoryScope,
    MemorySubject,
)

metadata = MetaData()

memory_subjects = Table(
    "memory_subjects",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("enabled", Boolean, nullable=False, default=True),
    Column("block_text", Text, nullable=False, default=""),
    Column("item_count", Integer, nullable=False, default=0),
    Column("extract_cursor", DateTime(timezone=True)),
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


class MemoryReadRepository:
    """Read-only SQL adapter that applies tenant+subject scope to every query."""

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
    )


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


__all__ = ["MemoryReadRepository", "memory_items", "memory_subjects", "metadata"]
