"""Message reads shared by Python backend units."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, MetaData, String, Table, Text, or_, select
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.models.memory import MemoryMessageCursor, MemoryTranscriptMessage

metadata = MetaData()
messages = Table(
    "messages",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("session_id", String(36), nullable=False),
    Column("role", String(50), nullable=False),
    Column("content", Text, nullable=False),
    Column("created_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)


class MessageRepository:
    """Read session messages using the stable cursor used by Go extraction."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def list_session_messages_after_cursor(
        self, session_id: str, cursor: MemoryMessageCursor, limit: int
    ) -> list[MemoryTranscriptMessage]:
        if not session_id:
            return []
        statement = select(
            messages.c.id,
            messages.c.role,
            messages.c.content,
            messages.c.created_at,
        ).where(
            messages.c.session_id == session_id,
            messages.c.deleted_at.is_(None),
        )
        if cursor.at is not None or cursor.id:
            cursor_at = _cursor_time(cursor.at)
            statement = statement.where(
                or_(
                    messages.c.created_at > cursor_at,
                    (messages.c.created_at == cursor_at) & (messages.c.id > cursor.id),
                )
            )
        statement = statement.order_by(messages.c.created_at.asc(), messages.c.id.asc())
        if limit >= 0:
            statement = statement.limit(limit)
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [
            MemoryTranscriptMessage(
                id=str(row["id"]),
                role=str(row["role"]),
                content=str(row["content"]),
                created_at=_cursor_time(row["created_at"]),
            )
            for row in rows
        ]

    def list_session_messages_before_time(
        self, session_id: str, before: datetime, limit: int
    ) -> list[MemoryTranscriptMessage]:
        """Return the latest messages before a time in chronological order."""
        if not session_id or limit <= 0:
            return []
        statement = (
            select(messages.c.id, messages.c.role, messages.c.content, messages.c.created_at)
            .where(
                messages.c.session_id == session_id,
                messages.c.created_at < _cursor_time(before),
                messages.c.deleted_at.is_(None),
            )
            .order_by(messages.c.created_at.desc(), messages.c.id.desc())
            .limit(limit)
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [
            MemoryTranscriptMessage(
                id=str(row["id"]),
                role=str(row["role"]),
                content=str(row["content"]),
                created_at=_cursor_time(row["created_at"]),
            )
            for row in reversed(rows)
        ]


def _cursor_time(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = ["MessageRepository", "messages", "metadata"]
