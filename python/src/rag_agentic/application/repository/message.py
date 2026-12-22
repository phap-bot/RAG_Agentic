"""Message reads shared by Python backend units."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping
import uuid

from sqlalchemy import Boolean, Column, DateTime, JSON, MetaData, String, Table, Text, insert, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.models.memory import MemoryMessageCursor, MemoryTranscriptMessage

metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
messages = Table(
    "messages",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("session_id", String(36), nullable=False),
    Column("role", String(50), nullable=False),
    Column("content", Text, nullable=False),
    Column("request_id", String(36), nullable=False, default=""),
    Column("knowledge_references", _json_type, nullable=False, default=list),
    Column("is_completed", Boolean, nullable=False, default=False),
    Column("is_fallback", Boolean, nullable=False, default=False),
    Column("run_state", String(32), nullable=False, default=""),
    Column("model_id", String(64), nullable=False, default=""),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    """Persisted session message fields used by chat finalization."""

    id: str
    session_id: str
    role: str
    content: str
    request_id: str = ""
    knowledge_references: tuple[Mapping[str, object], ...] = ()
    is_completed: bool = False
    run_state: str = ""
    model_id: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None
    is_fallback: bool = False


class MessageRepository:
    """Persist messages and read transcript windows using stable cursors."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def create_message(self, message: ConversationMessage) -> ConversationMessage:
        now = datetime.now(timezone.utc)
        created_at = _cursor_time(message.created_at) if message.created_at else now
        record = ConversationMessage(
            id=message.id or str(uuid.uuid4()),
            session_id=message.session_id,
            role=message.role,
            content=message.content,
            request_id=message.request_id,
            knowledge_references=tuple(message.knowledge_references),
            is_completed=message.is_completed,
            is_fallback=message.is_fallback,
            run_state=message.run_state,
            model_id=message.model_id,
            created_at=created_at,
            updated_at=_cursor_time(message.updated_at) if message.updated_at else created_at,
        )
        with self._sessions() as session:
            with session.begin():
                session.execute(insert(messages).values(**_message_values(record)))
        return record

    def get_message(self, session_id: str, message_id: str) -> ConversationMessage | None:
        if not session_id or not message_id:
            return None
        with self._sessions() as session:
            row = session.execute(
                select(messages).where(
                    messages.c.id == message_id,
                    messages.c.session_id == session_id,
                    messages.c.deleted_at.is_(None),
                )
            ).mappings().first()
        return _conversation_message(row) if row is not None else None

    def update_message(self, message: ConversationMessage) -> None:
        """Replace the mutable row projection within its session boundary."""
        if not message.id or not message.session_id:
            return
        now = _cursor_time(message.updated_at) if message.updated_at else datetime.now(timezone.utc)
        values = _message_values(message)
        values.pop("id")
        values.pop("created_at")
        values["updated_at"] = now
        with self._sessions() as session:
            with session.begin():
                session.execute(
                    update(messages)
                    .where(
                        messages.c.id == message.id,
                        messages.c.session_id == message.session_id,
                        messages.c.deleted_at.is_(None),
                    )
                    .values(**values)
                )

    def delete_message(self, session_id: str, message_id: str) -> bool:
        """Soft-delete one message inside its owning session boundary."""
        if not session_id or not message_id:
            return False
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                result = session.execute(
                    update(messages)
                    .where(
                        messages.c.id == message_id,
                        messages.c.session_id == session_id,
                        messages.c.deleted_at.is_(None),
                    )
                    .values(deleted_at=now, updated_at=now)
                )
        return bool(result.rowcount)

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


def _message_values(message: ConversationMessage) -> dict[str, object]:
    return {
        "id": message.id,
        "session_id": message.session_id,
        "role": message.role,
        "content": message.content,
        "request_id": message.request_id,
        "knowledge_references": [dict(reference) for reference in message.knowledge_references],
        "is_completed": message.is_completed,
        "is_fallback": message.is_fallback,
        "run_state": message.run_state,
        "model_id": message.model_id,
        "created_at": _cursor_time(message.created_at),
        "updated_at": _cursor_time(message.updated_at or message.created_at),
    }


def _conversation_message(row: object) -> ConversationMessage:
    references = row["knowledge_references"] or []
    return ConversationMessage(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        role=str(row["role"]),
        content=str(row["content"]),
        request_id=str(row["request_id"] or ""),
        knowledge_references=tuple(
            dict(reference) for reference in references if isinstance(reference, Mapping)
        ),
        is_completed=bool(row["is_completed"]),
        is_fallback=bool(row["is_fallback"]),
        run_state=str(row["run_state"] or ""),
        model_id=str(row["model_id"] or ""),
        created_at=_cursor_time(row["created_at"]),
        updated_at=_cursor_time(row["updated_at"]),
    )


__all__ = ["ConversationMessage", "MessageRepository", "messages", "metadata"]
