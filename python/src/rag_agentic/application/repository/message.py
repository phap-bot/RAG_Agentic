"""Message reads shared by Python backend units."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Sequence
import uuid

from sqlalchemy import BigInteger, Boolean, Column, DateTime, JSON, MetaData, String, Table, Text, insert, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.models.memory import MemoryMessageCursor, MemoryTranscriptMessage
from rag_agentic.models.conversation_search import ConversationSearchMessage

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
    Column("knowledge_id", String(36), nullable=False, default=""),
    Column("knowledge_references", _json_type, nullable=False, default=list),
    Column("mentioned_items", _json_type, nullable=False, default=list),
    Column("images", _json_type, nullable=False, default=list),
    Column("attachments", _json_type, nullable=False, default=list),
    Column("channel", String(50), nullable=False, default=""),
    Column("execution_context", _json_type, nullable=False, default=dict),
    Column("is_completed", Boolean, nullable=False, default=False),
    Column("is_fallback", Boolean, nullable=False, default=False),
    Column("run_state", String(32), nullable=False, default=""),
    Column("agent_steps", _json_type),
    Column("agent_duration_ms", BigInteger, nullable=False, default=0),
    Column("usage", _json_type),
    Column("model_id", String(64), nullable=False, default=""),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)
sessions = Table(
    "sessions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("title", String(255)),
    Column("kind", String(32), nullable=False, default=""),
    Column("user_id", String(512)),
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
    mentioned_items: tuple[Mapping[str, object], ...] = ()
    images: tuple[Mapping[str, object], ...] = ()
    attachments: tuple[Mapping[str, object], ...] = ()
    channel: str = ""
    execution_context: Mapping[str, object] | None = None
    knowledge_id: str = ""
    agent_steps: tuple[Mapping[str, object], ...] = ()
    agent_duration_ms: int = 0
    usage: Mapping[str, object] | None = None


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
            mentioned_items=tuple(message.mentioned_items),
            images=tuple(message.images),
            attachments=tuple(message.attachments),
            channel=message.channel,
            execution_context=dict(message.execution_context or {}),
            is_completed=message.is_completed,
            is_fallback=message.is_fallback,
            run_state=message.run_state,
            model_id=message.model_id,
            knowledge_id=message.knowledge_id,
            agent_steps=tuple(message.agent_steps),
            agent_duration_ms=max(0, message.agent_duration_ms),
            usage=dict(message.usage) if message.usage is not None else None,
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

    def update_message_knowledge_id(self, message_id: str, knowledge_id: str) -> bool:
        """Link a persisted message to its chat-history KB document."""
        if not message_id:
            return False
        with self._sessions() as session:
            with session.begin():
                result = session.execute(
                    update(messages)
                    .where(messages.c.id == message_id, messages.c.deleted_at.is_(None))
                    .values(knowledge_id=knowledge_id or "")
                )
        return bool(result.rowcount)

    def get_messages_by_knowledge_ids(
        self, knowledge_ids: Sequence[str]
    ) -> list[ConversationSearchMessage]:
        """Resolve live indexed KB documents back to their source messages."""
        unique_ids = tuple(dict.fromkeys(knowledge_id for knowledge_id in knowledge_ids if knowledge_id))
        if not unique_ids:
            return []
        statement = (
            select(
                messages.c.id,
                messages.c.session_id,
                sessions.c.title.label("session_title"),
                messages.c.request_id,
                messages.c.role,
                messages.c.content,
                messages.c.created_at,
                messages.c.knowledge_id,
            )
            .select_from(messages.join(sessions, sessions.c.id == messages.c.session_id))
            .where(
                messages.c.knowledge_id.in_(unique_ids),
                messages.c.deleted_at.is_(None),
                sessions.c.deleted_at.is_(None),
            )
            .order_by(messages.c.created_at.desc(), messages.c.id.desc())
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_conversation_search_message(row) for row in rows]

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

    def search_messages_by_keyword(
        self, tenant_id: int, owner_id: str, query: str, limit: int
    ) -> list[ConversationSearchMessage]:
        """Search literal message text only inside live personal sessions."""
        if tenant_id <= 0 or not owner_id or not query.strip() or limit <= 0:
            return []
        escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        statement = (
            select(
                messages.c.id,
                messages.c.session_id,
                sessions.c.title.label("session_title"),
                messages.c.request_id,
                messages.c.role,
                messages.c.content,
                messages.c.created_at,
                messages.c.knowledge_id,
            )
            .select_from(messages.join(sessions, sessions.c.id == messages.c.session_id))
            .where(
                messages.c.deleted_at.is_(None),
                sessions.c.deleted_at.is_(None),
                sessions.c.tenant_id == tenant_id,
                sessions.c.kind == "",
                or_(sessions.c.user_id == owner_id, sessions.c.user_id.is_(None), sessions.c.user_id == ""),
                messages.c.content.ilike(f"%{escaped}%", escape="\\"),
            )
            .order_by(messages.c.created_at.desc(), messages.c.id.desc())
            .limit(limit)
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [
            _conversation_search_message(row)
            for row in rows
        ]

    def owned_session_ids(
        self, tenant_id: int, owner_id: str, session_ids: Sequence[str]
    ) -> set[str]:
        """Re-check vector and keyword results against the caller's session scope."""
        if tenant_id <= 0 or not owner_id or not session_ids:
            return set()
        statement = select(sessions.c.id).where(
            sessions.c.tenant_id == tenant_id,
            sessions.c.kind == "",
            sessions.c.deleted_at.is_(None),
            sessions.c.id.in_(tuple(dict.fromkeys(session_ids))),
            or_(sessions.c.user_id == owner_id, sessions.c.user_id.is_(None), sessions.c.user_id == ""),
        )
        with self._sessions() as session:
            return {str(row[0]) for row in session.execute(statement).all()}

    def get_messages_by_request_ids(
        self, session_id: str, request_ids: Sequence[str]
    ) -> list[ConversationSearchMessage]:
        """Load Q&A partners inside one already-authorized personal session."""
        unique_ids = tuple(dict.fromkeys(request_id for request_id in request_ids if request_id))
        if not session_id or not unique_ids:
            return []
        statement = (
            select(
                messages.c.id,
                messages.c.session_id,
                sessions.c.title.label("session_title"),
                messages.c.request_id,
                messages.c.role,
                messages.c.content,
                messages.c.created_at,
                messages.c.knowledge_id,
            )
            .select_from(messages.join(sessions, sessions.c.id == messages.c.session_id))
            .where(
                messages.c.session_id == session_id,
                messages.c.request_id.in_(unique_ids),
                messages.c.deleted_at.is_(None),
                sessions.c.deleted_at.is_(None),
                sessions.c.kind == "",
            )
            .order_by(messages.c.created_at.asc(), messages.c.id.asc())
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_conversation_search_message(row) for row in rows]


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
        "knowledge_id": message.knowledge_id,
        "knowledge_references": [dict(reference) for reference in message.knowledge_references],
        "mentioned_items": [
            _safe_record(item, _MENTION_FIELDS) for item in message.mentioned_items
        ],
        "images": [_safe_record(image, _IMAGE_FIELDS) for image in message.images],
        "attachments": [
            _safe_record(attachment, _ATTACHMENT_FIELDS)
            for attachment in message.attachments
        ],
        "channel": message.channel,
        "execution_context": _safe_record(
            message.execution_context or {}, _EXECUTION_CONTEXT_FIELDS
        ),
        "is_completed": message.is_completed,
        "is_fallback": message.is_fallback,
        "run_state": message.run_state,
        "agent_steps": [dict(step) for step in message.agent_steps],
        "agent_duration_ms": max(0, message.agent_duration_ms),
        "usage": dict(message.usage) if message.usage is not None else None,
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
        mentioned_items=tuple(
            dict(item) for item in (row["mentioned_items"] or []) if isinstance(item, Mapping)
        ),
        images=tuple(
            dict(image) for image in (row["images"] or []) if isinstance(image, Mapping)
        ),
        attachments=tuple(
            dict(attachment)
            for attachment in (row["attachments"] or [])
            if isinstance(attachment, Mapping)
        ),
        channel=str(row["channel"] or ""),
        execution_context=(
            dict(row["execution_context"])
            if isinstance(row["execution_context"], Mapping)
            else {}
        ),
        knowledge_id=str(row["knowledge_id"] or ""),
        is_completed=bool(row["is_completed"]),
        is_fallback=bool(row["is_fallback"]),
        run_state=str(row["run_state"] or ""),
        agent_steps=tuple(
            dict(step) for step in (row["agent_steps"] or []) if isinstance(step, Mapping)
        ),
        agent_duration_ms=max(0, int(row["agent_duration_ms"] or 0)),
        usage=dict(row["usage"]) if isinstance(row["usage"], Mapping) else None,
        model_id=str(row["model_id"] or ""),
        created_at=_cursor_time(row["created_at"]),
        updated_at=_cursor_time(row["updated_at"]),
    )


def _conversation_search_message(row: object) -> ConversationSearchMessage:
    created_at = row["created_at"]
    return ConversationSearchMessage(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        session_title=str(row["session_title"] or ""),
        request_id=str(row["request_id"] or ""),
        role=str(row["role"]),
        content=str(row["content"] or ""),
        created_at=_cursor_time(created_at),
        knowledge_id=str(row["knowledge_id"] or ""),
    )


_MENTION_FIELDS = frozenset(
    {"id", "name", "type", "kb_type", "kb_id", "kb_name", "service_id", "skill_name"}
)
_IMAGE_FIELDS = frozenset({"url", "caption"})
_EXECUTION_CONTEXT_FIELDS = frozenset(
    {
        "agent_config_hash",
        "question_suggestions",
        "knowledge_base_ids",
        "knowledge_ids",
        "tag_ids",
        "tag_scopes",
        "mcp_service_ids",
        "skill_names",
        "local_browser_enabled",
        "web_search_enabled",
        "locale",
        "suggestion_attribution",
        "langfuse_traceparent",
    }
)
_ATTACHMENT_FIELDS = frozenset(
    {
        "id",
        "file_name",
        "file_type",
        "file_size",
        "content",
        "is_truncated",
        "line_count",
        "content_mode",
        "token_count",
        "selected_chunks",
        "total_chunks",
    }
)


def _safe_record(value: Mapping[str, object], allowed_fields: frozenset[str]) -> dict[str, object]:
    """Keep the persisted wire contract and strip private/transient fields."""
    return {key: item for key, item in value.items() if key in allowed_fields}


__all__ = ["ConversationMessage", "MessageRepository", "messages", "metadata", "sessions"]
