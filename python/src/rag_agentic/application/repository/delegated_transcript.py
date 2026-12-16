"""SQLAlchemy adapter for Go-compatible delegated session transcripts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Integer,
    JSON,
    MetaData,
    String,
    Table,
    Text,
    select,
    update,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationWork
from rag_agentic.agent.engine import AgentTurnResult
from rag_agentic.agent.persist import sanitize_agent_steps_for_storage
from rag_agentic.models.agent_collaboration import DelegatedTranscript


metadata = MetaData()

# These are the shared columns this adapter reads and writes in the existing
# Go-owned tables. The names and defaults follow migrations/versioned; Go stays
# free to add unrelated columns without Python needing to mirror all of them.
sessions = Table(
    "sessions",
    metadata,
    # Existing Go installations have additional columns and constraints.
    # Only columns used here are declared so test databases can use this same
    # mapping while production keeps running its normal migrations.
    Column("id", String(36), primary_key=True),
    Column("tenant_id", Integer, nullable=False),
    Column("title", String(255)),
    Column("kind", String(32), nullable=False, default=""),
    Column("user_id", String(512)),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)

messages = Table(
    "messages",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("session_id", String(36), nullable=False),
    Column("request_id", String(36), nullable=False),
    Column("role", String(50), nullable=False),
    Column("content", Text, nullable=False),
    Column("knowledge_references", JSON, nullable=False, default=list),
    Column("agent_steps", JSON),
    Column("is_completed", Boolean, nullable=False, default=False),
    Column("run_state", String(32), nullable=False, default=""),
    Column("agent_duration_ms", BigInteger, nullable=False, default=0),
    Column("usage", JSON),
    Column("channel", String(50), nullable=False, default=""),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)

message_artifacts = Table(
    "message_artifacts",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("session_id", String(36), nullable=False),
    Column("message_id", String(36), nullable=False),
    Column("position", Integer, nullable=False),
    Column("url", Text, nullable=False, default=""),
    Column("file_name", Text, nullable=False, default=""),
    Column("file_type", String(32), nullable=False, default=""),
    Column("file_size", BigInteger, nullable=False, default=0),
    Column("content_hash", String(64), nullable=False, default=""),
    Column("source_path", Text, nullable=False, default=""),
    Column("mod_time", String(64), nullable=False, default=""),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)


class SQLDelegatedTranscriptStore:
    """Persist child sessions and messages in the repository's shared schema."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def begin_turn(self, work: CollaborationWork) -> DelegatedTranscript:
        transcript = DelegatedTranscript(
            session_id=work.member.session_id,
            user_message_id=str(uuid.uuid4()),
            assistant_message_id=str(uuid.uuid4()),
        )
        now = datetime.now(timezone.utc)
        with self._session_factory.begin() as db:
            self._ensure_delegated_session(db, work, now)
            db.execute(
                messages.insert(),
                [
                    {
                        "id": transcript.user_message_id,
                        "session_id": transcript.session_id,
                        "request_id": work.run.id,
                        "role": "user",
                        "content": work.run.query,
                        "knowledge_references": [],
                        "is_completed": True,
                        "created_at": now,
                        "updated_at": now,
                        "channel": "web",
                    },
                    {
                        "id": transcript.assistant_message_id,
                        "session_id": transcript.session_id,
                        "request_id": work.run.id,
                        "role": "assistant",
                        "content": "",
                        "knowledge_references": [],
                        "is_completed": False,
                        "created_at": now,
                        "updated_at": now,
                        "channel": "web",
                    },
                ],
            )
        return transcript

    def resume_turn(self, work: CollaborationWork) -> DelegatedTranscript:
        transcript = DelegatedTranscript(
            session_id=work.member.session_id,
            user_message_id=work.run.user_message_id,
            assistant_message_id=work.run.message_id,
        )
        with self._session_factory() as db:
            self._require_delegated_session(db, work)
            found = db.execute(
                select(messages.c.id, messages.c.role).where(
                    messages.c.session_id == transcript.session_id,
                    messages.c.id.in_((transcript.user_message_id, transcript.assistant_message_id)),
                )
            ).all()
        roles = {message_id: role for message_id, role in found}
        if (
            roles.get(transcript.user_message_id) != "user"
            or roles.get(transcript.assistant_message_id) != "assistant"
        ):
            raise ValueError("delegated transcript messages are missing or have invalid roles")
        return transcript

    def get_recent_user_messages(self, session_id: str, limit: int) -> list[dict[str, str]]:
        """Return the latest user messages oldest-first, matching Go history queries."""
        if not session_id or limit <= 0:
            return []
        with self._session_factory() as db:
            rows = db.execute(
                select(messages.c.request_id, messages.c.content)
                .where(
                    messages.c.session_id == session_id,
                    messages.c.role == "user",
                    messages.c.deleted_at.is_(None),
                )
                .order_by(messages.c.created_at.desc())
                .limit(limit)
            ).mappings().all()
        return [dict(row) for row in reversed(rows)]

    def finish_turn(
        self,
        work: CollaborationWork,
        transcript: DelegatedTranscript,
        turn: AgentTurnResult | None,
        *,
        suspended: bool,
        error: str = "",
        duration_ms: int = 0,
    ) -> list[dict[str, Any]]:
        if (
            transcript.session_id != work.member.session_id
            or transcript.assistant_message_id != work.run.message_id
            or transcript.user_message_id != work.run.user_message_id
        ):
            raise ValueError("delegated transcript IDs do not match the current run")
        now = datetime.now(timezone.utc)
        with self._session_factory.begin() as db:
            self._require_delegated_session(db, work)
            assistant = db.execute(
                select(messages.c.content).where(
                    messages.c.id == transcript.assistant_message_id,
                    messages.c.session_id == transcript.session_id,
                    messages.c.role == "assistant",
                )
            ).scalar_one_or_none()
            if assistant is None:
                raise ValueError("delegated assistant message does not exist in its session")

            values: dict[str, Any] = {
                "content": assistant or error,
                "is_completed": not suspended,
                "run_state": "awaiting_input" if suspended else "",
                "agent_duration_ms": max(0, duration_ms),
                "updated_at": now,
            }
            if turn is not None:
                state = turn.state
                values.update(
                    content=state.final_answer,
                    knowledge_references=[_wire(item) for item in state.knowledge_refs],
                    agent_steps=[
                        step.to_wire()
                        for step in sanitize_agent_steps_for_storage(turn.completion_steps)
                    ],
                    usage=_usage_wire(state.turn_usage),
                )
            db.execute(
                update(messages)
                .where(
                    messages.c.id == transcript.assistant_message_id,
                    messages.c.session_id == transcript.session_id,
                    messages.c.role == "assistant",
                )
                .values(**values)
            )
            artifacts = db.execute(
                select(
                    message_artifacts.c.url,
                    message_artifacts.c.file_name,
                    message_artifacts.c.file_type,
                    message_artifacts.c.file_size,
                    message_artifacts.c.content_hash,
                    message_artifacts.c.source_path,
                    message_artifacts.c.mod_time,
                    message_artifacts.c.created_at,
                )
                .where(
                    message_artifacts.c.session_id == transcript.session_id,
                    message_artifacts.c.message_id == transcript.assistant_message_id,
                    message_artifacts.c.deleted_at.is_(None),
                )
                .order_by(message_artifacts.c.position.asc())
            ).mappings().all()
        return [
            {
                **dict(artifact),
                "created_at": _timestamp(artifact["created_at"]),
            }
            for artifact in artifacts
        ]

    def _ensure_delegated_session(self, db: Session, work: CollaborationWork, now: datetime) -> None:
        values = {
            "id": work.member.session_id,
            "tenant_id": work.scope.tenant_id,
            "user_id": work.scope.user_id,
            "kind": "agent_delegated",
            "title": work.member.name,
            "created_at": now,
            "updated_at": now,
        }
        dialect = db.bind.dialect.name if db.bind is not None else ""
        if dialect == "postgresql":
            statement = pg_insert(sessions).values(**values).on_conflict_do_nothing(index_elements=["id"])
        elif dialect == "sqlite":
            statement = sqlite_insert(sessions).values(**values).on_conflict_do_nothing(index_elements=["id"])
        elif dialect == "mysql":
            statement = mysql_insert(sessions).values(**values).on_duplicate_key_update(
                id=work.member.session_id
            )
        else:
            existing = db.execute(select(sessions.c.id).where(sessions.c.id == work.member.session_id)).first()
            statement = None if existing else sessions.insert().values(**values)
        if statement is not None:
            db.execute(statement)
        self._require_delegated_session(db, work)

    @staticmethod
    def _require_delegated_session(db: Session, work: CollaborationWork) -> None:
        row = db.execute(
            select(sessions.c.tenant_id, sessions.c.user_id, sessions.c.kind).where(
                sessions.c.id == work.member.session_id,
                sessions.c.deleted_at.is_(None),
            )
        ).first()
        if row is None or (
            row.tenant_id != work.scope.tenant_id
            or row.user_id != work.scope.user_id
            or row.kind != "agent_delegated"
        ):
            raise ValueError("delegated session is outside the member's tenant/user scope")


def _wire(value: Any) -> Any:
    return value.to_wire() if callable(getattr(value, "to_wire", None)) else value


def _usage_wire(value: Any) -> dict[str, Any]:
    return {
        "prompt_tokens": value.prompt_tokens,
        "completion_tokens": value.completion_tokens,
        "total_tokens": value.total_tokens,
        "cached_tokens": value.cached_tokens,
        "cache_read_tokens": value.cache_read_tokens,
        "cache_write_tokens": value.cache_write_tokens,
        "cache_miss_tokens": value.cache_miss_tokens,
        "cache_reported": value.cache_reported,
        "cache_status": value.cache_status,
        "context_token_scale": value.context_token_scale,
    }


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    rendered = value.isoformat()
    return rendered.removesuffix("+00:00") + "Z" if value.utcoffset() == timezone.utc.utcoffset(value) else rendered
