"""Tenant-scoped memory persistence ported from Go's memory repository."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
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
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    and_,
    exists,
    func,
    insert,
    inspect,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.memory_embeddings import (
    cosine_similarity,
    decode_embedding,
    encode_embedding,
    usable_embedding,
)
from rag_agentic.models.memory import (
    MEMORY_ORIGIN_EXPLICIT,
    MEMORY_ORIGIN_EXTRACTED,
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_ARCHIVED,
    MEMORY_STATUS_PENDING,
    MEMORY_STATUS_SUPERSEDED,
    MEMORY_DEFAULT_MAX_ITEMS,
    MEMORY_MAX_TOMBSTONES,
    MEMORY_REJECTED_MESSAGE_WINDOW_SECONDS,
    RESIDENT_MEMORY_KINDS,
    MemoryExtractionState,
    MemoryExtractionBatch,
    MemoryExtractionFailure,
    MemoryExtractionSession,
    MemoryItem,
    MemoryDocAffinity,
    MemoryMessageCursor,
    MemoryScope,
    MemorySubject,
    MemoryTombstone,
    MemoryTopicStat,
    memory_fingerprint,
    normalize_topic_key,
)

metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
MAX_MEMORY_PENDING_SESSIONS = 32
MEMORY_DOC_AFFINITY_MIN_HITS = 2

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
    Column("pending_sessions", _json_type),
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

memory_tombstones = Table(
    "memory_tombstones",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("topic", String(255), nullable=False, default=""),
    Column("fingerprint", String(64), nullable=False),
    Column("source_message_id", String(36)),
    Column("created_at", DateTime(timezone=True)),
    UniqueConstraint(
        "tenant_id", "subject_id", "fingerprint", name="idx_mem_tomb_fp"
    ),
)
Index("idx_memory_tombstones_scope", memory_tombstones.c.tenant_id, memory_tombstones.c.subject_id)

memory_topic_stats = Table(
    "memory_topic_stats",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("normalized_key", String(255), nullable=False),
    Column("topic", String(255), nullable=False, default=""),
    Column("aliases", _json_type, nullable=False, default=list),
    Column("hits", Integer, nullable=False, default=0),
    Column("last_seen_at", DateTime(timezone=True)),
    Column("promoted_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    UniqueConstraint(
        "tenant_id", "subject_id", "normalized_key", name="idx_mem_topic_scope"
    ),
)
Index("idx_memory_topics_scope", memory_topic_stats.c.tenant_id, memory_topic_stats.c.subject_id)

memory_extraction_sessions = Table(
    "memory_extraction_sessions",
    metadata,
    Column("tenant_id", BigInteger, primary_key=True),
    Column("subject_id", String(512), primary_key=True),
    Column("session_id", String(36), primary_key=True),
    Column("revision", BigInteger, nullable=False, default=0),
    Column("cursor_at", DateTime(timezone=True)),
    Column("cursor_id", String(36), nullable=False, default=""),
    Column("pending", Boolean, nullable=False, default=False),
    Column("failure_count", Integer, nullable=False, default=0),
    Column("failure_code", String(64), nullable=False, default=""),
    Column("failed_from_at", DateTime(timezone=True)),
    Column("failed_from_id", String(36), nullable=False, default=""),
    Column("failed_to_at", DateTime(timezone=True)),
    Column("failed_to_id", String(36), nullable=False, default=""),
    Column("failed_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
Index(
    "idx_memory_extraction_pending",
    memory_extraction_sessions.c.tenant_id,
    memory_extraction_sessions.c.subject_id,
    memory_extraction_sessions.c.pending,
    memory_extraction_sessions.c.updated_at,
    memory_extraction_sessions.c.session_id,
)

memory_item_embeddings = Table(
    "memory_item_embeddings",
    metadata,
    Column("item_id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("model_id", String(64), nullable=False, default=""),
    Column("dims", Integer, nullable=False, default=0),
    Column("vector", LargeBinary),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
)
Index(
    "idx_mem_emb_scope",
    memory_item_embeddings.c.tenant_id,
    memory_item_embeddings.c.subject_id,
)

memory_doc_affinity = Table(
    "memory_doc_affinity",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("subject_id", String(512), nullable=False),
    Column("knowledge_id", String(36), nullable=False),
    Column("knowledge_base_id", String(36), nullable=False, default=""),
    Column("title", String(512), nullable=False, default=""),
    Column("hits", Integer, nullable=False, default=0),
    Column("last_used_at", DateTime(timezone=True), nullable=False),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    UniqueConstraint(
        "tenant_id",
        "subject_id",
        "knowledge_id",
        name="idx_mem_affinity_scope",
    ),
)
Index(
    "idx_mem_affinity_subject",
    memory_doc_affinity.c.tenant_id,
    memory_doc_affinity.c.subject_id,
)


class MemoryGenerationChangedError(RuntimeError):
    """A clear or disable advanced the subject fence during a memory write."""


class MemorySubjectNotFoundError(LookupError):
    """A fenced memory write targeted a subject that no longer exists."""


class MemoryConflictError(RuntimeError):
    """A requested replacement target is missing, stale, or no longer live."""


class MemoryPreviouslyForgottenError(RuntimeError):
    """A save was suppressed by a durable user rejection tombstone."""


class MemoryItemNotFoundError(LookupError):
    """A scoped item lookup did not find the requested row."""


class MemoryExtractionLeaseLostError(RuntimeError):
    """An extraction worker no longer owns a live subject lease."""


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

    def get_item(self, scope: MemoryScope, item_id: str) -> MemoryItem | None:
        """Read one item only inside its tenant and principal scope."""
        self._require_scope(scope)
        if not item_id:
            return None
        statement = select(memory_items).where(
            memory_items.c.tenant_id == scope.tenant_id,
            memory_items.c.subject_id == scope.subject_id,
            memory_items.c.id == item_id,
        )
        with self._sessions() as session:
            row = session.execute(statement).mappings().first()
        return _item(row) if row is not None else None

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

    def delete_all_items(self, scope: MemoryScope) -> int:
        """Delete every item under the subject lock and generation fence."""
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                result = session.execute(
                    memory_items.delete().where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                    )
                )
                return int(result.rowcount or 0)

    def delete_all_topics(self, scope: MemoryScope) -> None:
        self._delete_all_scoped(scope, memory_topic_stats)

    def delete_all_document_affinity(self, scope: MemoryScope) -> None:
        self._delete_all_scoped(scope, memory_doc_affinity)

    def bump_document_affinity(
        self, scope: MemoryScope, documents: Sequence[MemoryDocAffinity]
    ) -> None:
        """Count answer citations atomically within the subject generation."""
        self._require_scope(scope)
        valid = [doc for doc in documents if doc.knowledge_id.strip()]
        if not valid:
            return
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                for doc in valid:
                    values = {
                        "id": str(uuid.uuid4()),
                        "tenant_id": scope.tenant_id,
                        "subject_id": scope.subject_id,
                        "knowledge_id": doc.knowledge_id,
                        "knowledge_base_id": doc.knowledge_base_id,
                        "title": doc.title[:512],
                        "hits": 0,
                        "last_used_at": now,
                        "created_at": now,
                        "updated_at": now,
                    }
                    dialect = session.get_bind().dialect.name
                    if dialect == "sqlite":
                        statement = sqlite_insert(memory_doc_affinity).values(**values).on_conflict_do_nothing(
                            index_elements=[memory_doc_affinity.c.tenant_id, memory_doc_affinity.c.subject_id, memory_doc_affinity.c.knowledge_id]
                        )
                    elif dialect == "postgresql":
                        statement = pg_insert(memory_doc_affinity).values(**values).on_conflict_do_nothing(
                            index_elements=[memory_doc_affinity.c.tenant_id, memory_doc_affinity.c.subject_id, memory_doc_affinity.c.knowledge_id]
                        )
                    elif dialect in {"mysql", "mariadb"}:
                        statement = mysql_insert(memory_doc_affinity).values(**values).on_duplicate_key_update(
                            knowledge_id=memory_doc_affinity.c.knowledge_id
                        )
                    else:
                        statement = insert(memory_doc_affinity).values(**values)
                    session.execute(statement)
                    session.execute(
                        update(memory_doc_affinity)
                        .where(
                            memory_doc_affinity.c.tenant_id == scope.tenant_id,
                            memory_doc_affinity.c.subject_id == scope.subject_id,
                            memory_doc_affinity.c.knowledge_id == doc.knowledge_id,
                        )
                        .values(
                            hits=memory_doc_affinity.c.hits + 1,
                            last_used_at=now,
                            updated_at=now,
                            **({"knowledge_base_id": doc.knowledge_base_id} if doc.knowledge_base_id else {}),
                            **({"title": doc.title[:512]} if doc.title else {}),
                        )
                    )

    def document_affinity(self, scope: MemoryScope, knowledge_ids: Sequence[str]) -> dict[str, int]:
        self._require_scope(scope)
        ids = list(dict.fromkeys(value for value in knowledge_ids if value))
        if not ids:
            return {}
        with self._sessions() as session:
            rows = session.execute(
                select(memory_doc_affinity.c.knowledge_id, memory_doc_affinity.c.hits).where(
                    memory_doc_affinity.c.tenant_id == scope.tenant_id,
                    memory_doc_affinity.c.subject_id == scope.subject_id,
                    memory_doc_affinity.c.knowledge_id.in_(ids),
                )
            ).all()
        return {str(row.knowledge_id): int(row.hits) for row in rows}

    def list_familiar_documents(
        self, scope: MemoryScope, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[MemoryDocAffinity], int]:
        self._require_scope(scope)
        predicate = and_(
            memory_doc_affinity.c.tenant_id == scope.tenant_id,
            memory_doc_affinity.c.subject_id == scope.subject_id,
            memory_doc_affinity.c.hits >= MEMORY_DOC_AFFINITY_MIN_HITS,
        )
        statement = (
            select(memory_doc_affinity).where(predicate)
            .order_by(memory_doc_affinity.c.hits.desc(), memory_doc_affinity.c.last_used_at.desc())
            .limit(limit if limit > 0 else 50).offset(max(0, offset))
        )
        with self._sessions() as session:
            total = int(session.execute(select(func.count()).select_from(memory_doc_affinity).where(predicate)).scalar_one())
            rows = session.execute(statement).mappings().all()
        return [_doc_affinity(row) for row in rows], total

    def document_affinity_by_id(self, scope: MemoryScope, affinity_id: str) -> MemoryDocAffinity | None:
        self._require_scope(scope)
        if not affinity_id:
            return None
        with self._sessions() as session:
            row = session.execute(select(memory_doc_affinity).where(
                memory_doc_affinity.c.tenant_id == scope.tenant_id,
                memory_doc_affinity.c.subject_id == scope.subject_id,
                memory_doc_affinity.c.id == affinity_id,
            )).mappings().first()
        return _doc_affinity(row) if row is not None else None

    def delete_document_affinity(self, scope: MemoryScope, affinity_id: str) -> None:
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                session.execute(memory_doc_affinity.delete().where(
                    memory_doc_affinity.c.tenant_id == scope.tenant_id,
                    memory_doc_affinity.c.subject_id == scope.subject_id,
                    memory_doc_affinity.c.id == affinity_id,
                ))

    def _delete_all_scoped(self, scope: MemoryScope, table: Table) -> None:
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                session.execute(
                    table.delete().where(
                        table.c.tenant_id == scope.tenant_id,
                        table.c.subject_id == scope.subject_id,
                    )
                )

    def has_pending_extraction(self, scope: MemoryScope) -> bool:
        self._require_scope(scope)
        with self._sessions() as session:
            return session.execute(
                select(memory_extraction_sessions.c.session_id)
                .where(
                    memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                    memory_extraction_sessions.c.subject_id == scope.subject_id,
                    memory_extraction_sessions.c.pending.is_(True),
                )
                .limit(1)
            ).first() is not None

    def enqueue_pending_session(
        self, scope: MemoryScope, session_id: str, timeout: timedelta
    ) -> tuple[MemorySubject, bool]:
        """Durably enqueue one session and schedule a single extraction task."""
        self._require_scope(scope)
        should_send = False
        with self._sessions() as session:
            with session.begin():
                row = self._locked_subject(session, scope)
                self._check_generation(scope, row)
                snapshot = _subject(row)
                now = datetime.now(timezone.utc)
                self._import_legacy_sessions(session, row, now)
                self._enqueue_extraction_session(session, row, session_id, bump=True, now=now)
                state = _extraction_state(row["extraction_state"])
                running = bool(state.lease_id and state.lease_until and _utc(state.lease_until) > now)
                scheduled = _utc(row["extract_scheduled_at"])
                queued = scheduled is not None and now - scheduled < timeout
                values: dict[str, object] = {}
                if not running and not queued and self._has_pending_extraction(session, scope):
                    values["extract_scheduled_at"] = now
                    should_send = True
                values["pending_sessions"] = []
                values["updated_at"] = now
                if values:
                    session.execute(
                        update(memory_subjects)
                        .where(
                            memory_subjects.c.tenant_id == scope.tenant_id,
                            memory_subjects.c.subject_id == scope.subject_id,
                        )
                        .values(**values)
                    )
        return snapshot, should_send

    def claim_pending_sessions(
        self,
        scope: MemoryScope,
        fallback_session: str,
        lease_id: str,
        ttl: timedelta,
    ) -> MemoryExtractionBatch | None:
        """Claim an ordered snapshot, preserving queued rows until checkpoint."""
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                now = datetime.now(timezone.utc)
                state = _extraction_state(subject["extraction_state"])
                if state.lease_id and state.lease_until and _utc(state.lease_until) > now:
                    return MemoryExtractionBatch(retry_at=state.lease_until)
                self._import_legacy_sessions(session, subject, now)
                self._enqueue_extraction_session(
                    session, subject, fallback_session, bump=False, now=now
                )
                rows = session.execute(
                    select(memory_extraction_sessions)
                    .where(
                        memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                        memory_extraction_sessions.c.subject_id == scope.subject_id,
                        memory_extraction_sessions.c.pending.is_(True),
                    )
                    .order_by(
                        memory_extraction_sessions.c.updated_at,
                        memory_extraction_sessions.c.session_id,
                    )
                    .limit(MAX_MEMORY_PENDING_SESSIONS)
                ).mappings().all()
                if not rows:
                    session.execute(
                        update(memory_subjects)
                        .where(
                            memory_subjects.c.tenant_id == scope.tenant_id,
                            memory_subjects.c.subject_id == scope.subject_id,
                        )
                        .values(pending_sessions=[], updated_at=now)
                    )
                    return None
                lease_until = now + ttl
                session.execute(
                    update(memory_subjects)
                    .where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                    .values(
                        extraction_state={
                            "generation": state.generation,
                            "lease_id": lease_id,
                            "lease_until": lease_until.isoformat(),
                        },
                        pending_sessions=[],
                        updated_at=now,
                    )
                )
                return MemoryExtractionBatch(
                    sessions=tuple(_extraction_session(row) for row in rows)
                )

    def checkpoint_extraction(
        self,
        scope: MemoryScope,
        lease_id: str,
        extraction: MemoryExtractionSession,
        cursor: MemoryMessageCursor,
        drained: bool,
    ) -> None:
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                self._require_extraction_lease(subject, lease_id)
                row = session.execute(
                    select(memory_extraction_sessions)
                    .where(
                        memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                        memory_extraction_sessions.c.subject_id == scope.subject_id,
                        memory_extraction_sessions.c.session_id == extraction.session_id,
                    )
                ).mappings().first()
                if row is None:
                    raise LookupError("memory extraction session not found")
                progress = _extraction_session(row)
                current = progress.cursor
                if cursor.after(current):
                    current = cursor
                values: dict[str, object] = {
                    "cursor_at": _utc(current.at),
                    "cursor_id": current.id,
                    "pending": not drained or progress.revision != extraction.revision,
                    "updated_at": datetime.now(timezone.utc),
                }
                if progress.failed_at is None:
                    values.update(failure_count=0, failure_code="")
                session.execute(
                    update(memory_extraction_sessions)
                    .where(
                        memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                        memory_extraction_sessions.c.subject_id == scope.subject_id,
                        memory_extraction_sessions.c.session_id == extraction.session_id,
                    )
                    .values(**values)
                )

    def record_extraction_failure(
        self, scope: MemoryScope, lease_id: str, failure: MemoryExtractionFailure
    ) -> bool:
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                self._require_extraction_lease(subject, lease_id)
                row = session.execute(
                    select(memory_extraction_sessions).where(
                        memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                        memory_extraction_sessions.c.subject_id == scope.subject_id,
                        memory_extraction_sessions.c.session_id == failure.session.session_id,
                    )
                ).mappings().first()
                if row is None:
                    raise LookupError("memory extraction session not found")
                progress = _extraction_session(row)
                same_cursor = (
                    _utc(progress.failed_from.at) == _utc(progress.cursor.at)
                    and progress.failed_from.id == progress.cursor.id
                )
                attempts = progress.failure_count + 1 if same_cursor else 1
                skip = attempts >= 3
                now = datetime.now(timezone.utc)
                session.execute(
                    update(memory_extraction_sessions)
                    .where(
                        memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                        memory_extraction_sessions.c.subject_id == scope.subject_id,
                        memory_extraction_sessions.c.session_id == failure.session.session_id,
                    )
                    .values(
                        failure_count=attempts,
                        failure_code=failure.code,
                        updated_at=now,
                        failed_at=now if skip else None,
                        failed_from_at=_utc(progress.cursor.at),
                        failed_from_id=progress.cursor.id,
                        failed_to_at=_utc(failure.end.at),
                        failed_to_id=failure.end.id,
                    )
                )
        return skip

    def finish_extraction(self, scope: MemoryScope, lease_id: str) -> None:
        self._finish_extraction(scope, lease_id, release=False)

    def release_extraction_slot(self, scope: MemoryScope, lease_id: str) -> None:
        self._finish_extraction(scope, lease_id, release=True)

    def _finish_extraction(self, scope: MemoryScope, lease_id: str, *, release: bool) -> None:
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                state = _extraction_state(subject["extraction_state"])
                if state.lease_id != lease_id:
                    if release:
                        return
                    raise MemoryExtractionLeaseLostError("memory extraction lease lost")
                now = datetime.now(timezone.utc)
                session.execute(
                    update(memory_subjects)
                    .where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                    .values(
                        extraction_state={
                            "generation": state.generation,
                            "lease_id": "",
                            "lease_until": None,
                        },
                        extract_scheduled_at=None,
                        last_extracted_at=now if not release else subject["last_extracted_at"],
                        updated_at=now,
                    )
                )

    @staticmethod
    def _require_extraction_lease(subject: object, lease_id: str) -> None:
        state = _extraction_state(subject["extraction_state"])
        if (
            state.lease_id != lease_id
            or state.lease_until is None
            or _utc(state.lease_until) <= datetime.now(timezone.utc)
        ):
            raise MemoryExtractionLeaseLostError("memory extraction lease lost")

    @staticmethod
    def _has_pending_extraction(session: Session, scope: MemoryScope) -> bool:
        return session.execute(
            select(memory_extraction_sessions.c.session_id)
            .where(
                memory_extraction_sessions.c.tenant_id == scope.tenant_id,
                memory_extraction_sessions.c.subject_id == scope.subject_id,
                memory_extraction_sessions.c.pending.is_(True),
            )
            .limit(1)
        ).first() is not None

    @staticmethod
    def _import_legacy_sessions(session: Session, subject: object, now: datetime) -> None:
        for session_id in _pending_sessions(subject["pending_sessions"]):
            MemoryRepository._enqueue_extraction_session(session, subject, session_id, bump=False, now=now)

    @staticmethod
    def _enqueue_extraction_session(
        session: Session, subject: object, session_id: str, *, bump: bool, now: datetime
    ) -> None:
        if not session_id:
            return
        values = {
            "tenant_id": subject["tenant_id"],
            "subject_id": subject["subject_id"],
            "session_id": session_id,
            "revision": 1,
            "cursor_at": _utc(subject["extract_cursor"]),
            "cursor_id": "",
            "pending": True,
            "failure_count": 0,
            "failure_code": "",
            "failed_from_at": None,
            "failed_from_id": "",
            "failed_to_at": None,
            "failed_to_id": "",
            "failed_at": None,
            "updated_at": now,
        }
        dialect = session.get_bind().dialect.name
        insert_statement = {
            "sqlite": sqlite_insert,
            "postgresql": pg_insert,
            "mysql": mysql_insert,
            "mariadb": mysql_insert,
        }.get(dialect)
        if insert_statement is None:
            exists = session.execute(
                select(memory_extraction_sessions.c.session_id).where(
                    memory_extraction_sessions.c.tenant_id == values["tenant_id"],
                    memory_extraction_sessions.c.subject_id == values["subject_id"],
                    memory_extraction_sessions.c.session_id == session_id,
                )
            ).first()
            if exists:
                if bump:
                    session.execute(
                        update(memory_extraction_sessions)
                        .where(
                            memory_extraction_sessions.c.tenant_id == values["tenant_id"],
                            memory_extraction_sessions.c.subject_id == values["subject_id"],
                            memory_extraction_sessions.c.session_id == session_id,
                        )
                        .values(revision=memory_extraction_sessions.c.revision + 1, pending=True, updated_at=now)
                    )
                return
            session.execute(insert(memory_extraction_sessions).values(**values))
            return
        statement = insert_statement(memory_extraction_sessions).values(**values)
        if dialect in {"mysql", "mariadb"}:
            statement = statement.on_duplicate_key_update(
                revision=memory_extraction_sessions.c.revision + 1,
                pending=True,
                updated_at=now,
            ) if bump else statement.on_duplicate_key_update(session_id=memory_extraction_sessions.c.session_id)
        else:
            statement = statement.on_conflict_do_update(
                index_elements=[
                    memory_extraction_sessions.c.tenant_id,
                    memory_extraction_sessions.c.subject_id,
                    memory_extraction_sessions.c.session_id,
                ],
                set_={
                    "revision": memory_extraction_sessions.c.revision + 1,
                    "pending": True,
                    "updated_at": now,
                } if bump else {},
            ) if bump else statement.on_conflict_do_nothing(
                index_elements=[
                    memory_extraction_sessions.c.tenant_id,
                    memory_extraction_sessions.c.subject_id,
                    memory_extraction_sessions.c.session_id,
                ]
            )
        session.execute(statement)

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

    def expire_overdue(self, scope: MemoryScope) -> int:
        """Archive active memories whose expiry has elapsed, under the scope fence."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                result = session.execute(
                    update(memory_items)
                    .where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        memory_items.c.status == MEMORY_STATUS_ACTIVE,
                        memory_items.c.expires_at.is_not(None),
                        memory_items.c.expires_at <= now,
                    )
                    .values(status=MEMORY_STATUS_ARCHIVED, updated_at=now)
                )
                return int(result.rowcount or 0)

    def save_item(
        self,
        scope: MemoryScope,
        item: MemoryItem,
        *,
        replaces_id: str = "",
        pending_limit: int = MEMORY_DEFAULT_MAX_ITEMS,
    ) -> MemoryItem:
        """Save or replay one item, atomically superseding its predecessor."""
        self._require_scope(scope)
        if pending_limit <= 0:
            pending_limit = MEMORY_DEFAULT_MAX_ITEMS
        pending_limit = min(pending_limit, 2000)
        now = datetime.now(timezone.utc)
        fingerprint = memory_fingerprint(item.content)

        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)

                if fingerprint and session.execute(
                    select(memory_tombstones.c.id).where(
                        memory_tombstones.c.tenant_id == scope.tenant_id,
                        memory_tombstones.c.subject_id == scope.subject_id,
                        memory_tombstones.c.fingerprint == fingerprint,
                    )
                ).first():
                    raise MemoryPreviouslyForgottenError("memory was previously forgotten")
                if (
                    item.origin == MEMORY_ORIGIN_EXTRACTED
                    and item.source_message_id
                    and session.execute(
                        select(memory_tombstones.c.id).where(
                            memory_tombstones.c.tenant_id == scope.tenant_id,
                            memory_tombstones.c.subject_id == scope.subject_id,
                            memory_tombstones.c.source_message_id == item.source_message_id,
                            memory_tombstones.c.created_at
                            > now - timedelta(seconds=MEMORY_REJECTED_MESSAGE_WINDOW_SECONDS),
                        )
                    ).first()
                ):
                    raise MemoryPreviouslyForgottenError("source message was recently rejected")

                target = None
                if replaces_id:
                    target = session.execute(
                        select(memory_items).where(
                            memory_items.c.tenant_id == scope.tenant_id,
                            memory_items.c.subject_id == scope.subject_id,
                            memory_items.c.id == replaces_id,
                        )
                    ).mappings().first()
                    if target is None:
                        raise MemoryConflictError("replacement target not found")
                    if target["status"] not in {MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING}:
                        replacement = None
                        if target["superseded_by"]:
                            replacement = session.execute(
                                select(memory_items).where(
                                    memory_items.c.tenant_id == scope.tenant_id,
                                    memory_items.c.subject_id == scope.subject_id,
                                    memory_items.c.id == target["superseded_by"],
                                )
                            ).mappings().first()
                        if (
                            replacement is not None
                            and replacement["status"] == item.status
                            and replacement["content"] == item.content
                        ):
                            _assign_item(item, _item(replacement))
                            self._trim_pending(session, scope, item, pending_limit, now)
                            return item
                        raise MemoryConflictError("replacement target is no longer live")

                live_rows = session.execute(
                    select(memory_items).where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        memory_items.c.normalized_key == item.normalized_key,
                        memory_items.c.status.in_((MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING)),
                    )
                ).mappings().all()
                for row in live_rows:
                    if row["content"] == item.content and row["status"] == item.status:
                        _assign_item(item, _item(row))
                        self._trim_pending(session, scope, item, pending_limit, now)
                        return item

                if item.status == MEMORY_STATUS_PENDING:
                    if target is not None and target["status"] == MEMORY_STATUS_ACTIVE:
                        item.replaces_id = str(target["id"])
                    elif target is not None and target["status"] == MEMORY_STATUS_PENDING:
                        item.replaces_id = str(target["replaces_id"] or "")
                    elif not item.replaces_id:
                        active = next(
                            (row for row in live_rows if row["status"] == MEMORY_STATUS_ACTIVE),
                            None,
                        )
                        if active is not None:
                            item.replaces_id = str(active["id"])

                if not item.id:
                    item.id = str(uuid.uuid4())
                item.tenant_id = scope.tenant_id
                item.subject_id = scope.subject_id
                item.valid_from = _utc_or_now(item.valid_from, now)
                item.invalid_at = _utc(item.invalid_at)
                item.expires_at = _utc(item.expires_at)
                item.last_used_at = _utc(item.last_used_at)
                item.created_at = _utc_or_now(item.created_at, now)
                item.updated_at = _utc_or_now(item.updated_at, now)
                session.execute(insert(memory_items).values(**_item_values(item)))

                supersede_ids: set[str] = set()
                supersede_rows = list(live_rows)
                if target is not None:
                    supersede_rows.append(target)
                    if target["replaces_id"] and item.status == MEMORY_STATUS_ACTIVE:
                        supersede_ids.add(str(target["replaces_id"]))
                for row in supersede_rows:
                    if item.status == MEMORY_STATUS_PENDING and row["status"] == MEMORY_STATUS_ACTIVE:
                        continue
                    supersede_ids.add(str(row["id"]))
                if supersede_ids:
                    session.execute(
                        update(memory_items)
                        .where(
                            memory_items.c.tenant_id == scope.tenant_id,
                            memory_items.c.subject_id == scope.subject_id,
                            memory_items.c.id != item.id,
                            or_(
                                memory_items.c.id.in_(supersede_ids),
                                memory_items.c.replaces_id.in_(supersede_ids),
                            ),
                            memory_items.c.status.in_((MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING)),
                        )
                        .values(
                            status=MEMORY_STATUS_SUPERSEDED,
                            invalid_at=now,
                            superseded_by=item.id,
                            updated_at=now,
                        )
                    )
                self._trim_pending(session, scope, item, pending_limit, now)
        return item

    def add_tombstone(
        self,
        scope: MemoryScope,
        *,
        topic: str,
        fingerprint: str,
        source_message_id: str = "",
    ) -> None:
        """Persist a content-free rejection marker under the subject lock."""
        self._require_scope(scope)
        if not fingerprint:
            return
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                _insert_tombstone(
                    session,
                    scope,
                    topic=topic,
                    fingerprint=fingerprint,
                    source_message_id=source_message_id,
                    now=now,
                )

    def confirm_pending_item(self, scope: MemoryScope, item_id: str) -> None:
        """Confirm a live proposal and supersede its conflicting lineage atomically."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                row = self._item_row(session, scope, item_id)
                if row is None:
                    raise MemoryItemNotFoundError("memory item not found")
                if row["status"] == MEMORY_STATUS_ACTIVE:
                    return
                if row["status"] != MEMORY_STATUS_PENDING or (
                    row["expires_at"] is not None and (_utc(row["expires_at"]) or now) <= now
                ):
                    raise MemoryConflictError("pending item is no longer confirmable")
                replaces_id = str(row["replaces_id"] or "")
                if replaces_id:
                    target = self._item_row(session, scope, replaces_id)
                    if target is None or target["status"] != MEMORY_STATUS_ACTIVE:
                        raise MemoryConflictError("replacement target is no longer active")

                competitors = or_(
                    memory_items.c.normalized_key == row["normalized_key"],
                    memory_items.c.id == replaces_id,
                    and_(memory_items.c.replaces_id != "", memory_items.c.replaces_id == replaces_id),
                )
                session.execute(
                    update(memory_items)
                    .where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        memory_items.c.id != item_id,
                        competitors,
                        memory_items.c.status.in_((MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING)),
                    )
                    .values(
                        status=MEMORY_STATUS_SUPERSEDED,
                        invalid_at=now,
                        superseded_by=item_id,
                        updated_at=now,
                    )
                )
                session.execute(
                    update(memory_items)
                    .where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        memory_items.c.id == item_id,
                    )
                    .values(status=MEMORY_STATUS_ACTIVE, updated_at=now)
                )

    def reject_pending_item(self, scope: MemoryScope, item_id: str) -> None:
        """Record a content-free rejection marker and delete a pending item atomically."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                row = self._item_row(session, scope, item_id)
                if row is None:
                    raise MemoryItemNotFoundError("memory item not found")
                if row["status"] != MEMORY_STATUS_PENDING:
                    raise MemoryConflictError("only pending items can be rejected")
                _insert_tombstone(
                    session,
                    scope,
                    topic=str(row["topic"] or ""),
                    fingerprint=memory_fingerprint(str(row["content"])),
                    source_message_id=str(row["source_message_id"] or ""),
                    now=now,
                )
                self._delete_item_rows(session, scope, item_id, now)

    def update_item_content(
        self,
        scope: MemoryScope,
        item_id: str,
        *,
        content: str,
        normalized_key: str,
        importance: int,
        origin: str = "",
    ) -> None:
        """Edit an item and invalidate stale vectors and dependent proposals."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                row = self._item_row(session, scope, item_id)
                if row is None:
                    raise MemoryItemNotFoundError("memory item not found")
                if row["content"] != content:
                    session.execute(
                        memory_item_embeddings.delete().where(
                            memory_item_embeddings.c.tenant_id == scope.tenant_id,
                            memory_item_embeddings.c.subject_id == scope.subject_id,
                            memory_item_embeddings.c.item_id == item_id,
                        )
                    )
                    session.execute(
                        update(memory_items)
                        .where(
                            memory_items.c.tenant_id == scope.tenant_id,
                            memory_items.c.subject_id == scope.subject_id,
                            memory_items.c.replaces_id == item_id,
                            memory_items.c.status == MEMORY_STATUS_PENDING,
                        )
                        .values(
                            status=MEMORY_STATUS_SUPERSEDED,
                            invalid_at=now,
                            superseded_by=item_id,
                        )
                    )
                values = {
                    "content": content,
                    "normalized_key": normalized_key,
                    "importance": importance,
                    "updated_at": now,
                }
                if origin:
                    values["origin"] = origin
                session.execute(
                    update(memory_items)
                    .where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        memory_items.c.id == item_id,
                    )
                    .values(**values)
                )

    def delete_item_embedding(self, scope: MemoryScope, item_id: str) -> None:
        """Invalidate semantic recall after an item's text changes."""
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                session.execute(
                    memory_item_embeddings.delete().where(
                        memory_item_embeddings.c.tenant_id == scope.tenant_id,
                        memory_item_embeddings.c.subject_id == scope.subject_id,
                        memory_item_embeddings.c.item_id == item_id,
                    )
                )

    def upsert_item_embedding(
        self,
        scope: MemoryScope,
        item_id: str,
        model_id: str,
        vector: Sequence[float],
    ) -> None:
        """Persist one comparable float32 vector for a scoped memory item."""
        self._require_scope(scope)
        if not item_id or not model_id or not usable_embedding(vector):
            raise ValueError("memory embedding requires an item, model, and usable vector")
        now = datetime.now(timezone.utc)
        values = {
            "item_id": item_id,
            "tenant_id": scope.tenant_id,
            "subject_id": scope.subject_id,
            "model_id": model_id,
            "dims": len(vector),
            "vector": encode_embedding(vector),
            "created_at": now,
            "updated_at": now,
        }
        with self._sessions() as session:
            with session.begin():
                dialect = session.get_bind().dialect.name
                if dialect == "sqlite":
                    statement = sqlite_insert(memory_item_embeddings).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[memory_item_embeddings.c.item_id],
                        set_={
                            "tenant_id": scope.tenant_id,
                            "subject_id": scope.subject_id,
                            "model_id": model_id,
                            "dims": len(vector),
                            "vector": values["vector"],
                            "updated_at": now,
                        },
                    )
                elif dialect == "postgresql":
                    statement = pg_insert(memory_item_embeddings).values(**values)
                    statement = statement.on_conflict_do_update(
                        index_elements=[memory_item_embeddings.c.item_id],
                        set_={
                            "tenant_id": scope.tenant_id,
                            "subject_id": scope.subject_id,
                            "model_id": model_id,
                            "dims": len(vector),
                            "vector": values["vector"],
                            "updated_at": now,
                        },
                    )
                elif dialect in {"mysql", "mariadb"}:
                    statement = mysql_insert(memory_item_embeddings).values(**values)
                    statement = statement.on_duplicate_key_update(
                        tenant_id=scope.tenant_id,
                        subject_id=scope.subject_id,
                        model_id=model_id,
                        dims=len(vector),
                        vector=values["vector"],
                        updated_at=now,
                    )
                else:
                    current = session.execute(
                        select(memory_item_embeddings.c.item_id).where(
                            memory_item_embeddings.c.item_id == item_id
                        )
                    ).first()
                    if current is None:
                        session.execute(insert(memory_item_embeddings).values(**values))
                    else:
                        session.execute(
                            update(memory_item_embeddings)
                            .where(memory_item_embeddings.c.item_id == item_id)
                            .values(**{key: value for key, value in values.items() if key != "created_at"})
                        )
                    return
                session.execute(statement)
                if dialect == "postgresql" and any(
                    column["name"] == "embedding"
                    for column in inspect(session.connection()).get_columns(
                        "memory_item_embeddings"
                    )
                ):
                    stored_vector = decode_embedding(values["vector"])
                    literal = "[" + ",".join(format(value, ".9g") for value in stored_vector) + "]"
                    session.execute(
                        text(
                            "UPDATE memory_item_embeddings "
                            "SET embedding = CAST(:literal AS halfvec) "
                            "WHERE item_id = :item_id AND tenant_id = :tenant_id "
                            "AND subject_id = :subject_id"
                        ),
                        {
                            "literal": literal,
                            "item_id": item_id,
                            "tenant_id": scope.tenant_id,
                            "subject_id": scope.subject_id,
                        },
                    )

    def search_items_by_vector(
        self,
        scope: MemoryScope,
        vector: Sequence[float],
        *,
        model_id: str,
        kinds: Sequence[str],
        limit: int = 15,
        min_score: float = 0.5,
    ) -> list[MemoryItem]:
        """Rank every active scoped vector, independent of importance order."""
        self._require_scope(scope)
        if not model_id or not kinds or not usable_embedding(vector):
            return []
        if limit <= 0:
            limit = 20
        postgres_hits = self._search_items_by_postgres_vector(
            scope,
            vector,
            model_id=model_id,
            kinds=kinds,
            limit=limit,
            min_score=min_score,
        )
        if postgres_hits is not None:
            return postgres_hits
        now = datetime.now(timezone.utc)
        statement = (
            select(memory_items, memory_item_embeddings.c.vector.label("embedding_vector"))
            .select_from(
                memory_items.join(
                    memory_item_embeddings,
                    and_(
                        memory_item_embeddings.c.item_id == memory_items.c.id,
                        memory_item_embeddings.c.tenant_id == memory_items.c.tenant_id,
                        memory_item_embeddings.c.subject_id == memory_items.c.subject_id,
                    ),
                )
            )
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.status == MEMORY_STATUS_ACTIVE,
                memory_items.c.kind.in_(tuple(kinds)),
                or_(memory_items.c.expires_at.is_(None), memory_items.c.expires_at > now),
                memory_item_embeddings.c.model_id == model_id,
                memory_item_embeddings.c.dims == len(vector),
            )
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()

        ranked: list[tuple[float, int, MemoryItem]] = []
        for index, row in enumerate(rows):
            try:
                candidate_vector = decode_embedding(row["embedding_vector"] or b"")
            except (TypeError, ValueError, OverflowError):
                continue
            if len(candidate_vector) != len(vector) or not usable_embedding(candidate_vector):
                continue
            score = cosine_similarity(vector, candidate_vector)
            if score >= min_score:
                ranked.append((score, index, _item(row)))
        ranked.sort(key=lambda hit: (-hit[0], hit[1]))
        return [item for _, _, item in ranked[:limit]]

    def items_missing_embeddings(
        self, scope: MemoryScope, model_id: str, limit: int = 200
    ) -> list[MemoryItem]:
        """Return active and pending memories without a vector in this model space."""
        self._require_scope(scope)
        if not model_id:
            return []
        if limit <= 0:
            limit = 20
        embedding_exists = exists(
            select(1).where(
                memory_item_embeddings.c.item_id == memory_items.c.id,
                memory_item_embeddings.c.tenant_id == scope.tenant_id,
                memory_item_embeddings.c.subject_id == scope.subject_id,
                memory_item_embeddings.c.model_id == model_id,
            )
        )
        statement = (
            select(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.status.in_((MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING)),
                ~embedding_exists,
            )
            .order_by(memory_items.c.valid_from.desc())
            .limit(limit)
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_item(row) for row in rows]

    def item_embeddings(
        self, scope: MemoryScope, item_ids: Sequence[str], model_id: str
    ) -> dict[str, tuple[float, ...]]:
        """Load only vectors written in the requested workspace model space."""
        self._require_scope(scope)
        if not item_ids or not model_id:
            return {}
        statement = select(
            memory_item_embeddings.c.item_id,
            memory_item_embeddings.c.vector,
        ).where(
            memory_item_embeddings.c.tenant_id == scope.tenant_id,
            memory_item_embeddings.c.subject_id == scope.subject_id,
            memory_item_embeddings.c.model_id == model_id,
            memory_item_embeddings.c.item_id.in_(tuple(item_ids)),
        )
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        vectors: dict[str, tuple[float, ...]] = {}
        for row in rows:
            try:
                vector = decode_embedding(row["vector"] or b"")
            except (TypeError, ValueError, OverflowError):
                continue
            if usable_embedding(vector):
                vectors[str(row["item_id"])] = vector
        return vectors

    def mark_consolidated(self, scope: MemoryScope, *, forced: bool = False) -> None:
        """Record the daily or user-requested review clock independently."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        field = "forced_consolidated_at" if forced else "consolidated_at"
        with self._sessions() as session:
            with session.begin():
                session.execute(
                    update(memory_subjects)
                    .where(
                        memory_subjects.c.tenant_id == scope.tenant_id,
                        memory_subjects.c.subject_id == scope.subject_id,
                    )
                    .values(**{field: now, "updated_at": now})
                )

    def _search_items_by_postgres_vector(
        self,
        scope: MemoryScope,
        vector: Sequence[float],
        *,
        model_id: str,
        kinds: Sequence[str],
        limit: int,
        min_score: float,
    ) -> list[MemoryItem] | None:
        """Use pgvector halfvec when installed, otherwise request blob fallback."""
        stored_query = decode_embedding(encode_embedding(vector))
        vector_literal = "[" + ",".join(format(value, ".9g") for value in stored_query) + "]"
        kind_params = {f"kind_{index}": kind for index, kind in enumerate(kinds)}
        kind_clause = ", ".join(f":kind_{index}" for index in range(len(kinds)))
        statement = text(
            "SELECT i.* FROM memory_item_embeddings e "
            "JOIN memory_items i ON i.id = e.item_id "
            "AND i.tenant_id = e.tenant_id AND i.subject_id = e.subject_id "
            "WHERE e.tenant_id = :tenant_id AND e.subject_id = :subject_id "
            "AND e.model_id = :model_id AND e.dims = :dims "
            "AND e.embedding IS NOT NULL AND i.status = :active "
            "AND (i.expires_at IS NULL OR i.expires_at > :now) "
            f"AND i.kind IN ({kind_clause}) "
            "AND 1 - (CAST(e.embedding AS halfvec) <=> CAST(:query AS halfvec)) >= :min_score "
            "ORDER BY CAST(e.embedding AS halfvec) <=> CAST(:query AS halfvec) LIMIT :limit"
        )
        params: dict[str, object] = {
            "tenant_id": scope.tenant_id,
            "subject_id": scope.subject_id,
            "model_id": model_id,
            "dims": len(vector),
            "active": MEMORY_STATUS_ACTIVE,
            "now": datetime.now(timezone.utc),
            "query": vector_literal,
            "min_score": min_score,
            "limit": limit,
            **kind_params,
        }
        with self._sessions() as session:
            if session.get_bind().dialect.name != "postgresql":
                return None
            try:
                with session.begin():
                    has_halfvec = any(
                        column["name"] == "embedding"
                        for column in inspect(session.connection()).get_columns(
                            "memory_item_embeddings"
                        )
                    )
                    if not has_halfvec:
                        return None
                    self._sync_postgres_vector_column(session, scope, limit=5000)
                    rows = session.execute(statement, params).mappings().all()
            except Exception:
                return None
        return [_item(row) for row in rows]

    @staticmethod
    def _sync_postgres_vector_column(
        session: Session, scope: MemoryScope, *, limit: int
    ) -> int:
        """Move pre-migration blobs into halfvec before database ranking."""
        pending = session.execute(
            text(
                "SELECT item_id, vector FROM memory_item_embeddings "
                "WHERE tenant_id = :tenant_id AND subject_id = :subject_id "
                "AND embedding IS NULL AND vector IS NOT NULL LIMIT :limit"
            ),
            {
                "tenant_id": scope.tenant_id,
                "subject_id": scope.subject_id,
                "limit": limit,
            },
        ).mappings().all()
        moved = 0
        for row in pending:
            try:
                vector = decode_embedding(row["vector"] or b"")
            except (TypeError, ValueError, OverflowError):
                continue
            if not usable_embedding(vector):
                continue
            literal = "[" + ",".join(format(value, ".9g") for value in vector) + "]"
            result = session.execute(
                text(
                    "UPDATE memory_item_embeddings "
                    "SET embedding = CAST(:literal AS halfvec) "
                    "WHERE item_id = :item_id AND tenant_id = :tenant_id "
                    "AND subject_id = :subject_id AND embedding IS NULL"
                ),
                {
                    "literal": literal,
                    "item_id": row["item_id"],
                    "tenant_id": scope.tenant_id,
                    "subject_id": scope.subject_id,
                },
            )
            moved += max(int(result.rowcount or 0), 0)
        return moved

    def supersede_item(self, scope: MemoryScope, item_id: str, superseded_by: str) -> None:
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                session.execute(
                    update(memory_items)
                    .where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        or_(
                            and_(memory_items.c.id == item_id, memory_items.c.status == MEMORY_STATUS_ACTIVE),
                            and_(memory_items.c.replaces_id == item_id, memory_items.c.status == MEMORY_STATUS_PENDING),
                        ),
                    )
                    .values(
                        status=MEMORY_STATUS_SUPERSEDED,
                        invalid_at=now,
                        superseded_by=superseded_by,
                        updated_at=now,
                    )
                )

    def delete_item(self, scope: MemoryScope, item_id: str) -> None:
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                self._delete_item_rows(session, scope, item_id, now)

    @staticmethod
    def _item_row(session: Session, scope: MemoryScope, item_id: str):
        return session.execute(
            select(memory_items).where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.id == item_id,
            )
        ).mappings().first()

    @staticmethod
    def _delete_item_rows(session: Session, scope: MemoryScope, item_id: str, now: datetime) -> None:
        session.execute(
            update(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.replaces_id == item_id,
                memory_items.c.status == MEMORY_STATUS_PENDING,
            )
            .values(status=MEMORY_STATUS_SUPERSEDED, invalid_at=now)
        )
        session.execute(
            memory_item_embeddings.delete().where(
                memory_item_embeddings.c.tenant_id == scope.tenant_id,
                memory_item_embeddings.c.subject_id == scope.subject_id,
                memory_item_embeddings.c.item_id == item_id,
            )
        )
        session.execute(
            memory_items.delete().where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.id == item_id,
            )
        )

    def has_tombstone(self, scope: MemoryScope, fingerprint: str) -> bool:
        self._require_scope(scope)
        if not fingerprint:
            return False
        statement = select(memory_tombstones.c.id).where(
            memory_tombstones.c.tenant_id == scope.tenant_id,
            memory_tombstones.c.subject_id == scope.subject_id,
            memory_tombstones.c.fingerprint == fingerprint,
        )
        with self._sessions() as session:
            return session.execute(statement).first() is not None

    def has_tombstone_for_message(
        self, scope: MemoryScope, source_message_id: str, within: timedelta
    ) -> bool:
        self._require_scope(scope)
        if not source_message_id:
            return False
        statement = select(memory_tombstones.c.id).where(
            memory_tombstones.c.tenant_id == scope.tenant_id,
            memory_tombstones.c.subject_id == scope.subject_id,
            memory_tombstones.c.source_message_id == source_message_id,
        )
        if within.total_seconds() > 0:
            statement = statement.where(
                memory_tombstones.c.created_at
                > datetime.now(timezone.utc) - within
            )
        with self._sessions() as session:
            return session.execute(statement).first() is not None

    def list_tombstones(self, scope: MemoryScope, limit: int = 0) -> list[MemoryTombstone]:
        self._require_scope(scope)
        statement = (
            select(memory_tombstones)
            .where(
                memory_tombstones.c.tenant_id == scope.tenant_id,
                memory_tombstones.c.subject_id == scope.subject_id,
            )
            .order_by(memory_tombstones.c.created_at.desc())
        )
        if limit > 0:
            statement = statement.limit(limit)
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [
            MemoryTombstone(
                id=str(row["id"]),
                tenant_id=int(row["tenant_id"]),
                subject_id=str(row["subject_id"]),
                topic=str(row["topic"] or ""),
                fingerprint=str(row["fingerprint"]),
                source_message_id=row["source_message_id"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    @staticmethod
    def _locked_subject(session: Session, scope: MemoryScope):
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
        return row

    @staticmethod
    def _check_generation(scope: MemoryScope, subject: object) -> None:
        if scope.generation is not None:
            state = _extraction_state(subject["extraction_state"])
            if state.generation != scope.generation:
                raise MemoryGenerationChangedError("memory generation changed")

    @staticmethod
    def _trim_pending(
        session: Session,
        scope: MemoryScope,
        item: MemoryItem,
        pending_limit: int,
        now: datetime,
    ) -> None:
        if item.status != MEMORY_STATUS_PENDING:
            return
        keep = session.execute(
            select(memory_items.c.id)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.status == MEMORY_STATUS_PENDING,
            )
            .order_by(memory_items.c.created_at.desc(), memory_items.c.id.desc())
            .limit(pending_limit)
        ).scalars().all()
        statement = update(memory_items).where(
            memory_items.c.tenant_id == scope.tenant_id,
            memory_items.c.subject_id == scope.subject_id,
            memory_items.c.status == MEMORY_STATUS_PENDING,
        )
        if keep:
            statement = statement.where(memory_items.c.id.not_in(keep))
        session.execute(statement.values(status=MEMORY_STATUS_ARCHIVED, updated_at=now))
        row = session.execute(
            select(memory_items).where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.id == item.id,
            )
        ).mappings().first()
        if row is not None:
            _assign_item(item, _item(row))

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

    def touch_used(self, scope: MemoryScope, item_ids: Sequence[str]) -> None:
        """Record that scoped memories were read by the model."""
        self._require_scope(scope)
        ids = tuple(dict.fromkeys(item_id for item_id in item_ids if item_id))
        if not ids:
            return
        now = datetime.now(timezone.utc)
        statement = (
            update(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.id.in_(ids),
            )
            .values(
                last_used_at=now,
                use_count=memory_items.c.use_count + 1,
                updated_at=now,
            )
        )
        with self._sessions() as session:
            with session.begin():
                session.execute(statement)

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

    def find_active_by_key(self, scope: MemoryScope, normalized_key: str) -> MemoryItem | None:
        """Find the newest active or proposed note by normalized key."""
        self._require_scope(scope)
        if not normalized_key:
            return None
        statement = (
            select(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.normalized_key == normalized_key,
                memory_items.c.status.in_((MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING)),
            )
            .order_by(memory_items.c.valid_from.desc())
            .limit(1)
        )
        with self._sessions() as session:
            row = session.execute(statement).mappings().first()
        return _item(row) if row is not None else None

    def list_live(self, scope: MemoryScope, kind: str, limit: int = 0) -> list[MemoryItem]:
        """List non-expired active and pending items of one kind."""
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        statement = (
            select(memory_items)
            .where(
                memory_items.c.tenant_id == scope.tenant_id,
                memory_items.c.subject_id == scope.subject_id,
                memory_items.c.status.in_((MEMORY_STATUS_ACTIVE, MEMORY_STATUS_PENDING)),
                memory_items.c.kind == kind,
                or_(memory_items.c.expires_at.is_(None), memory_items.c.expires_at > now),
            )
            .order_by(memory_items.c.importance.desc(), memory_items.c.valid_from.desc())
        )
        if limit > 0:
            statement = statement.limit(limit)
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_item(row) for row in rows]

    def count_active(self, scope: MemoryScope) -> int:
        self._require_scope(scope)
        statement = select(func.count()).select_from(memory_items).where(
            memory_items.c.tenant_id == scope.tenant_id,
            memory_items.c.subject_id == scope.subject_id,
            memory_items.c.status == MEMORY_STATUS_ACTIVE,
        )
        with self._sessions() as session:
            return int(session.execute(statement).scalar_one())

    def archive_lowest_ranked(self, scope: MemoryScope, keep: int) -> int:
        """Keep active items by importance, use recency, then creation recency."""
        self._require_scope(scope)
        if keep <= 0:
            return 0
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                survivors = session.execute(
                    select(memory_items.c.id)
                    .where(
                        memory_items.c.tenant_id == scope.tenant_id,
                        memory_items.c.subject_id == scope.subject_id,
                        memory_items.c.status == MEMORY_STATUS_ACTIVE,
                    )
                    .order_by(
                        memory_items.c.importance.desc(),
                        func.coalesce(memory_items.c.last_used_at, memory_items.c.valid_from).desc(),
                        memory_items.c.valid_from.desc(),
                    )
                    .limit(keep)
                ).scalars().all()
                query = update(memory_items).where(
                    memory_items.c.tenant_id == scope.tenant_id,
                    memory_items.c.subject_id == scope.subject_id,
                    memory_items.c.status == MEMORY_STATUS_ACTIVE,
                )
                if survivors:
                    query = query.where(memory_items.c.id.not_in(survivors))
                result = session.execute(
                    query.values(status=MEMORY_STATUS_ARCHIVED, updated_at=now)
                )
                return int(result.rowcount or 0)

    def bump_topic(
        self, scope: MemoryScope, topic: str, normalized_key: str, alias: str = ""
    ) -> MemoryTopicStat | None:
        """Atomically count one topic sighting and retain its surface alias."""
        self._require_scope(scope)
        if not normalized_key:
            return None
        now = datetime.now(timezone.utc)
        values = {
            "id": str(uuid.uuid4()),
            "tenant_id": scope.tenant_id,
            "subject_id": scope.subject_id,
            "normalized_key": normalized_key,
            "topic": topic,
            "aliases": [],
            "hits": 0,
            "last_seen_at": now,
            "promoted_at": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                dialect = session.get_bind().dialect.name
                if dialect == "sqlite":
                    statement = sqlite_insert(memory_topic_stats).values(**values).on_conflict_do_nothing(
                        index_elements=[
                            memory_topic_stats.c.tenant_id,
                            memory_topic_stats.c.subject_id,
                            memory_topic_stats.c.normalized_key,
                        ]
                    )
                elif dialect == "postgresql":
                    statement = pg_insert(memory_topic_stats).values(**values).on_conflict_do_nothing(
                        index_elements=[
                            memory_topic_stats.c.tenant_id,
                            memory_topic_stats.c.subject_id,
                            memory_topic_stats.c.normalized_key,
                        ]
                    )
                elif dialect in {"mysql", "mariadb"}:
                    statement = mysql_insert(memory_topic_stats).values(**values).on_duplicate_key_update(
                        normalized_key=memory_topic_stats.c.normalized_key
                    )
                else:
                    statement = insert(memory_topic_stats).values(**values)
                session.execute(statement)
                session.execute(
                    update(memory_topic_stats)
                    .where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.normalized_key == normalized_key,
                    )
                    .values(
                        hits=memory_topic_stats.c.hits + 1,
                        last_seen_at=now,
                        updated_at=now,
                    )
                )
                row = session.execute(
                    select(memory_topic_stats).where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.normalized_key == normalized_key,
                    )
                ).mappings().one()
                current_aliases = _topic_aliases(row["aliases"])
                if alias and normalize_topic_key(alias) != normalized_key and not any(
                    normalize_topic_key(existing) == normalize_topic_key(alias)
                    for existing in current_aliases
                ):
                    current_aliases = (*current_aliases, alias)[-12:]
                    session.execute(
                        update(memory_topic_stats)
                        .where(
                            memory_topic_stats.c.tenant_id == scope.tenant_id,
                            memory_topic_stats.c.subject_id == scope.subject_id,
                            memory_topic_stats.c.normalized_key == normalized_key,
                        )
                        .values(aliases=list(current_aliases), updated_at=now)
                    )
                return _topic_stat(row, aliases=current_aliases)

    def topic_by_key(self, scope: MemoryScope, normalized_key: str) -> MemoryTopicStat | None:
        self._require_scope(scope)
        if not normalized_key:
            return None
        with self._sessions() as session:
            row = session.execute(
                select(memory_topic_stats).where(
                    memory_topic_stats.c.tenant_id == scope.tenant_id,
                    memory_topic_stats.c.subject_id == scope.subject_id,
                    memory_topic_stats.c.normalized_key == normalized_key,
                )
            ).mappings().first()
        return _topic_stat(row) if row is not None else None

    def topic_by_id(self, scope: MemoryScope, topic_id: str) -> MemoryTopicStat | None:
        self._require_scope(scope)
        if not topic_id:
            return None
        with self._sessions() as session:
            row = session.execute(
                select(memory_topic_stats).where(
                    memory_topic_stats.c.tenant_id == scope.tenant_id,
                    memory_topic_stats.c.subject_id == scope.subject_id,
                    memory_topic_stats.c.id == topic_id,
                )
            ).mappings().first()
        return _topic_stat(row) if row is not None else None

    def top_topics(self, scope: MemoryScope, limit: int = 0) -> list[MemoryTopicStat]:
        self._require_scope(scope)
        statement = (
            select(memory_topic_stats)
            .where(
                memory_topic_stats.c.tenant_id == scope.tenant_id,
                memory_topic_stats.c.subject_id == scope.subject_id,
            )
            .order_by(memory_topic_stats.c.hits.desc(), memory_topic_stats.c.last_seen_at.desc())
        )
        if limit > 0:
            statement = statement.limit(limit)
        with self._sessions() as session:
            rows = session.execute(statement).mappings().all()
        return [_topic_stat(row) for row in rows]

    def list_unpromoted_topics(
        self, scope: MemoryScope, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[MemoryTopicStat], int]:
        self._require_scope(scope)
        predicate = and_(
            memory_topic_stats.c.tenant_id == scope.tenant_id,
            memory_topic_stats.c.subject_id == scope.subject_id,
            memory_topic_stats.c.promoted_at.is_(None),
        )
        statement = (
            select(memory_topic_stats)
            .where(predicate)
            .order_by(memory_topic_stats.c.hits.desc(), memory_topic_stats.c.last_seen_at.desc())
            .limit(limit if limit > 0 else 50)
            .offset(max(0, offset))
        )
        with self._sessions() as session:
            total = int(session.execute(select(func.count()).select_from(memory_topic_stats).where(predicate)).scalar_one())
            rows = session.execute(statement).mappings().all()
        return [_topic_stat(row) for row in rows], total

    def mark_topic_promoted(self, scope: MemoryScope, normalized_key: str) -> None:
        self._require_scope(scope)
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                session.execute(
                    update(memory_topic_stats)
                    .where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.normalized_key == normalized_key,
                    )
                    .values(promoted_at=now, updated_at=now)
                )

    def rename_topic(
        self, scope: MemoryScope, old_key: str, new_key: str, new_label: str
    ) -> bool:
        self._require_scope(scope)
        if not old_key or not new_key or old_key == new_key:
            return False
        now = datetime.now(timezone.utc)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                clash = session.execute(
                    select(memory_topic_stats.c.id).where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.normalized_key == new_key,
                    )
                ).first()
                if clash is not None:
                    return False
                row = session.execute(
                    select(memory_topic_stats).where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.normalized_key == old_key,
                    )
                ).mappings().first()
                if row is None:
                    return False
                aliases = [
                    alias
                    for alias in _topic_aliases(row["aliases"])
                    if normalize_topic_key(alias) != new_key
                ]
                if row["topic"] and not any(
                    normalize_topic_key(alias) == normalize_topic_key(str(row["topic"]))
                    for alias in aliases
                ):
                    aliases.append(str(row["topic"]))
                session.execute(
                    update(memory_topic_stats)
                    .where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.normalized_key == old_key,
                    )
                    .values(
                        topic=new_label,
                        normalized_key=new_key,
                        aliases=aliases[-12:],
                        updated_at=now,
                    )
                )
                return True

    def delete_topic(self, scope: MemoryScope, topic_id: str) -> None:
        self._require_scope(scope)
        with self._sessions() as session:
            with session.begin():
                subject = self._locked_subject(session, scope)
                self._check_generation(scope, subject)
                session.execute(
                    memory_topic_stats.delete().where(
                        memory_topic_stats.c.tenant_id == scope.tenant_id,
                        memory_topic_stats.c.subject_id == scope.subject_id,
                        memory_topic_stats.c.id == topic_id,
                    )
                )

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
        block_updated_at=row["block_updated_at"],
        item_count=int(row["item_count"] or 0),
        last_extracted_at=row["last_extracted_at"],
        extract_cursor=row["extract_cursor"],
        extraction_state=_extraction_state(row["extraction_state"]),
        pending_sessions=_pending_sessions(row["pending_sessions"]),
        extract_scheduled_at=row["extract_scheduled_at"],
        consolidated_at=row["consolidated_at"],
        forced_consolidated_at=row["forced_consolidated_at"],
    )


def _extraction_state(value: object) -> MemoryExtractionState:
    if isinstance(value, (str, bytes, bytearray)):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return MemoryExtractionState()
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


def _pending_sessions(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return ()
    if isinstance(value, list):
        return tuple(session_id for session_id in value if isinstance(session_id, str))
    return ()


def _extraction_session(row: object) -> MemoryExtractionSession:
    return MemoryExtractionSession(
        tenant_id=int(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        session_id=str(row["session_id"]),
        revision=int(row["revision"] or 0),
        cursor=MemoryMessageCursor(row["cursor_at"], str(row["cursor_id"] or "")),
        pending=bool(row["pending"]),
        failure_count=int(row["failure_count"] or 0),
        failure_code=str(row["failure_code"] or ""),
        failed_from=MemoryMessageCursor(row["failed_from_at"], str(row["failed_from_id"] or "")),
        failed_to=MemoryMessageCursor(row["failed_to_at"], str(row["failed_to_id"] or "")),
        failed_at=row["failed_at"],
        updated_at=row["updated_at"],
    )


def _topic_aliases(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return ()
    if isinstance(value, list):
        return tuple(alias for alias in value if isinstance(alias, str))
    return ()


def _topic_stat(row: object, *, aliases: tuple[str, ...] | None = None) -> MemoryTopicStat:
    return MemoryTopicStat(
        id=str(row["id"]),
        tenant_id=int(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        normalized_key=str(row["normalized_key"]),
        topic=str(row["topic"] or ""),
        aliases=_topic_aliases(row["aliases"]) if aliases is None else aliases,
        hits=int(row["hits"] or 0),
        last_seen_at=row["last_seen_at"],
        promoted_at=row["promoted_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _doc_affinity(row: object) -> MemoryDocAffinity:
    return MemoryDocAffinity(
        id=str(row["id"]),
        tenant_id=int(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        knowledge_id=str(row["knowledge_id"]),
        knowledge_base_id=str(row["knowledge_base_id"] or ""),
        title=str(row["title"] or ""),
        hits=int(row["hits"] or 0),
        last_used_at=row["last_used_at"],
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


def _item_values(item: MemoryItem) -> dict[str, object]:
    return {
        "id": item.id,
        "tenant_id": item.tenant_id,
        "subject_id": item.subject_id,
        "kind": item.kind,
        "content": item.content,
        "topic": item.topic,
        "normalized_key": item.normalized_key,
        "importance": item.importance,
        "origin": item.origin,
        "status": item.status,
        "source_session_id": item.source_session_id,
        "source_message_id": item.source_message_id,
        "valid_from": item.valid_from,
        "invalid_at": item.invalid_at,
        "expires_at": item.expires_at,
        "replaces_id": item.replaces_id,
        "superseded_by": item.superseded_by,
        "last_used_at": item.last_used_at,
        "use_count": item.use_count,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


def _insert_tombstone(
    session: Session,
    scope: MemoryScope,
    *,
    topic: str,
    fingerprint: str,
    source_message_id: str,
    now: datetime,
) -> None:
    if not fingerprint:
        return
    values = {
        "id": str(uuid.uuid4()),
        "tenant_id": scope.tenant_id,
        "subject_id": scope.subject_id,
        "topic": topic,
        "fingerprint": fingerprint,
        "source_message_id": source_message_id or None,
        "created_at": now,
    }
    dialect = session.get_bind().dialect.name
    if dialect == "sqlite":
        statement = sqlite_insert(memory_tombstones).values(**values).on_conflict_do_nothing(
            index_elements=[
                memory_tombstones.c.tenant_id,
                memory_tombstones.c.subject_id,
                memory_tombstones.c.fingerprint,
            ]
        )
    elif dialect == "postgresql":
        statement = pg_insert(memory_tombstones).values(**values).on_conflict_do_nothing(
            index_elements=[
                memory_tombstones.c.tenant_id,
                memory_tombstones.c.subject_id,
                memory_tombstones.c.fingerprint,
            ]
        )
    elif dialect in {"mysql", "mariadb"}:
        statement = mysql_insert(memory_tombstones).values(**values).on_duplicate_key_update(
            id=memory_tombstones.c.id
        )
    else:
        statement = insert(memory_tombstones).values(**values)
    session.execute(statement)
    keep = session.execute(
        select(memory_tombstones.c.id)
        .where(
            memory_tombstones.c.tenant_id == scope.tenant_id,
            memory_tombstones.c.subject_id == scope.subject_id,
        )
        .order_by(memory_tombstones.c.created_at.desc())
        .limit(MEMORY_MAX_TOMBSTONES)
    ).scalars().all()
    if len(keep) == MEMORY_MAX_TOMBSTONES:
        session.execute(
            memory_tombstones.delete().where(
                memory_tombstones.c.tenant_id == scope.tenant_id,
                memory_tombstones.c.subject_id == scope.subject_id,
                memory_tombstones.c.id.not_in(keep),
            )
        )


def _assign_item(target: MemoryItem, source: MemoryItem) -> None:
    for name in MemoryItem.__dataclass_fields__:
        setattr(target, name, getattr(source, name))


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _utc_or_now(value: datetime | None, now: datetime) -> datetime:
    return _utc(value) or now


__all__ = [
    "MemoryConflictError",
    "MemoryExtractionLeaseLostError",
    "MemoryGenerationChangedError",
    "MemoryItemNotFoundError",
    "MemoryRepository",
    "MemoryPreviouslyForgottenError",
    "MemorySubjectNotFoundError",
    "memory_items",
    "memory_item_embeddings",
    "memory_doc_affinity",
    "memory_subjects",
    "memory_tombstones",
    "memory_extraction_sessions",
    "memory_topic_stats",
    "metadata",
]
