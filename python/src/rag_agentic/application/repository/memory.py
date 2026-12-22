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
    MemoryItem,
    MemoryScope,
    MemorySubject,
    MemoryTombstone,
    memory_fingerprint,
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
    "MemoryGenerationChangedError",
    "MemoryItemNotFoundError",
    "MemoryRepository",
    "MemoryPreviouslyForgottenError",
    "MemorySubjectNotFoundError",
    "memory_items",
    "memory_item_embeddings",
    "memory_subjects",
    "memory_tombstones",
    "metadata",
]
