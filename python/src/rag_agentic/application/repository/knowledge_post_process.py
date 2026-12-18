"""SQLAlchemy adapter for the shared Go knowledge-processing schema.

Table definitions here describe only columns this workflow reads or writes;
the database structure and migrations remain owned by the Go application.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.application.knowledge_search_hydration import ChunkRecord

_metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
_bigint_pk = BigInteger().with_variant(Integer(), "sqlite")

_knowledges = Table(
    "knowledges",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("title", Text, nullable=True),
    Column("file_name", Text, nullable=True),
    Column("file_type", String(64), nullable=True),
    Column("folder_path", Text, nullable=True),
    Column("created_at", DateTime(timezone=True)),
    Column("parse_status", String(32), nullable=False),
    Column("enable_status", String(16), nullable=True, default="enabled"),
    Column("description", Text, nullable=False, default=""),
    Column("profile", _json_type),
    Column("custom_metadata", _json_type, nullable=False, default=dict),
    Column("pending_subtasks_count", Integer, nullable=False, default=0),
    Column("summary_status", String(32), nullable=False, default="none"),
    Column("metadata", _json_type),
    Column("error_message", Text, nullable=False, default=""),
    Column("processed_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)

_knowledge_bases = Table(
    "knowledge_bases",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("name", Text, nullable=True, default=""),
    Column("type", String(32)),
    Column("is_temporary", Boolean, nullable=True, default=False),
    Column("summary_model_id", String(64)),
    Column("profile_config", _json_type),
    Column("generated_profile", _json_type),
    Column("embedding_model_id", String(64)),
    Column("vector_store_id", String(64)),
    Column("indexing_strategy", _json_type),
    Column("question_generation_config", _json_type),
    Column("extract_config", _json_type),
    Column("wiki_config", _json_type),
    Column("auto_tag_config", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
)

_chunks = Table(
    "chunks",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_id", String(36), nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("content", Text, nullable=False),
    Column("content_revision", Integer, nullable=False, default=0),
    Column("chunk_index", Integer, nullable=False, default=0),
    Column("is_enabled", Boolean, nullable=False, default=True),
    Column("index_status", String(16), nullable=False, default=""),
    Column("start_at", Integer, nullable=False, default=0),
    Column("end_at", Integer, nullable=False, default=0),
    Column("pre_chunk_id", String(36), nullable=False, default=""),
    Column("next_chunk_id", String(36), nullable=False, default=""),
    Column("chunk_type", String(32), nullable=False),
    Column("parent_chunk_id", String(36), nullable=False, default=""),
    Column("relation_chunks", _json_type),
    Column("metadata", _json_type),
    Column("image_info", Text, nullable=False, default=""),
    Column("context_header", Text, nullable=False, default=""),
    Column("source_locators", _json_type),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)

_processing_spans = Table(
    "knowledge_processing_spans",
    _metadata,
    Column("id", _bigint_pk, primary_key=True, autoincrement=True),
    Column("knowledge_id", String(36), nullable=False),
    Column("attempt", Integer, nullable=False),
)

_pending_ops = Table(
    "task_pending_ops",
    _metadata,
    Column("id", _bigint_pk, primary_key=True, autoincrement=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("task_type", String(64), nullable=False),
    Column("scope", String(32), nullable=False),
    Column("scope_id", String(64), nullable=False),
    Column("op", String(32), nullable=False),
    Column("dedup_key", Text, nullable=False, default=""),
    Column("payload", _json_type, nullable=False),
    Column("fail_count", Integer, nullable=False, default=0),
    Column("enqueued_at", DateTime(timezone=True), nullable=False),
)


class SQLKnowledgePostProcessRepository:
    """Tenant-scoped reads and atomic state handoffs for post-processing."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_knowledge_by_id_only(self, knowledge_id: str) -> Mapping[str, Any] | None:
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledges.c.id,
                        _knowledges.c.tenant_id,
                        _knowledges.c.knowledge_base_id,
                        _knowledges.c.parse_status,
                        _knowledges.c.metadata,
                    ).where(
                        _knowledges.c.id == knowledge_id,
                        _knowledges.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def get_knowledge_base_by_id_only(
        self, knowledge_base_id: str
    ) -> Mapping[str, Any] | None:
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledge_bases.c.id,
                        _knowledge_bases.c.tenant_id,
                        _knowledge_bases.c.type,
                        _knowledge_bases.c.summary_model_id,
                        _knowledge_bases.c.indexing_strategy,
                        _knowledge_bases.c.question_generation_config,
                        _knowledge_bases.c.extract_config,
                        _knowledge_bases.c.wiki_config,
                        _knowledge_bases.c.auto_tag_config,
                    ).where(
                        _knowledge_bases.c.id == knowledge_base_id,
                        _knowledge_bases.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def latest_attempt(self, knowledge_id: str) -> int:
        with self._sessions() as session:
            attempt = session.scalar(
                select(func.coalesce(func.max(_processing_spans.c.attempt), 0)).where(
                    _processing_spans.c.knowledge_id == knowledge_id
                )
            )
        return int(attempt or 0)

    def list_chunks_by_knowledge_id_and_types(
        self, tenant_id: int, knowledge_id: str, chunk_types: Sequence[str]
    ) -> tuple[ChunkRecord, ...]:
        if not chunk_types:
            return ()
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(_chunks)
                    .where(
                        _chunks.c.tenant_id == tenant_id,
                        _chunks.c.knowledge_id == knowledge_id,
                        _chunks.c.chunk_type.in_(tuple(chunk_types)),
                        _chunks.c.deleted_at.is_(None),
                    )
                    .order_by(_chunks.c.chunk_index.asc())
                )
                .mappings()
                .all()
            )
        return tuple(_chunk_record(row) for row in rows)

    def get_question_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None:
        """Read the bounded document fields needed by question enrichment."""
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledges.c.id,
                        _knowledges.c.tenant_id,
                        _knowledges.c.knowledge_base_id,
                        _knowledges.c.parse_status,
                        _knowledges.c.title,
                        _knowledges.c.metadata,
                    ).where(
                        _knowledges.c.id == knowledge_id,
                        _knowledges.c.tenant_id == tenant_id,
                        _knowledges.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def get_question_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None:
        """Read question model, embedding model, and indexing policy."""
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledge_bases.c.id,
                        _knowledge_bases.c.tenant_id,
                        _knowledge_bases.c.type,
                        _knowledge_bases.c.summary_model_id,
                        _knowledge_bases.c.embedding_model_id,
                        _knowledge_bases.c.indexing_strategy,
                        _knowledge_bases.c.question_generation_config,
                        _knowledge_bases.c.extract_config,
                    ).where(
                        _knowledge_bases.c.id == knowledge_base_id,
                        _knowledge_bases.c.tenant_id == tenant_id,
                        _knowledge_bases.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def get_graph_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None:
        """Read the attempt state and process overrides for graph extraction."""
        return self.get_question_knowledge(tenant_id, knowledge_id)

    def get_graph_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None:
        """Read graph extraction and model configuration for one workspace KB."""
        return self.get_question_knowledge_base(tenant_id, knowledge_base_id)

    def get_graph_chunk(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        chunk_id: str,
    ) -> Mapping[str, Any] | None:
        """Load a live source chunk, optionally using legacy task bindings."""
        conditions = [
            _chunks.c.id == chunk_id,
            _chunks.c.tenant_id == tenant_id,
            _chunks.c.deleted_at.is_(None),
        ]
        if knowledge_id:
            conditions.append(_chunks.c.knowledge_id == knowledge_id)
        if knowledge_base_id:
            conditions.append(_chunks.c.knowledge_base_id == knowledge_base_id)
        with self._sessions() as session:
            row = (
                session.execute(select(_chunks).where(*conditions))
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def get_question_chunks(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        chunk_ids: Sequence[str],
    ) -> tuple[ChunkRecord, ...]:
        if not chunk_ids:
            return ()
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(_chunks).where(
                        _chunks.c.tenant_id == tenant_id,
                        _chunks.c.knowledge_id == knowledge_id,
                        _chunks.c.knowledge_base_id == knowledge_base_id,
                        _chunks.c.id.in_(tuple(dict.fromkeys(chunk_ids))),
                        _chunks.c.chunk_type == "text",
                        _chunks.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .all()
            )
        return tuple(_chunk_record(row) for row in rows)

    def list_question_chunks(
        self, tenant_id: int, knowledge_id: str, knowledge_base_id: str
    ) -> tuple[ChunkRecord, ...]:
        """Read all live text chunks for legacy whole-document task payloads."""
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(_chunks).where(
                        _chunks.c.tenant_id == tenant_id,
                        _chunks.c.knowledge_id == knowledge_id,
                        _chunks.c.knowledge_base_id == knowledge_base_id,
                        _chunks.c.chunk_type == "text",
                        _chunks.c.deleted_at.is_(None),
                    ).order_by(_chunks.c.start_at.asc(), _chunks.c.id.asc())
                )
                .mappings()
                .all()
            )
        return tuple(_chunk_record(row) for row in rows)

    def get_question_image_info(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        parent_chunk_ids: Sequence[str],
    ) -> Mapping[str, str]:
        if not parent_chunk_ids:
            return {}
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(_chunks.c.parent_chunk_id, _chunks.c.image_info).where(
                        _chunks.c.tenant_id == tenant_id,
                        _chunks.c.knowledge_id == knowledge_id,
                        _chunks.c.knowledge_base_id == knowledge_base_id,
                        _chunks.c.parent_chunk_id.in_(tuple(dict.fromkeys(parent_chunk_ids))),
                        _chunks.c.chunk_type.in_(("image_ocr", "image_caption")),
                        _chunks.c.is_enabled.is_(True),
                        _chunks.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .all()
            )
        grouped: dict[str, list[Any]] = {}
        for row in rows:
            parent_id = str(row["parent_chunk_id"] or "")
            try:
                infos = json.loads(row["image_info"] or "[]")
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(infos, list):
                grouped.setdefault(parent_id, []).extend(
                    item for item in infos if isinstance(item, Mapping)
                )
        result: dict[str, str] = {}
        for parent_id, infos in grouped.items():
            by_url: dict[str, dict[str, Any]] = {}
            for raw in infos:
                item = dict(raw)
                key = str(item.get("url") or item.get("original_url") or "")
                if not key:
                    continue
                existing = by_url.setdefault(key, item)
                for field in ("ocr_text", "caption"):
                    if item.get(field):
                        existing[field] = item[field]
            result[parent_id] = json.dumps(
                [by_url[key] for key in sorted(by_url)],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return result

    def update_generated_questions(
        self,
        tenant_id: int,
        knowledge_id: str,
        chunk_id: str,
        expected_revision: int,
        metadata: Mapping[str, Any],
    ) -> bool:
        """CAS question metadata against the body revision read by the worker."""
        with self._sessions.begin() as session:
            result = session.execute(
                update(_chunks)
                .where(
                    _chunks.c.id == chunk_id,
                    _chunks.c.tenant_id == tenant_id,
                    _chunks.c.knowledge_id == knowledge_id,
                    _chunks.c.chunk_type == "text",
                    _chunks.c.content_revision == expected_revision,
                    _chunks.c.deleted_at.is_(None),
                )
                .values(metadata=dict(metadata), updated_at=_now())
            )
        return result.rowcount == 1

    def complete_processing_without_subtasks(
        self, tenant_id: int, knowledge_id: str
    ) -> bool:
        now = _now()
        statement = (
            update(_knowledges)
            .where(
                _knowledges.c.id == knowledge_id,
                _knowledges.c.tenant_id == tenant_id,
                _knowledges.c.parse_status == "processing",
                _knowledges.c.deleted_at.is_(None),
            )
            .values(
                parse_status="completed",
                summary_status="none",
                pending_subtasks_count=0,
                error_message="",
                processed_at=now,
                updated_at=now,
            )
        )
        with self._sessions.begin() as session:
            result = session.execute(statement)
        return result.rowcount == 1

    def set_finalizing(
        self, tenant_id: int, knowledge_id: str, expected_subtasks: int
    ) -> bool:
        now = _now()
        statement = (
            update(_knowledges)
            .where(
                _knowledges.c.id == knowledge_id,
                _knowledges.c.tenant_id == tenant_id,
                _knowledges.c.parse_status == "processing",
                _knowledges.c.deleted_at.is_(None),
            )
            .values(
                parse_status="finalizing",
                pending_subtasks_count=max(0, expected_subtasks),
                error_message="",
                updated_at=now,
            )
        )
        with self._sessions.begin() as session:
            result = session.execute(statement)
        return result.rowcount == 1

    def seed_finalizing_with_wiki_op(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        expected_subtasks: int,
        pending_op: Mapping[str, Any],
    ) -> bool:
        if not knowledge_id or expected_subtasks <= 0:
            raise ValueError(
                "wiki finalizing handoff needs knowledge and positive slots"
            )
        now = _now()
        with self._sessions.begin() as session:
            kb = session.execute(
                select(_knowledge_bases.c.id)
                .where(
                    _knowledge_bases.c.id == knowledge_base_id,
                    _knowledge_bases.c.tenant_id == tenant_id,
                    _knowledge_bases.c.deleted_at.is_(None),
                )
                .with_for_update(read=True)
            ).first()
            if kb is None:
                return False
            updated = session.execute(
                update(_knowledges)
                .where(
                    _knowledges.c.id == knowledge_id,
                    _knowledges.c.tenant_id == tenant_id,
                    _knowledges.c.knowledge_base_id == knowledge_base_id,
                    _knowledges.c.parse_status == "processing",
                    _knowledges.c.deleted_at.is_(None),
                )
                .values(
                    parse_status="finalizing",
                    pending_subtasks_count=expected_subtasks,
                    updated_at=now,
                )
            )
            if updated.rowcount != 1:
                return False
            session.execute(
                insert(_pending_ops).values(
                    tenant_id=tenant_id,
                    task_type="wiki:ingest",
                    scope="knowledge_base",
                    scope_id=knowledge_base_id,
                    op="ingest",
                    dedup_key=knowledge_id,
                    payload=dict(pending_op),
                    fail_count=0,
                    enqueued_at=now,
                )
            )
        return True

    def release_subtask_slot(
        self, tenant_id: int, knowledge_id: str, attempt: int
    ) -> None:
        now = _now()
        with self._sessions.begin() as session:
            if attempt > 0:
                # A no-op write serializes the latest-attempt read with a new
                # finalizing seed, including on SQLite's writer-lock model.
                session.execute(
                    update(_knowledges)
                    .where(
                        _knowledges.c.id == knowledge_id,
                        _knowledges.c.tenant_id == tenant_id,
                        _knowledges.c.deleted_at.is_(None),
                    )
                    .values(pending_subtasks_count=_knowledges.c.pending_subtasks_count)
                )
                latest_attempt = session.scalar(
                    select(
                        func.coalesce(func.max(_processing_spans.c.attempt), 0)
                    ).where(_processing_spans.c.knowledge_id == knowledge_id)
                )
                if int(latest_attempt or 0) > attempt:
                    return

            session.execute(
                update(_knowledges)
                .where(
                    _knowledges.c.id == knowledge_id,
                    _knowledges.c.tenant_id == tenant_id,
                    _knowledges.c.pending_subtasks_count > 0,
                    _knowledges.c.deleted_at.is_(None),
                )
                .values(
                    pending_subtasks_count=_knowledges.c.pending_subtasks_count - 1,
                    updated_at=now,
                )
            )
            session.execute(
                update(_knowledges)
                .where(
                    _knowledges.c.id == knowledge_id,
                    _knowledges.c.tenant_id == tenant_id,
                    _knowledges.c.parse_status == "finalizing",
                    _knowledges.c.pending_subtasks_count == 0,
                    _knowledges.c.deleted_at.is_(None),
                )
                .values(
                    parse_status="completed",
                    error_message="",
                    processed_at=now,
                    updated_at=now,
                )
            )

    def update_summary_status(
        self, tenant_id: int, knowledge_id: str, status: str
    ) -> None:
        with self._sessions.begin() as session:
            session.execute(
                update(_knowledges)
                .where(
                    _knowledges.c.id == knowledge_id,
                    _knowledges.c.tenant_id == tenant_id,
                    _knowledges.c.deleted_at.is_(None),
                )
                .values(summary_status=status, updated_at=_now())
            )

    def get_summary_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None:
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledges.c.id,
                        _knowledges.c.tenant_id,
                        _knowledges.c.knowledge_base_id,
                        _knowledges.c.parse_status,
                        _knowledges.c.title,
                        _knowledges.c.description,
                        _knowledges.c.profile,
                        _knowledges.c.metadata,
                        _knowledges.c.custom_metadata,
                    ).where(
                        _knowledges.c.id == knowledge_id,
                        _knowledges.c.tenant_id == tenant_id,
                        _knowledges.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def get_summary_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None:
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledge_bases.c.id,
                        _knowledge_bases.c.tenant_id,
                        _knowledge_bases.c.type,
                        _knowledge_bases.c.summary_model_id,
                        _knowledge_bases.c.embedding_model_id,
                        _knowledge_bases.c.vector_store_id,
                        _knowledge_bases.c.indexing_strategy,
                        _knowledge_bases.c.question_generation_config,
                    ).where(
                        _knowledge_bases.c.id == knowledge_base_id,
                        _knowledge_bases.c.tenant_id == tenant_id,
                        _knowledge_bases.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def update_summary(
        self,
        tenant_id: int,
        knowledge_id: str,
        *,
        description: str,
        profile: Mapping[str, Any] | None,
        status: str,
    ) -> bool:
        with self._sessions.begin() as session:
            result = session.execute(
                update(_knowledges)
                .where(
                    _knowledges.c.id == knowledge_id,
                    _knowledges.c.tenant_id == tenant_id,
                    _knowledges.c.deleted_at.is_(None),
                )
                .values(
                    description=description,
                    profile=dict(profile) if profile is not None else None,
                    summary_status=status,
                    updated_at=_now(),
                )
            )
        return result.rowcount == 1

    def summary_source_is_current(
        self,
        tenant_id: int,
        knowledge_id: str,
        custom_metadata: Any,
        chunks: Sequence[ChunkRecord],
    ) -> bool:
        """Fence summary publication against metadata or edited chunk changes."""
        with self._sessions() as session:
            current_metadata = session.scalar(
                select(_knowledges.c.custom_metadata).where(
                    _knowledges.c.id == knowledge_id,
                    _knowledges.c.tenant_id == tenant_id,
                    _knowledges.c.deleted_at.is_(None),
                )
            )
            if current_metadata != custom_metadata:
                return False
            for chunk in chunks:
                row = session.execute(
                    select(_chunks.c.content_revision, _chunks.c.is_enabled).where(
                        _chunks.c.id == chunk.id,
                        _chunks.c.tenant_id == tenant_id,
                        _chunks.c.knowledge_id == knowledge_id,
                        _chunks.c.deleted_at.is_(None),
                    )
                ).first()
                if (
                    row is None
                    or int(row.content_revision or 0) != chunk.content_revision
                    or bool(row.is_enabled) != chunk.enabled
                ):
                    return False
        return True

    def upsert_summary_chunk(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        parent_chunk_id: str,
        content: str,
    ) -> Mapping[str, Any]:
        now = _now()
        with self._sessions.begin() as session:
            existing = session.execute(
                select(_chunks.c.id, _chunks.c.chunk_index)
                .where(
                    _chunks.c.tenant_id == tenant_id,
                    _chunks.c.knowledge_id == knowledge_id,
                    _chunks.c.chunk_type == "summary",
                    _chunks.c.deleted_at.is_(None),
                )
                .order_by(_chunks.c.chunk_index.asc())
                .limit(1)
            ).first()
            if existing is not None:
                session.execute(
                    update(_chunks)
                    .where(_chunks.c.id == existing.id)
                    .values(
                        content=content, parent_chunk_id=parent_chunk_id, updated_at=now
                    )
                )
                identifier, index = str(existing.id), int(existing.chunk_index)
            else:
                index = (
                    int(
                        session.scalar(
                            select(
                                func.coalesce(func.max(_chunks.c.chunk_index), 0)
                            ).where(
                                _chunks.c.tenant_id == tenant_id,
                                _chunks.c.knowledge_id == knowledge_id,
                                _chunks.c.deleted_at.is_(None),
                            )
                        )
                        or 0
                    )
                    + 1
                )
                identifier = str(uuid4())
                session.execute(
                    insert(_chunks).values(
                        id=identifier,
                        tenant_id=tenant_id,
                        knowledge_id=knowledge_id,
                        knowledge_base_id=knowledge_base_id,
                        content=content,
                        content_revision=0,
                        chunk_index=index,
                        is_enabled=True,
                        index_status="",
                        start_at=0,
                        end_at=0,
                        pre_chunk_id="",
                        next_chunk_id="",
                        chunk_type="summary",
                        parent_chunk_id=parent_chunk_id,
                        relation_chunks=None,
                        metadata=None,
                        image_info="",
                        context_header="",
                        source_locators=[],
                        created_at=now,
                        updated_at=now,
                        deleted_at=None,
                    )
                )
        return {
            "id": identifier,
            "tenant_id": tenant_id,
            "knowledge_id": knowledge_id,
            "knowledge_base_id": knowledge_base_id,
            "content": content,
            "chunk_index": index,
            "is_enabled": True,
            "chunk_type": "summary",
            "parent_chunk_id": parent_chunk_id,
        }


def _chunk_record(row: Mapping[str, Any]) -> ChunkRecord:
    relations = row["relation_chunks"]
    if isinstance(relations, list):
        relations = tuple(item for item in relations if isinstance(item, str))
    locators = row["source_locators"]
    if not isinstance(locators, (list, tuple)):
        locators = ()
    return ChunkRecord(
        id=str(row["id"]),
        knowledge_id=str(row["knowledge_id"] or ""),
        content=str(row["content"] or ""),
        knowledge_base_id=str(row["knowledge_base_id"] or ""),
        content_revision=int(row["content_revision"] or 0),
        chunk_index=int(row["chunk_index"] or 0),
        enabled=bool(row["is_enabled"]),
        index_status=str(row["index_status"] or ""),
        start_at=int(row["start_at"] or 0),
        end_at=int(row["end_at"] or 0),
        previous_chunk_id=str(row["pre_chunk_id"] or ""),
        next_chunk_id=str(row["next_chunk_id"] or ""),
        chunk_type=str(row["chunk_type"] or ""),
        parent_chunk_id=str(row["parent_chunk_id"] or ""),
        relation_chunks_json=relations,
        metadata_json=row["metadata"],
        image_info_json=str(row["image_info"] or ""),
        context_header=str(row["context_header"] or ""),
        source_locators=tuple(
            locator for locator in locators if isinstance(locator, Mapping)
        ),
        tenant_id=int(row["tenant_id"] or 0),
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


__all__ = ["SQLKnowledgePostProcessRepository"]
