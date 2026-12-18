"""SQL reads and transactional tag association for auto-tag tasks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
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
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.application.knowledge_search_hydration import ChunkRecord

_metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")

_knowledges = Table(
    "knowledges",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("file_name", Text),
    Column("description", Text),
    Column("parse_status", String(32), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)
_knowledge_bases = Table(
    "knowledge_bases",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("type", String(32), nullable=False),
    Column("summary_model_id", String(64)),
    Column("auto_tag_config", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
)
_chunks = Table(
    "chunks",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_id", String(36), nullable=False),
    Column("content", Text, nullable=False),
    Column("chunk_index", Integer, nullable=False, default=0),
    Column("start_at", Integer, nullable=False, default=0),
    Column("parent_chunk_id", String(36), nullable=False, default=""),
    Column("chunk_type", String(32), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)
_knowledge_tags = Table(
    "knowledge_tags",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("seq_id", BigInteger, nullable=False, default=0),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("name", String(128), nullable=False),
    Column("sort_order", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)
_knowledge_tag_relations = Table(
    "knowledge_tag_relations",
    _metadata,
    Column("knowledge_id", String(36), primary_key=True),
    Column("tag_id", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True)),
)


class SQLKnowledgeAutoTagRepository:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_auto_tag_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None:
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledges.c.id,
                        _knowledges.c.tenant_id,
                        _knowledges.c.knowledge_base_id,
                        _knowledges.c.file_name,
                        _knowledges.c.description,
                        _knowledges.c.parse_status,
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

    def get_auto_tag_knowledge_base(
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
                        _knowledge_bases.c.auto_tag_config,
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

    def list_auto_tag_candidates(
        self, tenant_id: int, knowledge_base_id: str, limit: int
    ) -> tuple[tuple[Mapping[str, Any], ...], int]:
        if limit <= 0:
            return (), 0
        filters = (
            _knowledge_tags.c.tenant_id == tenant_id,
            _knowledge_tags.c.knowledge_base_id == knowledge_base_id,
            _knowledge_tags.c.deleted_at.is_(None),
        )
        with self._sessions() as session:
            total = int(
                session.scalar(
                    select(func.count()).select_from(_knowledge_tags).where(*filters)
                )
                or 0
            )
            rows = (
                session.execute(
                    select(_knowledge_tags.c.id, _knowledge_tags.c.name)
                    .where(*filters)
                    .order_by(
                        _knowledge_tags.c.sort_order.asc(),
                        _knowledge_tags.c.created_at.desc(),
                        _knowledge_tags.c.seq_id.desc(),
                    )
                    .limit(limit)
                )
                .mappings()
                .all()
            )
        return tuple(dict(row) for row in rows), total

    def get_knowledge_tags(self, knowledge_id: str) -> tuple[Mapping[str, Any], ...]:
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(_knowledge_tags.c.id, _knowledge_tags.c.name)
                    .select_from(
                        _knowledge_tag_relations.join(
                            _knowledge_tags,
                            _knowledge_tag_relations.c.tag_id == _knowledge_tags.c.id,
                        )
                    )
                    .where(
                        _knowledge_tag_relations.c.knowledge_id == knowledge_id,
                        _knowledge_tags.c.deleted_at.is_(None),
                    )
                )
                .mappings()
                .all()
            )
        return tuple(dict(row) for row in rows)

    def list_auto_tag_chunks(
        self, tenant_id: int, knowledge_id: str, chunk_types: Sequence[str]
    ) -> tuple[ChunkRecord, ...]:
        if not chunk_types:
            return ()
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(
                        _chunks.c.id,
                        _chunks.c.knowledge_id,
                        _chunks.c.tenant_id,
                        _chunks.c.content,
                        _chunks.c.chunk_index,
                        _chunks.c.start_at,
                        _chunks.c.parent_chunk_id,
                        _chunks.c.chunk_type,
                    )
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
        return tuple(
            ChunkRecord(
                id=str(row["id"]),
                tenant_id=int(row["tenant_id"]),
                knowledge_id=str(row["knowledge_id"]),
                content=str(row["content"] or ""),
                chunk_index=int(row["chunk_index"] or 0),
                start_at=int(row["start_at"] or 0),
                parent_chunk_id=str(row["parent_chunk_id"] or ""),
                chunk_type=str(row["chunk_type"] or ""),
            )
            for row in rows
        )

    def list_knowledge_ids_by_tag_ids(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        tag_ids: Sequence[str],
    ) -> tuple[str, ...]:
        """List active document IDs carrying any requested KB tag."""
        unique_ids = tuple(dict.fromkeys(tag_id for tag_id in tag_ids if tag_id))
        if not unique_ids:
            return ()
        statement = (
            select(_knowledges.c.id)
            .select_from(
                _knowledges.join(
                    _knowledge_tag_relations,
                    _knowledge_tag_relations.c.knowledge_id == _knowledges.c.id,
                )
            )
            .where(
                _knowledges.c.tenant_id == tenant_id,
                _knowledges.c.knowledge_base_id == knowledge_base_id,
                _knowledges.c.deleted_at.is_(None),
                _knowledge_tag_relations.c.tag_id.in_(unique_ids),
            )
            .distinct()
        )
        try:
            with self._sessions() as session:
                return tuple(str(value) for value in session.scalars(statement))
        except Exception as exc:
            raise RuntimeError("list knowledge IDs by tags") from exc

    def add_knowledge_tag_relations(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        knowledge_id: str,
        tag_ids: Sequence[str],
    ) -> None:
        unique_ids = tuple(dict.fromkeys(tag_id for tag_id in tag_ids if tag_id))
        if not unique_ids:
            return
        with self._sessions.begin() as session:
            knowledge_count = int(
                session.scalar(
                    select(func.count())
                    .select_from(_knowledges)
                    .where(
                        _knowledges.c.id == knowledge_id,
                        _knowledges.c.tenant_id == tenant_id,
                        _knowledges.c.knowledge_base_id == knowledge_base_id,
                        _knowledges.c.deleted_at.is_(None),
                        _knowledges.c.parse_status.not_in(
                            ("cancelled", "deleting", "failed")
                        ),
                    )
                )
                or 0
            )
            if knowledge_count != 1:
                raise ValueError("knowledge does not belong to the requested tenant and KB")
            tag_count = int(
                session.scalar(
                    select(func.count())
                    .select_from(_knowledge_tags)
                    .where(
                        _knowledge_tags.c.tenant_id == tenant_id,
                        _knowledge_tags.c.knowledge_base_id == knowledge_base_id,
                        _knowledge_tags.c.id.in_(unique_ids),
                        _knowledge_tags.c.deleted_at.is_(None),
                    )
                )
                or 0
            )
            if tag_count != len(unique_ids):
                raise ValueError("one or more tags do not belong to the requested tenant and KB")
            rows = [
                {
                    "knowledge_id": knowledge_id,
                    "tag_id": tag_id,
                    "created_at": datetime.now(timezone.utc),
                }
                for tag_id in unique_ids
            ]
            dialect = session.bind.dialect.name if session.bind is not None else ""
            if dialect == "sqlite":
                statement = sqlite_insert(_knowledge_tag_relations).values(rows)
                session.execute(statement.on_conflict_do_nothing())
            elif dialect == "postgresql":
                statement = pg_insert(_knowledge_tag_relations).values(rows)
                session.execute(statement.on_conflict_do_nothing())
            else:
                session.execute(insert(_knowledge_tag_relations).values(rows))


__all__ = ["SQLKnowledgeAutoTagRepository"]
