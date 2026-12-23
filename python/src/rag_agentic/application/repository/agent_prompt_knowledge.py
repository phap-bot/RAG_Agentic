"""SQL reads for knowledge metadata rendered in an agent prompt."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sqlalchemy import BigInteger, Column, DateTime, Integer, MetaData, String, Table, Text, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.application.agent_prompt_context import KnowledgeListingPage


_metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")

_knowledges = Table(
    "knowledges",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("type", String(50), nullable=False),
    Column("parse_status", String(50), nullable=False),
    Column("title", String(255), nullable=False),
    Column("description", Text),
    Column("file_name", String(255)),
    Column("file_type", String(50)),
    Column("file_size", BigInteger),
    Column("created_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)

_chunks = Table(
    "chunks",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("knowledge_id", String(36), nullable=False),
    Column("chunk_type", String(20), nullable=False),
    Column("status", Integer, nullable=False),
    Column("metadata", _json_type),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)


class SQLAgentPromptKnowledgeRepository:
    """Read FAQ entries and completed documents under an authorized KB tenant."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def list_faq_entries(
        self, tenant_id: int, knowledge_base_id: str, *, page: int, page_size: int
    ) -> KnowledgeListingPage:
        """List indexed FAQ chunks using Go's stable updated-at descending order."""
        offset = max(page - 1, 0) * max(page_size, 0)
        container = (
            select(_knowledges.c.id)
            .where(
                _knowledges.c.tenant_id == tenant_id,
                _knowledges.c.knowledge_base_id == knowledge_base_id,
                _knowledges.c.type == "faq",
                _knowledges.c.deleted_at.is_(None),
            )
            .limit(1)
            .scalar_subquery()
        )
        filters = (
            _chunks.c.tenant_id == tenant_id,
            _chunks.c.knowledge_base_id == knowledge_base_id,
            _chunks.c.knowledge_id == container,
            _chunks.c.chunk_type == "faq",
            _chunks.c.status.in_((0, 2)),
            _chunks.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                total = session.scalar(select(func.count()).select_from(_chunks).where(*filters)) or 0
                rows = session.execute(
                    select(
                        _chunks.c.id.label("chunk_id"),
                        _chunks.c.knowledge_id,
                        _chunks.c.knowledge_base_id,
                        _chunks.c.metadata,
                        _chunks.c.created_at,
                    )
                    .where(*filters)
                    .order_by(_chunks.c.updated_at.desc(), _chunks.c.id.desc())
                    .offset(offset)
                    .limit(max(page_size, 0))
                ).mappings().all()
        except Exception as exc:
            raise RuntimeError("failed to list prompt FAQ entries") from exc

        items = []
        for row in rows:
            faq = row["metadata"] if isinstance(row["metadata"], Mapping) else {}
            items.append(
                {
                    "chunk_id": str(row["chunk_id"] or ""),
                    "knowledge_id": str(row["knowledge_id"] or ""),
                    "knowledge_base_id": str(row["knowledge_base_id"] or ""),
                    "standard_question": _string(faq.get("standard_question")),
                    "similar_questions": _strings(faq.get("similar_questions")),
                    "answers": _strings(faq.get("answers")),
                    "created_at": row["created_at"],
                }
            )
        return KnowledgeListingPage(total=int(total), items=tuple(items))

    def list_completed_knowledge(
        self, tenant_id: int, knowledge_base_id: str, *, page: int, page_size: int
    ) -> KnowledgeListingPage:
        """List completed documents by creation time, matching the Go default sort."""
        offset = max(page - 1, 0) * max(page_size, 0)
        filters = (
            _knowledges.c.tenant_id == tenant_id,
            _knowledges.c.knowledge_base_id == knowledge_base_id,
            _knowledges.c.parse_status == "completed",
            _knowledges.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                total = session.scalar(select(func.count()).select_from(_knowledges).where(*filters)) or 0
                rows = session.execute(
                    select(
                        _knowledges.c.id,
                        _knowledges.c.title,
                        _knowledges.c.description,
                        _knowledges.c.file_name,
                        _knowledges.c.file_type,
                        _knowledges.c.file_size,
                        _knowledges.c.created_at,
                    )
                    .where(*filters)
                    .order_by(_knowledges.c.created_at.desc(), _knowledges.c.id.asc())
                    .offset(offset)
                    .limit(max(page_size, 0))
                ).mappings().all()
        except Exception as exc:
            raise RuntimeError("failed to list prompt knowledge documents") from exc
        return KnowledgeListingPage(total=int(total), items=tuple(dict(row) for row in rows))


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


__all__ = ["SQLAgentPromptKnowledgeRepository"]
