"""Transactional persistence for chunks produced by the Python ingest flow.

Behavioral port of Go ``application/repository/chunk.go``'s CreateChunks.
The database schema and generated sequence IDs remain owned by the existing
Go migrations; this writer only inserts rows into that shared schema.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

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
    delete,
    insert,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.application.knowledge_chunking import PersistedKnowledgeChunk


_BATCH_SIZE = 500
_json_type = JSON().with_variant(JSONB(), "postgresql")
_metadata = MetaData()
_chunks = Table(
    "chunks",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_id", String(36), nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("tag_id", String(36), nullable=False),
    Column("content", Text, nullable=False),
    Column("source_content", Text, nullable=False),
    Column("content_revision", Integer, nullable=False),
    Column("index_status", String(16), nullable=False),
    Column("last_editor_id", String(64), nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("is_enabled", Boolean, nullable=False),
    Column("flags", Integer, nullable=False),
    Column("status", Integer, nullable=False),
    Column("start_at", Integer, nullable=False),
    Column("end_at", Integer, nullable=False),
    Column("pre_chunk_id", String(36), nullable=False),
    Column("next_chunk_id", String(36), nullable=False),
    Column("chunk_type", String(20), nullable=False),
    Column("parent_chunk_id", String(36), nullable=False),
    Column("relation_chunks", _json_type),
    Column("indirect_relation_chunks", _json_type),
    Column("metadata", _json_type),
    Column("content_hash", String(64), nullable=False),
    Column("image_info", Text, nullable=False),
    Column("context_header", Text, nullable=False),
    Column("source_locators", _json_type),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


class ChunkWriter(Protocol):
    def create_chunks(self, chunks: Sequence[PersistedKnowledgeChunk]) -> None: ...

    def delete_chunks_by_id_list(self, chunk_ids: Sequence[str]) -> None: ...


class SQLChunkWriter:
    """Insert prepared chunk rows atomically in bounded SQL batches."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        batch_size: int = _BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("chunk insert batch size must be positive")
        self._sessions = sessions
        self._batch_size = batch_size

    def create_chunks(self, chunks: Sequence[PersistedKnowledgeChunk]) -> None:
        if not chunks:
            return
        values = [_insert_values(chunk) for chunk in chunks]
        with self._sessions.begin() as session:
            statement = insert(_chunks)
            for start in range(0, len(values), self._batch_size):
                session.execute(statement, values[start : start + self._batch_size])

    def delete_chunks_by_id_list(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        unique_ids = tuple(dict.fromkeys(chunk_ids))
        with self._sessions.begin() as session:
            for start in range(0, len(unique_ids), self._batch_size):
                session.execute(
                    delete(_chunks).where(
                        _chunks.c.id.in_(unique_ids[start : start + self._batch_size])
                    )
                )


def _insert_values(chunk: PersistedKnowledgeChunk) -> dict[str, object]:
    return {
        "id": chunk.id,
        "tenant_id": chunk.tenant_id,
        "knowledge_id": chunk.knowledge_id,
        "knowledge_base_id": chunk.knowledge_base_id,
        "tag_id": "",
        "content": _clean_utf8(chunk.content),
        # Go deliberately leaves SourceContent empty on initial ingestion.
        "source_content": "",
        "content_revision": 0,
        "index_status": "ready",
        "last_editor_id": "",
        "chunk_index": chunk.chunk_index,
        "is_enabled": chunk.is_enabled,
        "flags": chunk.flags,
        "status": chunk.status,
        "start_at": chunk.start_at,
        "end_at": chunk.end_at,
        "pre_chunk_id": chunk.pre_chunk_id,
        "next_chunk_id": chunk.next_chunk_id,
        "chunk_type": chunk.chunk_type,
        "parent_chunk_id": chunk.parent_chunk_id,
        "relation_chunks": None,
        "indirect_relation_chunks": None,
        "metadata": None,
        "content_hash": "",
        "image_info": "",
        "context_header": _clean_utf8(chunk.context_header),
        "source_locators": [dict(locator) for locator in chunk.source_locators] or None,
        "created_at": chunk.created_at,
        "updated_at": chunk.updated_at,
    }


def _clean_utf8(value: str) -> str:
    """Drop NUL and surrogate code points, like Go CleanInvalidUTF8."""
    return "".join(
        character
        for character in value
        if character != "\x00" and not 0xD800 <= ord(character) <= 0xDFFF
    )


__all__ = ["ChunkWriter", "SQLChunkWriter"]
