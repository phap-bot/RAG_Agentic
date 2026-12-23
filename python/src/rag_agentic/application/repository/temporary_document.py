"""Tenant-scoped SQL reads for temporary chat documents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sqlalchemy import BigInteger, Column, DateTime, Integer, MetaData, String, Table, Text, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON


metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
temporary_documents = Table(
    "temporary_documents",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("session_id", String(36), nullable=False),
    Column("resource_ref", Text, nullable=False),
    Column("file_name", String(1024), nullable=False),
    Column("file_type", String(32), nullable=False),
    Column("mime_type", String(255), nullable=False, default=""),
    Column("file_size", BigInteger, nullable=False),
    Column("status", String(16), nullable=False),
    Column("content", Text, nullable=False, default=""),
    Column("chunks", _json_type, nullable=False, default=list),
    Column("image_refs", _json_type, nullable=False, default=list),
    Column("metadata", _json_type, nullable=False, default=dict),
    Column("processing_options", _json_type, nullable=False, default=dict),
    Column("token_count", Integer, nullable=False, default=0),
    Column("chunk_count", Integer, nullable=False, default=0),
    Column("error_message", Text, nullable=False, default=""),
    Column("expires_at", DateTime, nullable=False),
    Column("started_at", DateTime),
    Column("ready_at", DateTime),
    Column("created_at", DateTime),
    Column("updated_at", DateTime),
    Column("deleted_at", DateTime),
)


class SQLTemporaryDocumentRepository:
    """Read a temporary document by tenant and ID, independent of session ID.

    Attachments may be referenced by a forked session while their durable
    temporary-document row remains owned by the parent session. Tenant scope
    is the authorization boundary for this lookup, matching Go GetByID.
    """

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_by_id(self, tenant_id: int, document_id: str) -> Mapping[str, Any] | None:
        if tenant_id <= 0 or not document_id:
            return None
        statement = select(temporary_documents).where(
            temporary_documents.c.tenant_id == tenant_id,
            temporary_documents.c.id == document_id,
            temporary_documents.c.deleted_at.is_(None),
        )
        with self._sessions() as session:
            row = session.execute(statement).mappings().first()
        return dict(row) if row is not None else None


__all__ = ["SQLTemporaryDocumentRepository", "metadata", "temporary_documents"]
