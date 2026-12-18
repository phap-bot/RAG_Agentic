"""Tenant-scoped SQL lookup for agent Wiki capability detection."""

from __future__ import annotations

from collections.abc import Mapping
import logging

from sqlalchemy import BigInteger, Column, DateTime, MetaData, String, Table, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON


logger = logging.getLogger(__name__)
metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")

knowledge_bases = Table(
    "knowledge_bases",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("indexing_strategy", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
)


class WikiKnowledgeBaseRepositoryError(RuntimeError):
    """A Wiki KB capability lookup failed at the storage boundary."""


class SQLWikiKnowledgeBaseRepository:
    """Read only the identity and indexing flags needed to expose Wiki tools."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_wiki_capability(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, object] | None:
        if tenant_id <= 0 or not knowledge_base_id:
            return None
        try:
            with self._sessions() as session:
                row = (
                    session.execute(
                        select(
                            knowledge_bases.c.id,
                            knowledge_bases.c.tenant_id,
                            knowledge_bases.c.indexing_strategy,
                        ).where(
                            knowledge_bases.c.id == knowledge_base_id,
                            knowledge_bases.c.tenant_id == tenant_id,
                            knowledge_bases.c.deleted_at.is_(None),
                        )
                    )
                    .mappings()
                    .first()
                )
        except Exception as exc:
            logger.exception("failed to load Wiki capability for knowledge base %s", knowledge_base_id)
            raise WikiKnowledgeBaseRepositoryError(
                "load Wiki knowledge-base capability"
            ) from exc
        return dict(row) if row is not None else None


__all__ = [
    "SQLWikiKnowledgeBaseRepository",
    "WikiKnowledgeBaseRepositoryError",
    "knowledge_bases",
    "metadata",
]
