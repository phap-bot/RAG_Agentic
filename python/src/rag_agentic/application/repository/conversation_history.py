"""SQL persistence for managed conversation-history knowledge records."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import BigInteger, Column, DateTime, JSON, MetaData, String, Table, Text, insert, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker


metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
knowledge_bases = Table(
    "knowledge_bases",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("embedding_model_id", String(64)),
    Column("deleted_at", DateTime(timezone=True)),
)
knowledges = Table(
    "knowledges",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("type", String(32), nullable=False),
    Column("title", Text, nullable=False),
    Column("source", Text, nullable=False),
    Column("channel", String(32), nullable=False),
    Column("parse_status", String(32), nullable=False),
    Column("enable_status", String(16), nullable=False),
    Column("embedding_model_id", String(64), nullable=False),
    Column("custom_metadata", _json_type, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


class SQLConversationHistoryKnowledgeStore:
    """Create and settle the passage knowledge row used by Chat History."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def create_pending_passage(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        embedding_model_id: str,
        knowledge_id: str,
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._sessions.begin() as session:
            kb_tenant = session.scalar(
                select(knowledge_bases.c.tenant_id).where(
                    knowledge_bases.c.id == knowledge_base_id,
                    knowledge_bases.c.tenant_id == tenant_id,
                    knowledge_bases.c.embedding_model_id == embedding_model_id,
                    knowledge_bases.c.deleted_at.is_(None),
                )
            )
            if kb_tenant is None:
                raise LookupError("conversation history knowledge base is missing or misconfigured")
            session.execute(
                insert(knowledges).values(
                    id=knowledge_id,
                    tenant_id=tenant_id,
                    knowledge_base_id=knowledge_base_id,
                    type="passage",
                    title="",
                    source="",
                    channel="web",
                    parse_status="pending",
                    enable_status="disabled",
                    embedding_model_id=embedding_model_id,
                    custom_metadata={},
                    created_at=now,
                    updated_at=now,
                )
            )

    def mark_enqueue_failed(self, knowledge_id: str) -> None:
        with self._sessions.begin() as session:
            session.execute(
                update(knowledges)
                .where(knowledges.c.id == knowledge_id, knowledges.c.parse_status == "pending")
                .values(parse_status="failed", updated_at=datetime.now(timezone.utc))
            )


__all__ = ["SQLConversationHistoryKnowledgeStore", "knowledge_bases", "knowledges", "metadata"]
