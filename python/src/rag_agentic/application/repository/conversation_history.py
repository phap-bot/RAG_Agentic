"""SQL persistence for managed conversation-history knowledge records."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone

from sqlalchemy import BigInteger, Column, DateTime, Integer, JSON, MetaData, String, Table, Text, insert, select, update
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
tenants = Table(
    "tenants",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("chat_history_config", _json_type),
    Column("retrieval_config", _json_type),
)


class SQLConversationHistorySettingsRepository:
    """Read only the tenant settings required by history indexing and search."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_conversation_history_settings(
        self, tenant_id: int
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        if tenant_id <= 0:
            return {}, {}
        with self._sessions() as session:
            row = session.execute(
                select(tenants.c.chat_history_config, tenants.c.retrieval_config).where(
                    tenants.c.id == tenant_id
                )
            ).first()
        if row is None:
            return {}, {}
        return _mapping(row[0]), _mapping(row[1])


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


def _mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        import json

        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


__all__ = [
    "SQLConversationHistoryKnowledgeStore",
    "SQLConversationHistorySettingsRepository",
    "knowledge_bases",
    "knowledges",
    "metadata",
    "tenants",
]
