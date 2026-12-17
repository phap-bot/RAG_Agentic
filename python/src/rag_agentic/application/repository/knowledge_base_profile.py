"""SQL persistence for generated knowledge-base profiles.

The adapter only projects fields consumed by aggregation and writes the single
``generated_profile`` column, matching the Go repository contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    MetaData,
    String,
    Table,
    Text,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.application.document_summary import KnowledgeProfile
from rag_agentic.application.knowledge_base_profile import KnowledgeProfileRow

_metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")

_knowledge_bases = Table(
    "knowledge_bases",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("name", String(255), nullable=False, default=""),
    Column("type", String(32), nullable=False),
    Column("is_temporary", Boolean, nullable=False, default=False),
    Column("summary_model_id", String(64)),
    Column("profile_config", _json_type),
    Column("generated_profile", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
)

_knowledges = Table(
    "knowledges",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("title", Text, nullable=False, default=""),
    Column("file_name", Text, nullable=False, default=""),
    Column("file_type", String(64), nullable=False, default=""),
    Column("folder_path", Text, nullable=False, default=""),
    Column("created_at", DateTime(timezone=True)),
    Column("parse_status", String(32), nullable=False),
    Column("enable_status", String(16), nullable=False, default="enabled"),
    Column("profile", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
)

_knowledge_tag_relations = Table(
    "knowledge_tag_relations",
    _metadata,
    Column("knowledge_id", String(36), primary_key=True),
    Column("tag_id", String(36), primary_key=True),
)

_knowledge_tags = Table(
    "knowledge_tags",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("name", String(255), nullable=False),
)


class SQLKnowledgeBaseProfileRepository:
    """Tenant-scoped SQL reads and profile-only persistence."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None:
        with self._sessions() as session:
            row = (
                session.execute(
                    select(
                        _knowledge_bases.c.id,
                        _knowledge_bases.c.tenant_id,
                        _knowledge_bases.c.name,
                        _knowledge_bases.c.type,
                        _knowledge_bases.c.is_temporary,
                        _knowledge_bases.c.summary_model_id,
                        _knowledge_bases.c.profile_config,
                        _knowledge_bases.c.generated_profile,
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

    def list_knowledge_profile_rows(
        self, tenant_id: int, knowledge_base_id: str
    ) -> list[KnowledgeProfileRow]:
        with self._sessions() as session:
            rows = (
                session.execute(
                    select(
                        _knowledges.c.id,
                        _knowledges.c.title,
                        _knowledges.c.file_name,
                        _knowledges.c.file_type,
                        _knowledges.c.folder_path,
                        _knowledges.c.created_at,
                        _knowledges.c.profile,
                    )
                    .where(
                        _knowledges.c.tenant_id == tenant_id,
                        _knowledges.c.knowledge_base_id == knowledge_base_id,
                        _knowledges.c.parse_status.in_(("completed", "finalizing")),
                        _knowledges.c.enable_status == "enabled",
                        _knowledges.c.deleted_at.is_(None),
                    )
                    .order_by(_knowledges.c.created_at.asc())
                )
                .mappings()
                .all()
            )
        return [
            KnowledgeProfileRow(
                id=str(row["id"] or ""),
                title=str(row["title"] or ""),
                file_name=str(row["file_name"] or ""),
                file_type=str(row["file_type"] or ""),
                folder_path=str(row["folder_path"] or ""),
                created_at=row["created_at"],
                profile=_profile(row["profile"]),
            )
            for row in rows
        ]

    def get_knowledge_tags(self, knowledge_ids: Sequence[str]) -> dict[str, list[str]]:
        if not knowledge_ids:
            return {}
        with self._sessions() as session:
            rows = session.execute(
                select(
                    _knowledge_tag_relations.c.knowledge_id,
                    _knowledge_tags.c.name,
                )
                .select_from(
                    _knowledge_tag_relations.join(
                        _knowledge_tags,
                        _knowledge_tag_relations.c.tag_id == _knowledge_tags.c.id,
                    )
                )
                .where(
                    _knowledge_tag_relations.c.knowledge_id.in_(tuple(knowledge_ids))
                )
            ).all()
        result: dict[str, list[str]] = {}
        for knowledge_id, name in rows:
            result.setdefault(str(knowledge_id), []).append(str(name or "").strip())
        for names in result.values():
            names.sort()
        return result

    def update_generated_profile(
        self, knowledge_base_id: str, profile: Mapping[str, Any]
    ) -> None:
        if not knowledge_base_id:
            raise ValueError("knowledge base ID cannot be empty")
        with self._sessions.begin() as session:
            result = session.execute(
                update(_knowledge_bases)
                .where(_knowledge_bases.c.id == knowledge_base_id)
                .values(generated_profile=dict(profile), updated_at=_now())
            )
            if result.rowcount != 1:
                raise LookupError(f"knowledge base {knowledge_base_id} not found")


def _profile(value: object) -> KnowledgeProfile | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, Mapping):
        return None
    raw_topics = value.get("topics")
    topics = (
        tuple(item for item in raw_topics if isinstance(item, str))
        if isinstance(raw_topics, list)
        else ()
    )
    result = KnowledgeProfile(
        gist=str(value.get("gist") or ""),
        topics=topics,
        doc_type=str(value.get("doc_type") or ""),
        typical_question=str(value.get("typical_question") or ""),
    )
    return (
        result
        if any(
            (
                result.gist.strip(),
                result.topics,
                result.doc_type.strip(),
                result.typical_question.strip(),
            )
        )
        else None
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


__all__ = ["SQLKnowledgeBaseProfileRepository"]
