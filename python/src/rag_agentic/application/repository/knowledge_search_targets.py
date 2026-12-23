"""SQL storage adapter for KnowledgeQA search-target construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.repository.knowledge_auto_tag import SQLKnowledgeAutoTagRepository
from rag_agentic.application.repository.knowledge_search import (
    KnowledgeSearchReadAuthorizer,
    KnowledgeSearchStorageError,
    knowledge_bases,
    SQLKnowledgeSearchHydrationStorage,
)


class SQLKnowledgeSearchTargetAccess:
    """Load KB metadata, authorized documents, and document tag matches."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        authorizer: KnowledgeSearchReadAuthorizer,
    ) -> None:
        self._sessions = sessions
        self._authorizer = authorizer
        self._documents = SQLKnowledgeSearchHydrationStorage(sessions, authorizer)
        self._tags = SQLKnowledgeAutoTagRepository(sessions)

    def get_knowledge_bases_by_ids_only(
        self, knowledge_base_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]:
        if not knowledge_base_ids:
            return ()
        statement = select(
            knowledge_bases.c.id,
            knowledge_bases.c.tenant_id,
            knowledge_bases.c.type,
        ).where(
            knowledge_bases.c.id.in_(tuple(dict.fromkeys(knowledge_base_ids))),
            knowledge_bases.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                return tuple(dict(row) for row in session.execute(statement).mappings())
        except Exception as exc:
            raise KnowledgeSearchStorageError("load search target knowledge bases") from exc

    def can_read_knowledge_base(self, knowledge_base_id: str, owner_tenant_id: int) -> bool:
        try:
            return self._authorizer.can_read(knowledge_base_id, owner_tenant_id)
        except Exception:
            return False

    def get_knowledge_batch_with_shared_access(
        self, tenant_id: int, knowledge_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]:
        try:
            records = self._documents.fetch_knowledge_by_ids(tenant_id, knowledge_ids)
        except Exception as exc:
            raise KnowledgeSearchStorageError("load search target documents") from exc
        return tuple(
            {
                "id": row.id,
                "tenant_id": row.tenant_id,
                "knowledge_base_id": row.knowledge_base_id,
                "title": row.title,
                "file_name": row.filename,
                "file_type": row.file_type,
                "file_size": row.file_size,
                "created_at": row.created_at,
            }
            for row in records
        )

    def list_knowledge_ids_by_tag_ids(
        self, tenant_id: int, knowledge_base_id: str, tag_ids: Sequence[str]
    ) -> Sequence[str]:
        try:
            return self._tags.list_knowledge_ids_by_tag_ids(
                tenant_id, knowledge_base_id, tag_ids
            )
        except Exception as exc:
            raise KnowledgeSearchStorageError("resolve document tag scope") from exc


__all__ = ["SQLKnowledgeSearchTargetAccess"]
