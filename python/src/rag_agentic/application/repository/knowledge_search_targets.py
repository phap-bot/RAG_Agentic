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
            knowledge_bases.c.name,
            knowledge_bases.c.description,
            knowledge_bases.c.type,
            knowledge_bases.c.is_temporary,
            knowledge_bases.c.indexing_strategy,
            knowledge_bases.c.extract_config,
            knowledge_bases.c.question_generation_config,
            knowledge_bases.c.generated_profile,
        ).where(
            knowledge_bases.c.id.in_(tuple(dict.fromkeys(knowledge_base_ids))),
            knowledge_bases.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                return tuple(dict(row) for row in session.execute(statement).mappings())
        except Exception as exc:
            raise KnowledgeSearchStorageError("load search target knowledge bases") from exc

    def get_knowledge_base_by_id_for_tenant(
        self, knowledge_base_id: str, tenant_id: int
    ) -> Mapping[str, Any] | None:
        """Read prompt metadata for a KB under its resolved owner tenant."""
        if tenant_id <= 0 or not knowledge_base_id:
            return None
        statement = select(
            knowledge_bases.c.id,
            knowledge_bases.c.tenant_id,
            knowledge_bases.c.name,
            knowledge_bases.c.description,
            knowledge_bases.c.type,
            knowledge_bases.c.is_temporary,
            knowledge_bases.c.indexing_strategy,
            knowledge_bases.c.extract_config,
            knowledge_bases.c.question_generation_config,
            knowledge_bases.c.generated_profile,
        ).where(
            knowledge_bases.c.id == knowledge_base_id,
            knowledge_bases.c.tenant_id == tenant_id,
            knowledge_bases.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                row = session.execute(statement).mappings().first()
        except Exception as exc:
            raise KnowledgeSearchStorageError("load tenant knowledge base metadata") from exc
        return dict(row) if row is not None else None

    def get_knowledge_base_by_id_only(
        self, knowledge_base_id: str
    ) -> Mapping[str, Any] | None:
        """Read by ID only after the caller has resolved and authorized scope."""
        if not knowledge_base_id:
            return None
        statement = select(
            knowledge_bases.c.id,
            knowledge_bases.c.tenant_id,
            knowledge_bases.c.name,
            knowledge_bases.c.description,
            knowledge_bases.c.type,
            knowledge_bases.c.is_temporary,
            knowledge_bases.c.indexing_strategy,
            knowledge_bases.c.extract_config,
            knowledge_bases.c.question_generation_config,
            knowledge_bases.c.generated_profile,
        ).where(
            knowledge_bases.c.id == knowledge_base_id,
            knowledge_bases.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                row = session.execute(statement).mappings().first()
        except Exception as exc:
            raise KnowledgeSearchStorageError("load ID-scoped knowledge base metadata") from exc
        return dict(row) if row is not None else None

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
