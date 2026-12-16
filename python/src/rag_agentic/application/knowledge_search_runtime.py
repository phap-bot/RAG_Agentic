"""Runtime composition for authorized SQL search-result hydration."""

from __future__ import annotations

from threading import Event
from typing import Mapping, Protocol, Sequence

from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_hydration import (
    KnowledgeSearchHydrator,
)
from rag_agentic.application.knowledge_search import SearchParams
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.repository.knowledge_search import (
    SQLKnowledgeSearchHydrationStorage,
)
from rag_agentic.application.repository.knowledge_search_access import (
    SQLKnowledgeBaseSharePermissionLookup,
)


class KnowledgeSearchRetrievalBackend(Protocol):
    """The independently migrated vector/keyword candidate and image path."""

    def hybrid_search_candidates(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        params: SearchParams,
        *,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
        cancellation_event: Event | None = None,
    ) -> Sequence[SearchIndexHit]: ...

    def read_chunk_image(
        self,
        tenant_id: int,
        result: SearchHit,
        cancellation_event: Event | None,
    ) -> bytes: ...


class SQLKnowledgeSearchResultProcessor:
    """Concrete, fail-closed processor used by a composed search backend."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions
        self._share_lookup = SQLKnowledgeBaseSharePermissionLookup(sessions)

    def process_search_results(
        self,
        tenant_id: int,
        chunks: Sequence[SearchIndexHit],
        primary_limit: int,
        skip_enrichment: bool,
        expected_revisions: Mapping[str, int] | None = None,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
    ) -> tuple[SearchHit, ...]:
        # No caller means no authority to hydrate any database row. Internal
        # workers must pass their exact task grants through the same context.
        if authorization_context is None:
            return ()
        storage = SQLKnowledgeSearchHydrationStorage(
            self._sessions,
            authorization_context.build_policy(self._share_lookup),
        )
        return KnowledgeSearchHydrator(storage).process(
            tenant_id,
            chunks,
            primary_limit,
            skip_enrichment,
            expected_revisions,
        )


class AuthorizedSQLKnowledgeSearchBackend:
    """Compose Python SQL hydration with a separately supplied retrieval path."""

    def __init__(
        self,
        retrieval_backend: KnowledgeSearchRetrievalBackend,
        result_processor: SQLKnowledgeSearchResultProcessor,
    ) -> None:
        self._retrieval = retrieval_backend
        self._processor = result_processor

    def hybrid_search_candidates(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        params: SearchParams,
        *,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
        cancellation_event: Event | None = None,
    ) -> Sequence[SearchIndexHit]:
        return self._retrieval.hybrid_search_candidates(
            tenant_id,
            knowledge_base_id,
            params,
            authorization_context=authorization_context,
            cancellation_event=cancellation_event,
        )

    def process_search_results(
        self,
        tenant_id: int,
        chunks: Sequence[SearchIndexHit],
        primary_limit: int,
        skip_enrichment: bool,
        expected_revisions: Mapping[str, int] | None = None,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
    ) -> Sequence[SearchHit]:
        return self._processor.process_search_results(
            tenant_id,
            chunks,
            primary_limit,
            skip_enrichment,
            expected_revisions,
            authorization_context,
        )

    def read_chunk_image(
        self,
        tenant_id: int,
        result: SearchHit,
        cancellation_event: Event | None,
    ) -> bytes:
        return self._retrieval.read_chunk_image(
            tenant_id, result, cancellation_event
        )
