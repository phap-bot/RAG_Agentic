"""Request-bound long-term memory search with lexical and vector recall.

This ports Go ``memory.Service.SearchMemory``. Tenant and subject scope come
from the authenticated request, while the model supplies only a query and a
bounded result count.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, Timer
import logging
from typing import Callable, Protocol

from rag_agentic.application.memory_embeddings import usable_embedding
from rag_agentic.application.memory_extraction_ranking import MemoryEmbeddingModelService
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.memory_retrieval import select_hybrid_recall
from rag_agentic.application.repository.memory import MemoryRepository
from rag_agentic.models.embedding_context import using_embed_input_type
from rag_agentic.models.embedding_contracts import EmbedInputType
from rag_agentic.models.memory import MEMORY_KINDS, MemoryItem, MemoryScope, MemorySettings


logger = logging.getLogger(__name__)
MEMORY_SEARCH_DEFAULT_ITEMS = 10
MEMORY_SEARCH_MAX_ITEMS = 20
MEMORY_SEARCH_RUNE_BUDGET = 2000
_MIN_COSINE = 0.5
_EMBED_TIMEOUT_SECONDS = 2.0
_TOUCH_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="memory-search-touch")


@dataclass(frozen=True, slots=True)
class MemorySearchResult:
    available: bool
    items: tuple[MemoryItem, ...] = ()
    read_failed: bool = False


class MemorySettingsProvider(Protocol):
    def get_settings(self, scope: MemoryScope) -> MemorySettings: ...


class BoundMemorySearchService(Protocol):
    """Search service fixed to one authorized caller memory scope."""

    def search_memory(self, query: str, limit: int) -> MemorySearchResult: ...


class MemorySearchApplicationService:
    """Search one caller's active memory and expose a safe request-bound view."""

    def __init__(
        self,
        repository: MemoryRepository,
        settings_provider: MemorySettingsProvider,
        config_for_tenant: Callable[[int], MemoryExtractionConfig | None],
        model_service: MemoryEmbeddingModelService | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings_provider
        self._config_for_tenant = config_for_tenant
        self._model_service = model_service

    def bind(
        self, scope: MemoryScope, *, agent_memory_allowed: bool = True
    ) -> BoundMemorySearchService:
        if not scope.valid:
            raise ValueError("memory search requires the authenticated tenant and subject scope")
        return _BoundMemorySearchService(self, scope, agent_memory_allowed)

    def search(
        self,
        scope: MemoryScope,
        query: str,
        limit: int,
        *,
        agent_memory_allowed: bool = True,
    ) -> MemorySearchResult:
        query = query.strip()
        if limit <= 0:
            limit = MEMORY_SEARCH_DEFAULT_ITEMS
        limit = min(limit, MEMORY_SEARCH_MAX_ITEMS)
        try:
            settings = self._settings.get_settings(scope)
        except Exception:
            logger.warning("memory search settings unavailable tenant_id=%d", scope.tenant_id, exc_info=True)
            return MemorySearchResult(available=False)
        if not settings.effective or not agent_memory_allowed:
            return MemorySearchResult(available=False)
        if not query:
            return MemorySearchResult(available=True)

        try:
            subject = self._repository.get_subject(scope)
            if subject is None:
                return MemorySearchResult(available=True)
            scoped = scope.with_generation(subject.extraction_state.generation)
            config = self._config_for_tenant(scope.tenant_id)
            pool_limit = config.effective_max_items if config is not None else settings.max_items
            candidates = self._repository.list_active_by_kinds(scoped, MEMORY_KINDS, pool_limit)
        except Exception:
            logger.warning("memory search candidate read failed tenant_id=%d", scope.tenant_id, exc_info=True)
            return MemorySearchResult(available=True, read_failed=True)

        vector_hits: Sequence[MemoryItem] = ()
        vector_skip_reason = "vector_disabled"
        if (
            config is not None
            and config.enabled
            and config.vector_recall is not False
            and config.embedding_model_id
            and self._model_service is not None
        ):
            vector_hits, vector_skip_reason = self._vector_search(scoped, config, query, limit)

        selection = select_hybrid_recall(
            query,
            candidates,
            vector_hits,
            max_items=limit,
            rune_budget=MEMORY_SEARCH_RUNE_BUDGET,
            vector_skip_reason=vector_skip_reason,
        )
        if selection.items:
            item_ids = tuple(item.id for item in selection.items if item.id)
            if item_ids:
                future = _TOUCH_EXECUTOR.submit(self._repository.touch_used, scoped, item_ids)
                future.add_done_callback(_log_touch_failure)
        return MemorySearchResult(available=True, items=tuple(selection.items))

    def _vector_search(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        query: str,
        limit: int,
    ) -> tuple[Sequence[MemoryItem], str]:
        try:
            model = self._model_service.get_embedding_model(scope.tenant_id, config.embedding_model_id)
            cancelled = Event()
            timeout = Timer(_EMBED_TIMEOUT_SECONDS, cancelled.set)
            timeout.daemon = True
            timeout.start()
            try:
                with using_embed_input_type(EmbedInputType.QUERY):
                    vector = model.embed(query, cancellation_event=cancelled)
            finally:
                timeout.cancel()
            if cancelled.is_set() or not usable_embedding(vector):
                return (), "embed_failed"
            hits = self._repository.search_items_by_vector(
                scope,
                vector,
                model_id=config.embedding_model_id,
                kinds=MEMORY_KINDS,
                limit=max(20, limit * 4),
                min_score=_MIN_COSINE,
            )
        except Exception:
            logger.warning("memory vector search failed tenant_id=%d", scope.tenant_id, exc_info=True)
            return (), "vector_search_failed"
        return (hits, "") if hits else ((), "no_vector_matches")


class _BoundMemorySearchService:
    def __init__(
        self,
        service: MemorySearchApplicationService,
        scope: MemoryScope,
        agent_memory_allowed: bool,
    ) -> None:
        self._service = service
        self._scope = scope
        self._agent_memory_allowed = agent_memory_allowed

    def search_memory(self, query: str, limit: int) -> MemorySearchResult:
        return self._service.search(
            self._scope,
            query,
            limit,
            agent_memory_allowed=self._agent_memory_allowed,
        )


def _log_touch_failure(future: Future[None]) -> None:
    try:
        future.result()
    except Exception:
        logger.warning("memory search usage update failed", exc_info=True)


__all__ = [
    "BoundMemorySearchService",
    "MEMORY_SEARCH_DEFAULT_ITEMS",
    "MEMORY_SEARCH_MAX_ITEMS",
    "MEMORY_SEARCH_RUNE_BUDGET",
    "MemorySearchApplicationService",
    "MemorySearchResult",
    "MemorySettingsProvider",
]
