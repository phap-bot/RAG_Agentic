"""Best-effort semantic candidate ranking for memory extraction prompts."""

from __future__ import annotations

import logging
from threading import Event, Timer
from typing import Protocol, Sequence

from rag_agentic.application.memory_extraction import TranscriptSegment
from rag_agentic.application.memory_embeddings import embeddable_text, usable_embedding
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.repository.memory import MemoryRepository
from rag_agentic.models.memory import MEMORY_KINDS, MemoryItem, MemoryScope
from rag_agentic.models.embedding_context import using_embed_input_type
from rag_agentic.models.embedding_contracts import EmbedInputType

_logger = logging.getLogger(__name__)
_RELEVANT_CANDIDATES = 15
_MIN_COSINE = 0.5
_EMBED_TIMEOUT_SECONDS = 2.0
_EMBED_WRITE_TIMEOUT_SECONDS = 10.0


class MemoryEmbeddingModel(Protocol):
    def embed(
        self, text: str, *, cancellation_event: Event | None = None
    ) -> Sequence[float]: ...


class MemoryEmbeddingModelService(Protocol):
    def get_embedding_model(self, tenant_id: int, model_id: str) -> MemoryEmbeddingModel: ...


class MemoryExtractionRanker:
    """Use the configured workspace vector space, then fall back to importance."""

    def __init__(
        self,
        repository: MemoryRepository,
        model_service: MemoryEmbeddingModelService | None,
    ):
        self._repository = repository
        self._model_service = model_service

    def rank(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig | None,
        segment: TranscriptSegment,
        importance_ordered: Sequence[MemoryItem],
    ) -> list[MemoryItem]:
        fallback = list(importance_ordered[:_RELEVANT_CANDIDATES])
        if (
            config is None
            or not config.enabled
            or config.vector_recall is False
            or not config.embedding_model_id
            or self._model_service is None
        ):
            return fallback

        query = "\n".join(line.content for line in segment.lines if line.content.strip())
        if not query:
            return fallback
        try:
            model = self._model_service.get_embedding_model(
                scope.tenant_id, config.embedding_model_id
            )
            cancelled = Event()
            timeout = Timer(_EMBED_TIMEOUT_SECONDS, cancelled.set)
            timeout.daemon = True
            timeout.start()
            try:
                with using_embed_input_type(EmbedInputType.QUERY):
                    vector = model.embed(query, cancellation_event=cancelled)
            finally:
                timeout.cancel()
            if cancelled.is_set():
                return fallback
            hits = self._repository.search_items_by_vector(
                scope,
                vector,
                model_id=config.embedding_model_id,
                kinds=MEMORY_KINDS,
                limit=_RELEVANT_CANDIDATES,
                min_score=_MIN_COSINE,
            )
        except Exception:
            _logger.warning(
                "semantic memory extraction ranking failed tenant_id=%s subject_id=%s",
                scope.tenant_id,
                scope.subject_id,
                exc_info=True,
            )
            return fallback
        return hits or fallback


class MemoryExtractionEmbeddingStore:
    """Best-effort write-side vectors, kept in the workspace's model space."""

    def __init__(
        self,
        repository: MemoryRepository,
        model_service: MemoryEmbeddingModelService | None,
    ):
        self._repository = repository
        self._model_service = model_service

    def store(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        item: MemoryItem,
    ) -> bool:
        if (
            not config.enabled
            or config.vector_recall is False
            or not config.embedding_model_id
            or self._model_service is None
        ):
            return False
        aliases: tuple[str, ...] = ()
        if item.kind == "interest":
            topic = self._repository.topic_by_key(scope, item.normalized_key)
            if topic is not None:
                aliases = topic.aliases
        text = embeddable_text(item.content, item.topic, aliases)
        if not text:
            return False
        cancelled = Event()
        timeout = Timer(_EMBED_WRITE_TIMEOUT_SECONDS, cancelled.set)
        timeout.daemon = True
        timeout.start()
        try:
            model = self._model_service.get_embedding_model(
                scope.tenant_id, config.embedding_model_id
            )
            vector = model.embed(text, cancellation_event=cancelled)
            if cancelled.is_set() or not usable_embedding(vector):
                return False
            self._repository.upsert_item_embedding(
                scope, item.id, config.embedding_model_id, vector
            )
            return True
        except Exception:
            _logger.warning(
                "memory extraction vector write failed tenant_id=%s item_id=%s",
                scope.tenant_id,
                item.id,
                exc_info=True,
            )
            return False
        finally:
            timeout.cancel()

    def backfill(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        *,
        limit: int = 200,
    ) -> int:
        """Fill a bounded batch of active/pending memories missing this model."""
        if (
            not config.enabled
            or config.vector_recall is False
            or not config.embedding_model_id
            or self._model_service is None
        ):
            return 0
        items = self._repository.items_missing_embeddings(
            scope, config.embedding_model_id, limit
        )
        stored = 0
        for item in items:
            if not self.store(scope, config, item):
                break
            stored += 1
        return stored


__all__ = [
    "MemoryEmbeddingModel",
    "MemoryEmbeddingModelService",
    "MemoryExtractionEmbeddingStore",
    "MemoryExtractionRanker",
]
