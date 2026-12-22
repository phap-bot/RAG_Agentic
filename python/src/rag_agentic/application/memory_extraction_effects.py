"""SQL-backed memory side effects shared by extraction and topic promotion."""

from __future__ import annotations

import logging
from typing import Sequence

from rag_agentic.application.memory_extraction import ExtractionChatModel
from rag_agentic.application.memory_extraction_ranking import MemoryExtractionEmbeddingStore
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.memory_prompt import MemoryPromptItem, render_memory_block
from rag_agentic.application.memory_topic_resolution import observe_question_topics
from rag_agentic.application.repository.memory import MemoryRepository
from rag_agentic.models.memory import (
    MEMORY_ORIGIN_EXTRACTED,
    MemoryItem,
    MemoryScope,
    memory_item_key,
)

_logger = logging.getLogger(__name__)
_RESIDENT_BLOCK_LIMIT = 60
_INTEREST_LIMIT = 100


class MemoryExtractionEffects:
    """Keep the resident block and promoted interests in sync with SQL state."""

    def __init__(
        self,
        repository: MemoryRepository,
        embedding_store: MemoryExtractionEmbeddingStore | None = None,
    ):
        self._repository = repository
        self._embedding_store = embedding_store

    def after_change(self, scope: MemoryScope) -> None:
        items = self._repository.list_active_resident(scope, _RESIDENT_BLOCK_LIMIT)
        _, count = self._repository.list_items(scope, status="active", limit=1)
        block = render_memory_block(
            MemoryPromptItem(item.id, item.kind, item.content) for item in items
        )
        self._repository.update_subject_block(scope, block, count)

    def observe_topics(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        model: ExtractionChatModel,
        topics: Sequence[str],
    ) -> list[str]:
        return observe_question_topics(
            self._repository,
            scope,
            topics,
            model=model,
            interest_threshold=config.effective_interest_threshold,
            enabled=config.auto_extract_enabled,
            write_interest=lambda item_scope, topic: self.write_interest(
                item_scope, topic, config
            ),
            rename_interest=self.rename_interest,
            invalidate_interest=self.invalidate_interest,
        )

    def write_interest(
        self, scope: MemoryScope, topic: str, config: MemoryExtractionConfig
    ) -> None:
        item = MemoryItem(
            id="",
            tenant_id=scope.tenant_id,
            subject_id=scope.subject_id,
            kind="interest",
            content=topic,
            topic=topic,
            normalized_key=memory_item_key(topic, topic),
            importance=3,
            origin=MEMORY_ORIGIN_EXTRACTED,
        )
        saved = self._repository.save_item(scope, item)
        if self._embedding_store is not None:
            self._embedding_store.store(scope, config, saved)
        self.after_change(scope)

    def rename_interest(self, scope: MemoryScope, old: str, new: str) -> None:
        for item in self._repository.list_active_by_kinds(scope, ("interest",), _INTEREST_LIMIT):
            if item.content != old:
                continue
            self._repository.update_item_content(
                scope,
                item.id,
                content=new,
                normalized_key=memory_item_key(new, new),
                importance=item.importance,
                origin=item.origin,
            )
            self.after_change(scope)
            return

    def invalidate_interest(self, scope: MemoryScope, topic: str) -> None:
        for item in self._repository.list_active_by_kinds(scope, ("interest",), _INTEREST_LIMIT):
            if item.content == topic:
                self._repository.delete_item_embedding(scope, item.id)
                return


__all__ = ["MemoryExtractionEffects"]
