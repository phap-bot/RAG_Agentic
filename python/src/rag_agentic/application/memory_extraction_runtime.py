"""Compose SQL-backed memory extraction with model and Lite task runtimes."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable, Mapping, Protocol, Sequence

from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.memory_extraction import ExtractionChatModel, TranscriptSegment
from rag_agentic.application.memory_consolidation import (
    MemoryConsolidationResult,
    MemoryConsolidator,
)
from rag_agentic.application.memory_extraction_effects import MemoryExtractionEffects
from rag_agentic.application.memory_item_management import MemoryItemManager
from rag_agentic.application.memory_extraction_ranking import (
    MemoryEmbeddingModelService,
    MemoryExtractionEmbeddingStore,
    MemoryExtractionRanker,
)
from rag_agentic.application.memory_extraction_worker import (
    MemoryExtractionConfig,
    MemoryExtractionPayload,
    MemoryExtractionWorker,
)
from rag_agentic.application.query_understanding import QueryUnderstandMemoryContext
from rag_agentic.application.repository.memory import MemoryRepository
from rag_agentic.application.repository.message import MessageRepository
from rag_agentic.application.repository.model_usage import SQLModelUsageRepository
from rag_agentic.models.memory import (
    MEMORY_KIND_INTEREST,
    MEMORY_KIND_PROFILE,
    MemoryItem,
    MemoryDocAffinity,
    MemoryDocView,
    MemoryScope,
    MemorySettings,
    MemoryTopicView,
    sanitize_memory_content,
)
from rag_agentic.models.default_settings import pick_utility_model
from rag_agentic.transport.memory_extraction_task import (
    memory_extraction_task,
    register_memory_extraction_task,
)
from rag_agentic.transport.sync_task import SyncTaskExecutor

_logger = logging.getLogger(__name__)


class MemoryConsolidationDisabledError(RuntimeError):
    """Workspace or subject memory is disabled for manual consolidation."""


class MemoryChatModelService(Protocol):
    def get_chat_model(self, tenant_id: int, model_id: str) -> ExtractionChatModel: ...

    def list_models(self, tenant_id: int) -> Sequence[Mapping[str, object]]: ...


@dataclass(frozen=True, slots=True)
class MemoryExtractionRuntime:
    worker: MemoryExtractionWorker
    repository: MemoryRepository
    message_repository: MessageRepository
    embedding_store: MemoryExtractionEmbeddingStore
    consolidator: MemoryConsolidator
    item_manager: MemoryItemManager
    _config_for_tenant: Callable[[int], MemoryExtractionConfig | None]
    _workspace_model_id: Callable[[int], str]

    def consolidate_now(self, scope: MemoryScope) -> MemoryConsolidationResult:
        config = self._config_for_tenant(scope.tenant_id)
        if config is None or not config.enabled:
            raise MemoryConsolidationDisabledError("memory is disabled")
        subject = self.repository.ensure_subject(scope)
        if not subject.enabled:
            raise MemoryConsolidationDisabledError("memory is disabled for this subject")
        scoped = scope.with_generation(subject.extraction_state.generation)
        model_id = config.extract_model_id or self._workspace_model_id(scope.tenant_id)
        return self.consolidator.review(scoped, config, model_id, force=True)

    def create_item(self, scope: MemoryScope, kind: str, content: str, importance: int) -> MemoryItem:
        return self.item_manager.create_item(scope, kind, content, importance)

    def update_item(
        self, scope: MemoryScope, item_id: str, content: str, importance: int
    ) -> MemoryItem:
        return self.item_manager.update_item(scope, item_id, content, importance)

    def delete_item(self, scope: MemoryScope, item_id: str) -> None:
        self.item_manager.delete_item(scope, item_id)

    def confirm_item(self, scope: MemoryScope, item_id: str) -> MemoryItem:
        return self.item_manager.confirm_item(scope, item_id)

    def reject_item(self, scope: MemoryScope, item_id: str) -> None:
        self.item_manager.reject_item(scope, item_id)

    def get_settings(self, scope: MemoryScope) -> MemorySettings:
        return self.item_manager.get_settings(scope)

    def set_enabled(self, scope: MemoryScope, enabled: bool) -> MemorySettings:
        self.item_manager.set_enabled(scope, enabled)
        return self.item_manager.get_settings(scope)

    def clear_memories(self, scope: MemoryScope) -> int:
        return self.item_manager.clear(scope)

    def schedule_extraction(
        self,
        scope: MemoryScope,
        session_id: str,
        message_id: str,
        chat_model_id: str,
        *,
        language: str = "",
    ) -> bool:
        return self.worker.schedule_extraction(
            scope,
            session_id,
            message_id,
            chat_model_id,
            language=language,
        )

    def after_delegated_turn_saved(self, work: object, transcript: object, turn: object) -> None:
        """Apply memory side effects after the delegated assistant row commits."""
        collaboration_scope = getattr(work, "scope", None)
        scope = MemoryScope(
            int(getattr(collaboration_scope, "tenant_id", 0) or 0),
            str(getattr(collaboration_scope, "user_id", "") or ""),
        )
        session_id = str(getattr(transcript, "session_id", "") or "")
        message_id = str(getattr(transcript, "assistant_message_id", "") or "")
        state = getattr(turn, "state", None)
        references = getattr(state, "knowledge_refs", ()) if state is not None else ()
        self.after_assistant_message_saved(
            scope, session_id, message_id, "", references
        )

    def after_assistant_message_saved(
        self,
        scope: MemoryScope,
        session_id: str,
        message_id: str,
        chat_model_id: str,
        references: Sequence[object],
        *,
        language: str = "",
    ) -> None:
        """Record source affinity and schedule extraction after a durable turn."""
        documents: list[MemoryDocAffinity] = []
        seen: set[str] = set()
        for reference in references or ():
            if isinstance(reference, Mapping):
                knowledge_id = str(reference.get("knowledge_id", reference.get("KnowledgeID", "")) or "")
                knowledge_base_id = str(reference.get("knowledge_base_id", reference.get("KnowledgeBaseID", "")) or "")
                title = str(reference.get("knowledge_title", reference.get("KnowledgeTitle", "")) or "")
                filename = str(reference.get("knowledge_filename", reference.get("KnowledgeFilename", "")) or "")
            else:
                knowledge_id = str(getattr(reference, "knowledge_id", "") or "")
                knowledge_base_id = str(getattr(reference, "knowledge_base_id", "") or "")
                title = str(getattr(reference, "knowledge_title", "") or "")
                filename = str(getattr(reference, "knowledge_filename", "") or "")
            if not knowledge_id or knowledge_id in seen:
                continue
            seen.add(knowledge_id)
            documents.append(
                MemoryDocAffinity(
                    id="",
                    tenant_id=scope.tenant_id,
                    subject_id=scope.subject_id,
                    knowledge_id=knowledge_id,
                    knowledge_base_id=knowledge_base_id,
                    title=title or filename,
                )
            )
        try:
            self.record_answer_sources(scope, documents)
            self.schedule_extraction(
                scope, session_id, message_id, chat_model_id, language=language
            )
        except Exception:
            _logger.warning("memory: post-turn effects failed", exc_info=True)

    def list_topics(
        self, scope: MemoryScope, *, limit: int, offset: int
    ) -> tuple[list[MemoryTopicView], int]:
        return self.item_manager.list_topics(scope, limit=limit, offset=offset)

    def promote_topic(self, scope: MemoryScope, topic_id: str) -> MemoryItem:
        return self.item_manager.promote_topic(scope, topic_id)

    def delete_topic(self, scope: MemoryScope, topic_id: str) -> None:
        self.item_manager.delete_topic(scope, topic_id)

    def list_documents(
        self, scope: MemoryScope, *, limit: int, offset: int
    ) -> tuple[list[MemoryDocView], int]:
        rows, total = self.repository.list_familiar_documents(
            scope, limit=limit, offset=offset
        )
        return [
            MemoryDocView(row.id, row.knowledge_id, row.knowledge_base_id, row.title, row.hits, row.last_used_at)
            for row in rows
        ], total

    def delete_document(self, scope: MemoryScope, affinity_id: str) -> None:
        if self.repository.document_affinity_by_id(scope, affinity_id) is None:
            raise LookupError("memory not found")
        self.repository.delete_document_affinity(scope, affinity_id)

    def document_affinity(self, scope: MemoryScope, knowledge_ids: Sequence[str]) -> dict[str, int] | None:
        config = self._config_for_tenant(scope.tenant_id)
        if config is None or not config.retrieval_conditioning_enabled or not knowledge_ids:
            return None
        subject = self.repository.get_subject(scope)
        if subject is None or not subject.enabled:
            return None
        return self.repository.document_affinity(scope, knowledge_ids)

    def record_answer_sources(self, scope: MemoryScope, documents: Sequence[MemoryDocAffinity]) -> None:
        if not documents:
            return
        seen: set[str] = set()
        unique_documents = []
        for document in documents:
            if not document.knowledge_id or document.knowledge_id in seen:
                continue
            seen.add(document.knowledge_id)
            unique_documents.append(document)
        if not unique_documents:
            return
        config = self._config_for_tenant(scope.tenant_id)
        if config is None or not config.retrieval_conditioning_enabled:
            return
        subject = self.repository.ensure_subject(scope)
        if not subject.enabled:
            return
        try:
            self.repository.bump_document_affinity(
                scope.with_generation(subject.extraction_state.generation), unique_documents
            )
        except Exception:
            _logger.warning("memory: record answer sources failed", exc_info=True)

    def retrieval_context_for(self, scope: MemoryScope) -> QueryUnderstandMemoryContext:
        """Build the small profile context used to rewrite a retrieval query."""
        config = self._config_for_tenant(scope.tenant_id)
        if config is None or not config.retrieval_conditioning_enabled:
            return QueryUnderstandMemoryContext()
        try:
            subject = self.repository.get_subject(scope)
            if subject is None or not subject.enabled:
                return QueryUnderstandMemoryContext()
            items = self.repository.list_active_by_kinds(
                scope, (MEMORY_KIND_PROFILE, MEMORY_KIND_INTEREST), limit=30
            )
            background: list[str] = []
            interests: list[str] = []
            used_items: list[MemoryItem] = []
            budget = 0
            for item in items:
                line = sanitize_memory_content(item.content)
                if not line:
                    continue
                cost = len(line) + 2
                if budget + cost > 240:
                    break
                budget += cost
                used_items.append(item)
                if item.kind == MEMORY_KIND_INTEREST:
                    interests.append(line)
                else:
                    background.append(line)
            documents, _ = self.repository.list_familiar_documents(
                scope, limit=5, offset=0
            )
            titles = tuple(row.title for row in documents if row.title.strip())
            return QueryUnderstandMemoryContext(
                background="；".join(background),
                interests=tuple(interests),
                documents=titles,
                items=tuple(used_items),
            )
        except Exception:
            _logger.warning("memory: load retrieval context failed", exc_info=True)
            return QueryUnderstandMemoryContext()


def register_sql_memory_extraction_runtime(
    executor: SyncTaskExecutor,
    sessions: sessionmaker[Session],
    model_service: MemoryChatModelService,
    *,
    after_change: Callable[[MemoryScope], None] | None = None,
    observe_topics: Callable[
        [MemoryScope, MemoryExtractionConfig, ExtractionChatModel, Sequence[str]], object
    ]
    | None = None,
    embedding_model_service: MemoryEmbeddingModelService | None = None,
    workspace_model_id: Callable[[int], str] | None = None,
    rank_existing: Callable[
        [MemoryScope, TranscriptSegment, Sequence[MemoryItem]], Sequence[MemoryItem]
    ]
    | None = None,
) -> MemoryExtractionRuntime:
    """Register the SQL worker and bind its durable follow-up to the executor."""
    repository = MemoryRepository(sessions)
    message_repository = MessageRepository(sessions)
    usage_repository = SQLModelUsageRepository(sessions)

    def config_for_tenant(tenant_id: int) -> MemoryExtractionConfig | None:
        value = usage_repository.get_memory_config(tenant_id)
        return MemoryExtractionConfig.from_mapping(value) if value is not None else None

    def default_model_id(tenant_id: int) -> str:
        try:
            model = pick_utility_model(model_service.list_models(tenant_id))
        except Exception:
            _logger.warning(
                "failed to list workspace models for memory extraction tenant_id=%s",
                tenant_id,
                exc_info=True,
            )
            return ""
        value = model.get("id", "") if model is not None else ""
        return value if isinstance(value, str) else ""

    configured_embedding_service = embedding_model_service
    if configured_embedding_service is None and callable(
        getattr(model_service, "get_embedding_model", None)
    ):
        configured_embedding_service = model_service  # type: ignore[assignment]
    ranker = MemoryExtractionRanker(repository, configured_embedding_service)
    embedding_store = MemoryExtractionEmbeddingStore(
        repository, configured_embedding_service
    )
    effects = MemoryExtractionEffects(repository, embedding_store)
    change_callback = after_change or effects.after_change
    item_manager = MemoryItemManager(
        repository,
        config_for_tenant,
        after_change=change_callback,
        embedding_store=embedding_store,
    )
    consolidator = MemoryConsolidator(
        repository,
        model_service.get_chat_model,
        after_change=change_callback,
        store_embedding=embedding_store.store,
        backfill_embeddings=lambda scope, config, limit: embedding_store.backfill(
            scope, config, limit=limit
        ),
    )

    def rank_extraction_candidates(
        scope: MemoryScope,
        segment: TranscriptSegment,
        candidates: Sequence[MemoryItem],
    ) -> Sequence[MemoryItem]:
        return ranker.rank(
            scope, config_for_tenant(scope.tenant_id), segment, candidates
        )

    def consolidate_after_run(
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        payload: MemoryExtractionPayload,
    ) -> None:
        model_id = config.extract_model_id or payload.chat_model_id or default_model_id(
            scope.tenant_id
        )
        consolidator.review(scope, config, model_id)

    worker = MemoryExtractionWorker(
        repository,
        message_repository,
        config_for_tenant=config_for_tenant,
        model_for_id=model_service.get_chat_model,
        after_change=change_callback,
        observe_topics=observe_topics or effects.observe_topics,
        workspace_model_id=workspace_model_id or default_model_id,
        rank_existing=rank_existing or rank_extraction_candidates,
        on_item_saved=embedding_store.store,
        after_run=consolidate_after_run,
        schedule_task=lambda payload, delay: executor.enqueue(
            memory_extraction_task(payload, delay=delay)
        ),
    )
    register_memory_extraction_task(executor, worker)
    return MemoryExtractionRuntime(
        worker,
        repository,
        message_repository,
        embedding_store,
        consolidator,
        item_manager,
        config_for_tenant,
        workspace_model_id or default_model_id,
    )


__all__ = [
    "MemoryChatModelService",
    "MemoryConsolidationDisabledError",
    "MemoryExtractionRuntime",
    "register_sql_memory_extraction_runtime",
]
