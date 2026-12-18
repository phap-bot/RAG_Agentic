"""Compose the SQL-backed post-process worker for Lite Python runtimes."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.chat_completion import ChatModelService
from rag_agentic.application.knowledge_auto_tag import KnowledgeAutoTagService
from rag_agentic.application.knowledge_summary_generation import (
    KnowledgeSummaryChunkIndexer,
    SummaryChunkIndexer,
    SummaryEmbeddingModelService,
    SummaryGenerationConfig,
    SummaryGenerationDependencies,
    SummaryIndexResolver,
)
from rag_agentic.application.knowledge_base_profile import KnowledgeBaseProfileService
from rag_agentic.application.knowledge_graph_extraction import (
    GraphExtractionDependencies,
    GraphExtractionPromptConfig,
    GraphWriter,
)
from rag_agentic.application.knowledge_post_process_config import (
    resolve_knowledge_post_process_policy,
)
from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessDependencies,
)
from rag_agentic.application.knowledge_question_generation import (
    KnowledgeQuestionChunkIndexer,
    QuestionGenerationConfig,
    QuestionGenerationDependencies,
    QuestionEmbeddingModelService,
    QuestionIndexResolver,
)
from rag_agentic.application.knowledge_transfer_state import (
    validate_processing_knowledge,
)
from rag_agentic.application.repository.knowledge_post_process import (
    SQLKnowledgePostProcessRepository,
)
from rag_agentic.application.repository.knowledge_base_profile import (
    SQLKnowledgeBaseProfileRepository,
)
from rag_agentic.application.repository.knowledge_auto_tag import (
    SQLKnowledgeAutoTagRepository,
)
from rag_agentic.transport.knowledge_post_process_task import (
    KnowledgePostProcessTaskDependencies,
    register_knowledge_post_process_task,
)
from rag_agentic.transport.knowledge_summary_task import (
    KnowledgeSummaryTaskDependencies,
    register_knowledge_summary_task,
)
from rag_agentic.transport.knowledge_base_profile_task import (
    KnowledgeBaseProfileTaskDependencies,
    register_knowledge_base_profile_task,
    request_knowledge_base_profile_refresh,
)
from rag_agentic.transport.knowledge_auto_tag_task import (
    KnowledgeAutoTagTaskDependencies,
    register_knowledge_auto_tag_task,
)
from rag_agentic.transport.knowledge_question_generation_task import (
    QuestionGenerationTaskDependencies,
    register_question_generation_task,
)
from rag_agentic.transport.knowledge_graph_extraction_task import (
    GraphExtractionTaskDependencies,
    register_graph_extraction_task,
)
from rag_agentic.transport.sync_task import SyncTaskExecutor


def register_sql_knowledge_post_process_runtime(
    executor: SyncTaskExecutor,
    sessions: sessionmaker[Session],
    *,
    summary_model_service: ChatModelService | None = None,
    summary_config: SummaryGenerationConfig | None = None,
    index_summary_chunk: SummaryChunkIndexer | None = None,
    summary_embedding_model_service: SummaryEmbeddingModelService | None = None,
    summary_index_resolver: SummaryIndexResolver | None = None,
    profile_model_service: ChatModelService | None = None,
    profile_prompt_template: str = "",
    question_model_service: ChatModelService | None = None,
    question_embedding_model_service: QuestionEmbeddingModelService | None = None,
    question_index_resolver: QuestionIndexResolver | None = None,
    question_generation_config: QuestionGenerationConfig | None = None,
    validate_explicit_question_model: Callable[[int, str], str] | None = None,
    graph_model_service: ChatModelService | None = None,
    graph_writer: GraphWriter | None = None,
    graph_extraction_prompt: GraphExtractionPromptConfig | None = None,
) -> SQLKnowledgePostProcessRepository:
    """Register the handler with the shared SQL schema and Go-compatible policy.

    Register downstream task handlers on ``executor`` before accepting
    post-process deliveries. The returned repository can be shared with other
    Python worker adapters or used by integration/health checks.
    """
    repository = SQLKnowledgePostProcessRepository(sessions)
    profile_repository = SQLKnowledgeBaseProfileRepository(sessions)
    resolved_profile_model_service = profile_model_service or summary_model_service
    resolved_auto_tag_model_service = summary_model_service or profile_model_service
    if resolved_profile_model_service is not None:
        profile_service = KnowledgeBaseProfileService(
            profile_repository,
            resolved_profile_model_service,
            prompt_template=profile_prompt_template,
        )
        register_knowledge_base_profile_task(
            executor,
            KnowledgeBaseProfileTaskDependencies(application=profile_service),
        )

        def request_profile_refresh(
            knowledge_base: Mapping,
            language: str,
            tracing: Mapping,
        ) -> None:
            tenant_id = int(knowledge_base.get("tenant_id") or 0)
            knowledge_base_id = str(knowledge_base.get("id") or "")
            profile_kb = profile_repository.get_knowledge_base(
                tenant_id, knowledge_base_id
            )
            request_knowledge_base_profile_refresh(
                executor,
                profile_kb,
                language=language,
                tracing=tracing,
            )
    else:
        request_profile_refresh = None
    if resolved_auto_tag_model_service is not None:
        auto_tag_service = KnowledgeAutoTagService(
            SQLKnowledgeAutoTagRepository(sessions),
            resolved_auto_tag_model_service,
        )
        register_knowledge_auto_tag_task(
            executor,
            KnowledgeAutoTagTaskDependencies(application=auto_tag_service),
        )
    dependencies = KnowledgePostProcessDependencies(
        repository=repository,
        task_enqueuer=executor,
        resolve_policy=resolve_knowledge_post_process_policy,
        latest_attempt=repository.latest_attempt,
        validate_knowledge=validate_processing_knowledge,
        request_knowledge_base_profile_refresh=request_profile_refresh,
    )
    register_knowledge_post_process_task(
        executor,
        KnowledgePostProcessTaskDependencies(application=dependencies),
    )
    if index_summary_chunk is not None and summary_index_resolver is not None:
        raise ValueError("provide either a summary index callback or index resolver")
    if summary_index_resolver is not None:
        if summary_embedding_model_service is None:
            raise ValueError(
                "summary embedding model service is required with an index resolver"
            )
        index_summary_chunk = KnowledgeSummaryChunkIndexer(
            summary_embedding_model_service, summary_index_resolver
        )
    if summary_model_service is not None and summary_config is not None:
        register_knowledge_summary_task(
            executor,
            KnowledgeSummaryTaskDependencies(
                application=SummaryGenerationDependencies(
                    repository=repository,
                    model_service=summary_model_service,
                    config=summary_config,
                    index_summary_chunk=index_summary_chunk,
                    request_knowledge_base_profile_refresh=request_profile_refresh,
                )
            ),
        )
    resolved_question_model_service = question_model_service or summary_model_service
    resolved_question_model_validator = validate_explicit_question_model or getattr(
        resolved_question_model_service, "validate_question_generation_model", None
    )
    resolved_question_embedding_service = (
        question_embedding_model_service or summary_embedding_model_service
    )
    resolved_question_index_resolver = question_index_resolver or summary_index_resolver
    if question_generation_config is not None:
        if (
            resolved_question_model_service is None
            or resolved_question_embedding_service is None
            or resolved_question_index_resolver is None
        ):
            raise ValueError(
                "question generation requires chat, embedding, and index services"
            )
        register_question_generation_task(
            executor,
            QuestionGenerationTaskDependencies(
                application=QuestionGenerationDependencies(
                    repository=repository,
                    model_service=resolved_question_model_service,
                    embedding_model_service=resolved_question_embedding_service,
                    index_questions=KnowledgeQuestionChunkIndexer(
                        resolved_question_index_resolver
                    ),
                    config=question_generation_config,
                    validate_explicit_model=resolved_question_model_validator,
                )
            ),
        )
    resolved_graph_model_service = graph_model_service or summary_model_service
    if any(
        item is not None
        for item in (graph_model_service, graph_writer, graph_extraction_prompt)
    ):
        if (
            resolved_graph_model_service is None
            or graph_writer is None
            or graph_extraction_prompt is None
        ):
            raise ValueError(
                "graph extraction requires chat, graph writer, and prompt services"
            )
        if not graph_extraction_prompt.description.strip():
            raise ValueError("graph extraction prompt description must not be empty")
        register_graph_extraction_task(
            executor,
            GraphExtractionTaskDependencies(
                application=GraphExtractionDependencies(
                    repository=repository,
                    model_service=resolved_graph_model_service,
                    graph_writer=graph_writer,
                    prompt=graph_extraction_prompt,
                )
            ),
        )
    return repository


__all__ = ["register_sql_knowledge_post_process_runtime"]
