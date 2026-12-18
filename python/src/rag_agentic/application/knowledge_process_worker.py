"""Coordinate one permanent-knowledge document processing attempt.

This is the application-level counterpart of Go ``ProcessDocument``. Parsing
and chunk/index effects stay behind explicit ports; this module owns the
ordering, retries, scope checks, and the transition into processing.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
import logging
from threading import Event
from typing import Any, Protocol

from rag_agentic.application.image_task_lifecycle import RetryMetadata
from rag_agentic.application.knowledge_document_parse import PreparedKnowledgeSource
from rag_agentic.application.knowledge_process_activation import (
    ActivationAction,
    KnowledgeBaseRepository,
    KnowledgeProcessActivation,
    activate_document_processing,
)
from rag_agentic.application.knowledge_process_config import (
    EffectiveProcessConfig,
    process_overrides_from_metadata,
    resolve_process_config,
)
from rag_agentic.application.knowledge_process_entry import (
    DocumentProcessEntry,
    EntryAction,
    KnowledgeRepository,
    TenantRepository,
    prepare_document_process_entry,
)

logger = logging.getLogger(__name__)


class WorkerKnowledgeRepository(KnowledgeRepository, Protocol):
    def update_knowledge(self, knowledge: MutableMapping[str, Any]) -> None: ...


class ProcessSource(Protocol):
    def __call__(
        self,
        entry: DocumentProcessEntry,
        activation: KnowledgeProcessActivation,
        effective_config: EffectiveProcessConfig,
        cancellation_event: Event,
    ) -> PreparedKnowledgeSource: ...


class IngestSource(Protocol):
    def __call__(
        self,
        source: PreparedKnowledgeSource,
        activation: KnowledgeProcessActivation,
        effective_config: EffectiveProcessConfig,
        cancellation_event: Event,
    ) -> Any: ...


class FinalFailureSettlement(Protocol):
    def __call__(
        self,
        entry: DocumentProcessEntry,
        activation: KnowledgeProcessActivation,
        error: Exception,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class DocumentProcessDependencies:
    tenant_repository: TenantRepository
    knowledge_repository: WorkerKnowledgeRepository
    knowledge_base_repository: KnowledgeBaseRepository
    process_source: ProcessSource
    ingest_source: IngestSource
    latest_attempt: Callable[[str], int] | None = None
    clock: Callable[[], Any] | None = None
    is_cancelled: Callable[[], bool] | None = None
    settle_final_failure: FinalFailureSettlement | None = None


@dataclass(frozen=True, slots=True)
class DocumentProcessResult:
    action: str
    entry: DocumentProcessEntry
    activation: KnowledgeProcessActivation | None = None
    source: PreparedKnowledgeSource | None = None
    ingest_result: Any = None


def handle_document_process_task(
    raw_payload: bytes | str,
    *,
    retry: RetryMetadata,
    cancellation_event: Event,
    dependencies: DocumentProcessDependencies,
) -> DocumentProcessResult:
    """Run entry guards, scoped activation, source preparation, and ingestion.

    Invalid or stale deliveries are acknowledged as in Go. Repository and
    pipeline failures propagate to the task executor so its retry policy can
    run. ``process_source`` and ``ingest_source`` are concrete runtime ports
    backed by ``prepare_knowledge_process_source`` and
    ``process_prepared_knowledge_source`` respectively.
    """
    entry = prepare_document_process_entry(
        raw_payload,
        retry=retry,
        tenant_repository=dependencies.tenant_repository,
        knowledge_repository=dependencies.knowledge_repository,
        latest_attempt=dependencies.latest_attempt,
    )
    if entry.action is not EntryAction.READY:
        return DocumentProcessResult(entry.action.value, entry)

    activation = activate_document_processing(
        entry,
        knowledge_base_repository=dependencies.knowledge_base_repository,
        knowledge_repository=dependencies.knowledge_repository,
        now=dependencies.clock() if dependencies.clock else None,
        is_cancelled=dependencies.is_cancelled,
    )
    if activation.action is not ActivationAction.READY:
        return DocumentProcessResult(activation.action.value, entry, activation)
    try:
        if cancellation_event.is_set():
            raise RuntimeError("document processing cancelled before source preparation")

        payload = entry.payload
        knowledge = entry.knowledge
        kb = activation.knowledge_base
        # Activation returns the exact KB snapshot whose tenant ownership was
        # validated, avoiding a second read that could cross a config version.
        if kb is None:
            raise RuntimeError(f"knowledge base {payload.knowledge_base_id} was not loaded")
        try:
            overrides = process_overrides_from_metadata(knowledge.get("metadata"))
        except (TypeError, ValueError):
            # Go's ProcessOverrides() error is intentionally ignored by the worker.
            overrides = None
        effective_config = resolve_process_config(kb, overrides)

        source = dependencies.process_source(
            entry, activation, effective_config, cancellation_event
        )
        if cancellation_event.is_set():
            raise RuntimeError("document processing cancelled before ingestion")
        ingest_result = dependencies.ingest_source(
            source, activation, effective_config, cancellation_event
        )
    except Exception as error:
        if retry.retried >= retry.max_retry and dependencies.settle_final_failure:
            try:
                dependencies.settle_final_failure(entry, activation, error)
            except Exception:
                logger.exception(
                    "failed to settle final document processing failure for %s",
                    entry.payload.knowledge_id,
                )
        raise
    return DocumentProcessResult(
        "processed", entry, activation, source, ingest_result
    )


__all__ = [
    "DocumentProcessDependencies",
    "DocumentProcessResult",
    "handle_document_process_task",
]
