"""Coordinate chunk persistence, indexing, and optional image fan-out.

This ports the deterministic persist → quota preflight → bounded indexing
segment of Go ``knowledgeService.processChunks``, including successful state
tenant-storage reducers, and post-index image task fan-out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
from typing import Any, Callable, Protocol

from opentelemetry.context import Context

from rag_agentic.application.knowledge_chunking import (
    KnowledgeChunkPlan,
    PersistedKnowledgeChunk,
    build_knowledge_index_rows,
    materialize_knowledge_chunks,
)
from rag_agentic.application.knowledge_image_fanout import (
    ImageFanoutResult,
    enqueue_knowledge_image_tasks,
)
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    TaskEnqueuer,
)
from rag_agentic.application.knowledge_processing_state import (
    KnowledgeProcessingState,
    TenantStorageUpdate,
    finalize_indexed_knowledge_state,
    update_tenant_storage_usage,
)


_DEFAULT_INDEX_WINDOW_SIZE = 200
VECTOR_RETRIEVER_TYPE = "vector"


class KnowledgeIndex(Protocol):
    def estimate_storage_size(
        self, rows: Sequence[Mapping[str, Any]], dimensions: int
    ) -> int: ...

    def batch_index(
        self,
        embedder: Any | None,
        rows: Sequence[Mapping[str, Any]],
        retriever_types: Sequence[str],
    ) -> None: ...

    def delete_by_chunk_id_list(self, chunk_ids: Sequence[str]) -> None: ...


class KnowledgeChunkStore(Protocol):
    def create_chunks(self, chunks: Sequence[PersistedKnowledgeChunk]) -> None: ...

    def delete_chunks_by_id_list(self, chunk_ids: Sequence[str]) -> None: ...


class TenantStorageAccountant(Protocol):
    def adjust_storage_used(self, tenant_id: int, delta: int) -> None: ...


class IngestStoredImage(Protocol):
    original_ref: str
    serving_url: str
    source_locators: Sequence[Mapping[str, Any]]
    skip_multimodal: bool


@dataclass(frozen=True, slots=True)
class KnowledgeImageFanoutOptions:
    """Dependencies and policy for post-index image tasks."""

    images: Sequence[IngestStoredImage]
    enabled: bool
    metadata: Mapping[str, str]
    process_config: Mapping[str, Any]
    language: str
    attempt: int
    counter: MultimodalPendingCounter
    enqueuer: TaskEnqueuer | None
    image_task_factory: Callable[[dict[str, Any]], Any]
    post_process_task_factory: Callable[[dict[str, Any]], Any]
    trace_context: Context | None = None


class QuotaExceededError(RuntimeError):
    def __init__(self, estimated_bytes: int, available_bytes: int):
        self.estimated_bytes = estimated_bytes
        self.available_bytes = available_bytes
        super().__init__(
            f"knowledge index needs {estimated_bytes} bytes; "
            f"only {available_bytes} bytes are available"
        )


class KnowledgeIngestRollbackError(RuntimeError):
    """The write/index operation and at least one compensating cleanup failed."""

    def __init__(self, cause: Exception, cleanup_errors: Sequence[Exception]):
        self.cause = cause
        self.cleanup_errors = tuple(cleanup_errors)
        details = "; ".join(str(error) for error in cleanup_errors)
        super().__init__(f"knowledge ingest failed: {cause}; rollback failed: {details}")


@dataclass(frozen=True)
class KnowledgeIngestResult:
    chunks: tuple[PersistedKnowledgeChunk, ...]
    indexed_chunk_count: int
    estimated_storage_bytes: int
    processing_state: KnowledgeProcessingState | None = None
    tenant_storage: TenantStorageUpdate | None = None
    storage_accounting_error: str = ""
    image_fanout: ImageFanoutResult | None = None


def ingest_knowledge_chunk_plan(
    plan: KnowledgeChunkPlan,
    *,
    tenant_id: int,
    knowledge_id: str,
    knowledge_base_id: str,
    title: str | None,
    chunk_writer: KnowledgeChunkStore,
    indexer: KnowledgeIndex,
    embedder: Any | None,
    retriever_types: Sequence[str],
    embedding_dimensions: int,
    available_storage_bytes: int | None = None,
    index_window_size: int = _DEFAULT_INDEX_WINDOW_SIZE,
    id_factory: Callable[[], str] | None = None,
    cancellation_event: Event | None = None,
    previous_document_storage: int = 0,
    current_tenant_storage_used: int | None = None,
    tenant_storage_accountant: TenantStorageAccountant | None = None,
    knowledge_state: KnowledgeProcessingState | None = None,
    has_pending_multimodal: bool = False,
    image_fanout: KnowledgeImageFanoutOptions | None = None,
    now: datetime | None = None,
) -> KnowledgeIngestResult:
    """Persist one chunk plan and index its text children as bounded windows.

    Quota is checked before the first database write. If indexing or
    cancellation fails after persistence begins, newly created vectors and
    chunk rows are deleted by their IDs while any prior document version stays
    untouched. Callers that replace an existing version still own the outer
    version-swap and knowledge status transaction.
    """
    if index_window_size <= 0:
        raise ValueError("index window size must be positive")
    selected_retrievers = tuple(dict.fromkeys(retriever_types))
    if VECTOR_RETRIEVER_TYPE in selected_retrievers and embedder is None:
        raise ValueError("vector indexing requires an embedding model")
    if type(embedding_dimensions) is not int or embedding_dimensions < 0:
        raise ValueError("embedding dimensions must be a non-negative integer")
    if tenant_storage_accountant is not None and current_tenant_storage_used is None:
        raise ValueError("current tenant storage is required for accounting")

    processed_at = now or datetime.now(timezone.utc)
    multimodal_images = tuple(
        image
        for image in (image_fanout.images if image_fanout is not None else ())
        if image_fanout is not None and image_fanout.enabled
        and not getattr(image, "skip_multimodal", False)
    )
    chunks = materialize_knowledge_chunks(
        plan,
        tenant_id=tenant_id,
        knowledge_id=knowledge_id,
        knowledge_base_id=knowledge_base_id,
        id_factory=id_factory,
        now=processed_at,
    )
    index_rows = build_knowledge_index_rows(chunks, title)
    estimated_bytes = 0
    if selected_retrievers:
        dimensions = (
            embedding_dimensions
            if VECTOR_RETRIEVER_TYPE in selected_retrievers
            else 0
        )
        estimated_bytes = indexer.estimate_storage_size(index_rows, dimensions)
        if (
            available_storage_bytes is not None
            and estimated_bytes > available_storage_bytes
        ):
            raise QuotaExceededError(estimated_bytes, available_storage_bytes)

    _raise_if_cancelled(cancellation_event)
    chunk_writer.create_chunks(chunks)
    index_started = False
    try:
        if selected_retrievers:
            for start in range(0, len(index_rows), index_window_size):
                _raise_if_cancelled(cancellation_event)
                index_started = True
                indexer.batch_index(
                    embedder,
                    index_rows[start : start + index_window_size],
                    selected_retrievers,
                )
        _raise_if_cancelled(cancellation_event)
    except Exception as cause:
        cleanup_errors: list[Exception] = []
        if index_started:
            try:
                indexer.delete_by_chunk_id_list([chunk.id for chunk in chunks])
            except Exception as cleanup_error:
                cleanup_errors.append(cleanup_error)
        try:
            chunk_writer.delete_chunks_by_id_list([chunk.id for chunk in chunks])
        except Exception as cleanup_error:
            cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            raise KnowledgeIngestRollbackError(cause, cleanup_errors) from cause
        raise

    tenant_storage = None
    accounting_error = ""
    if current_tenant_storage_used is not None:
        tenant_storage = update_tenant_storage_usage(
            current_tenant_storage_used,
            previous_document_storage,
            estimated_bytes,
        )
        if tenant_storage_accountant is not None and tenant_storage.delta:
            try:
                tenant_storage_accountant.adjust_storage_used(
                    tenant_id, tenant_storage.delta
                )
            except Exception as exc:
                # Go logs this failure without reversing successfully indexed
                # chunks; expose it to the worker so it can log/repair usage.
                accounting_error = str(exc)

    processing_state = None
    if knowledge_state is not None:
        processing_state = finalize_indexed_knowledge_state(
            knowledge_state,
            total_storage_size=estimated_bytes,
            text_chunk_count=sum(chunk.chunk_type == "text" for chunk in chunks),
            has_pending_multimodal=(
                has_pending_multimodal
                or bool(multimodal_images)
                and image_fanout is not None
                and image_fanout.enqueuer is not None
            ),
            now=processed_at,
        )

    fanout_result = None
    if image_fanout is not None:
        selected_images = multimodal_images if image_fanout.enabled else ()
        fanout_result = enqueue_knowledge_image_tasks(
            tenant_id=tenant_id,
            knowledge_id=knowledge_id,
            knowledge_base_id=knowledge_base_id,
            images=selected_images,
            chunks=chunks,
            metadata=image_fanout.metadata,
            process_config=image_fanout.process_config,
            language=image_fanout.language,
            attempt=image_fanout.attempt,
            counter=image_fanout.counter,
            enqueuer=image_fanout.enqueuer,
            image_task_factory=image_fanout.image_task_factory,
            post_process_task_factory=image_fanout.post_process_task_factory,
            trace_context=image_fanout.trace_context,
        )

    return KnowledgeIngestResult(
        chunks=chunks,
        indexed_chunk_count=len(index_rows) if selected_retrievers else 0,
        estimated_storage_bytes=estimated_bytes,
        processing_state=processing_state,
        tenant_storage=tenant_storage,
        storage_accounting_error=accounting_error,
        image_fanout=fanout_result,
    )


def _raise_if_cancelled(cancellation_event: Event | None) -> None:
    if cancellation_event is not None and cancellation_event.is_set():
        raise InterruptedError("knowledge ingest was cancelled")


__all__ = [
    "KnowledgeIndex",
    "KnowledgeChunkStore",
    "KnowledgeImageFanoutOptions",
    "KnowledgeIngestResult",
    "KnowledgeIngestRollbackError",
    "QuotaExceededError",
    "TenantStorageAccountant",
    "ingest_knowledge_chunk_plan",
]
