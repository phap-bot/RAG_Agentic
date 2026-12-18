from threading import Event
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from rag_agentic.application.knowledge_chunking import (
    KnowledgeChunk,
    KnowledgeChunkPlan,
    KnowledgeParentChunk,
)
from rag_agentic.application.knowledge_ingest import (
    KnowledgeImageFanoutOptions,
    KnowledgeIngestRollbackError,
    QuotaExceededError,
    ingest_knowledge_chunk_plan,
)
from rag_agentic.application.knowledge_processing_state import KnowledgeProcessingState
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    multimodal_pending_key,
)


NOW = datetime(2026, 5, 20, 12, 0, tzinfo=timezone.utc)


class RecordingChunkWriter:
    def __init__(self, *, fail_delete=False):
        self.created = []
        self.deleted = []
        self.fail_delete = fail_delete

    def create_chunks(self, chunks):
        self.created.extend(chunks)

    def delete_chunks_by_id_list(self, chunk_ids):
        self.deleted.append(tuple(chunk_ids))
        if self.fail_delete:
            raise RuntimeError("chunk rollback failed")


class RecordingIndexer:
    def __init__(self, *, fail_window=None, cancellation_event=None, fail_delete=False):
        self.estimates = []
        self.windows = []
        self.deleted = []
        self.fail_window = fail_window
        self.cancellation_event = cancellation_event
        self.fail_delete = fail_delete

    def estimate_storage_size(self, rows, dimensions):
        self.estimates.append((len(rows), dimensions))
        return sum(len(row["content"].encode("utf-8")) + dimensions * 6 + 200 for row in rows)

    def batch_index(self, embedder, rows, retriever_types):
        self.windows.append((embedder, tuple(row["source_id"] for row in rows), tuple(retriever_types)))
        if self.cancellation_event is not None and len(self.windows) == 1:
            self.cancellation_event.set()
        if self.fail_window == len(self.windows):
            raise RuntimeError("embedding or index write failed")

    def delete_by_chunk_id_list(self, chunk_ids):
        self.deleted.append(tuple(chunk_ids))
        if self.fail_delete:
            raise RuntimeError("index rollback failed")


class RecordingStorageAccountant:
    def __init__(self, *, error=None):
        self.adjustments = []
        self.error = error

    def adjust_storage_used(self, tenant_id, delta):
        self.adjustments.append((tenant_id, delta))
        if self.error is not None:
            raise self.error


class RecordingTaskEnqueuer:
    def __init__(self, *, before_enqueue=None):
        self.tasks = []
        self.before_enqueue = before_enqueue

    def enqueue(self, task):
        if self.before_enqueue is not None:
            self.before_enqueue(task)
        self.tasks.append(task)


def plan(count=3, *, parent_child=False):
    chunks = tuple(
        KnowledgeChunk(f"text-{index}", "", index, index * 8, index * 8 + 7,
                       index % 2 if parent_child else -1)
        for index in range(count)
    )
    parents = (
        (KnowledgeParentChunk("parent-0", 0, 0, 16), KnowledgeParentChunk("parent-1", 1, 16, 24))
        if parent_child
        else ()
    )
    return KnowledgeChunkPlan(" ".join(chunk.content for chunk in chunks), chunks, parents)


def execute(*, chunk_plan=None, **overrides):
    writer = overrides.pop("chunk_writer", RecordingChunkWriter())
    indexer = overrides.pop("indexer", RecordingIndexer())
    options = {
        "tenant_id": 5,
        "knowledge_id": "doc-1",
        "knowledge_base_id": "kb-1",
        "title": "Guide",
        "chunk_writer": writer,
        "indexer": indexer,
        "embedder": object(),
        "retriever_types": ("vector",),
        "embedding_dimensions": 3,
        "id_factory": iter(f"chunk-{index}" for index in range(100)).__next__,
    }
    options.update(overrides)
    return ingest_knowledge_chunk_plan(chunk_plan or plan(), **options), writer, indexer


def test_ingest_persists_all_chunks_and_indexes_children_in_bounded_windows():
    result, writer, indexer = execute(index_window_size=2)

    assert len(writer.created) == 3
    assert writer.deleted == []
    assert [len(window[1]) for window in indexer.windows] == [2, 1]
    assert all(window[0] is not None and window[2] == ("vector",) for window in indexer.windows)
    assert indexer.estimates == [(3, 3)]
    assert result.indexed_chunk_count == 3
    assert result.estimated_storage_bytes == sum(
        len(f"Guide\ntext-{index}".encode()) + 218 for index in range(3)
    )


def test_quota_preflight_rejects_before_chunk_or_index_writes():
    writer = RecordingChunkWriter()
    indexer = RecordingIndexer()

    with pytest.raises(QuotaExceededError) as raised:
        execute(
            chunk_writer=writer,
            indexer=indexer,
            available_storage_bytes=1,
        )

    assert raised.value.estimated_bytes > raised.value.available_bytes
    assert writer.created == []
    assert indexer.windows == []


def test_failed_index_window_rolls_back_only_new_index_and_chunk_ids():
    writer = RecordingChunkWriter()
    indexer = RecordingIndexer(fail_window=2)

    with pytest.raises(RuntimeError, match="index write failed"):
        execute(
            chunk_writer=writer,
            indexer=indexer,
            index_window_size=1,
        )

    assert len(indexer.windows) == 2
    assert indexer.deleted == [("chunk-0", "chunk-1", "chunk-2")]
    assert writer.deleted == [("chunk-0", "chunk-1", "chunk-2")]


def test_parent_rows_persist_but_only_text_children_are_indexed():
    result, writer, indexer = execute(chunk_plan=plan(3, parent_child=True))

    assert [chunk.chunk_type for chunk in writer.created] == [
        "parent_text",
        "parent_text",
        "text",
        "text",
        "text",
    ]
    assert [chunk.parent_chunk_id for chunk in writer.created[2:]] == [
        "chunk-0",
        "chunk-1",
        "chunk-0",
    ]
    assert result.indexed_chunk_count == 3
    assert len(indexer.windows[0][1]) == 3


def test_keyword_only_ingest_skips_embedder_but_still_estimates_and_indexes():
    result, _, indexer = execute(
        embedder=None,
        retriever_types=("keywords",),
        embedding_dimensions=0,
    )

    assert indexer.estimates == [(3, 0)]
    assert indexer.windows[0][0] is None
    assert indexer.windows[0][2] == ("keywords",)
    assert result.indexed_chunk_count == 3


def test_ingest_persists_chunks_without_index_rows_when_retrieval_is_disabled():
    result, writer, indexer = execute(retriever_types=(), embedder=None)

    assert len(writer.created) == 3
    assert indexer.estimates == []
    assert indexer.windows == []
    assert result.indexed_chunk_count == 0
    assert result.estimated_storage_bytes == 0


def test_success_finalizes_knowledge_state_and_adjusts_tenant_storage_delta():
    accountant = RecordingStorageAccountant()
    state = KnowledgeProcessingState(
        parse_status="processing",
        summary_status="completed",
        error_message="prior attempt failed",
    )

    result, _, _ = execute(
        tenant_storage_accountant=accountant,
        current_tenant_storage_used=1000,
        previous_document_storage=400,
        knowledge_state=state,
        now=NOW,
    )

    assert result.estimated_storage_bytes == 690
    assert result.tenant_storage.storage_used == 1290
    assert result.tenant_storage.delta == 290
    assert accountant.adjustments == [(5, 290)]
    assert result.processing_state.parse_status == "processing"
    assert result.processing_state.summary_status == "none"
    assert result.processing_state.error_message == "prior attempt failed"
    assert result.processing_state.processed_at == NOW
    assert result.processing_state.storage_size == 690


def test_storage_accounting_failure_is_reported_without_reverting_indexed_chunks():
    accountant = RecordingStorageAccountant(error=RuntimeError("tenant update failed"))

    result, writer, indexer = execute(
        tenant_storage_accountant=accountant,
        current_tenant_storage_used=1000,
        previous_document_storage=0,
    )

    assert len(writer.created) == 3
    assert indexer.deleted == []
    assert result.storage_accounting_error == "tenant update failed"
    assert result.tenant_storage.storage_used == 1690


def test_image_fanout_runs_after_indexing_and_excludes_over_budget_images():
    indexer = RecordingIndexer()
    counter = MultimodalPendingCounter()
    queue = RecordingTaskEnqueuer(
        before_enqueue=lambda _task: (_ for _ in ()).throw(
            AssertionError("fan-out ran before text indexing")
        )
        if not indexer.windows
        else None
    )
    image_options = KnowledgeImageFanoutOptions(
        images=(
            SimpleNamespace(
                original_ref="source-a",
                serving_url="https://cdn/image-a.png",
                source_locators=({"page": 3},),
                skip_multimodal=False,
            ),
            SimpleNamespace(
                original_ref="source-b",
                serving_url="https://cdn/image-b.png",
                source_locators=(),
                skip_multimodal=True,
            ),
        ),
        enabled=True,
        metadata={"image_source_type": "pdf"},
        process_config={"image_pipeline_id": "smartocr"},
        language="vi-VN",
        attempt=3,
        counter=counter,
        enqueuer=queue,
        image_task_factory=lambda payload: {"kind": "image", "payload": payload},
        post_process_task_factory=lambda payload: {
            "kind": "post-process", "payload": payload
        },
    )

    chunk_plan = KnowledgeChunkPlan(
        "figure ![](https://cdn/image-a.png)",
        (KnowledgeChunk("figure ![](https://cdn/image-a.png)", "", 0, 0, 36),),
    )
    state = KnowledgeProcessingState(parse_status="processing")
    result, writer, _ = execute(
        chunk_plan=chunk_plan,
        indexer=indexer,
        image_fanout=image_options,
        knowledge_state=state,
    )

    assert len(writer.created) == 1
    assert result.image_fanout.planned == result.image_fanout.enqueued == 1
    assert not result.image_fanout.post_process_enqueued
    assert len(queue.tasks) == 1
    assert queue.tasks[0]["payload"]["chunk_id"] == writer.created[0].id
    assert queue.tasks[0]["payload"]["source_locators"] == [{"page": 3}]
    assert result.processing_state.parse_status == "processing"
    assert counter.decrement(
        multimodal_pending_key("doc-1"), result.image_fanout.counter_batch
    ) == (0, True)


def test_vector_ingest_requires_embedder_before_writing():
    writer = RecordingChunkWriter()
    with pytest.raises(ValueError, match="requires an embedding model"):
        execute(chunk_writer=writer, embedder=None)
    assert writer.created == []


def test_cancel_before_persist_has_no_side_effects():
    writer = RecordingChunkWriter()
    indexer = RecordingIndexer()
    event = Event()
    event.set()

    with pytest.raises(InterruptedError, match="cancelled"):
        execute(
            chunk_writer=writer,
            indexer=indexer,
            cancellation_event=event,
        )

    assert writer.created == []
    assert indexer.windows == []


def test_cancel_between_index_windows_rolls_back_created_data():
    writer = RecordingChunkWriter()
    event = Event()
    indexer = RecordingIndexer(cancellation_event=event)

    with pytest.raises(InterruptedError, match="cancelled"):
        execute(
            chunk_writer=writer,
            indexer=indexer,
            index_window_size=1,
            cancellation_event=event,
        )

    assert len(indexer.windows) == 1
    assert len(indexer.deleted) == len(writer.deleted) == 1


def test_rollback_failure_preserves_original_and_cleanup_errors():
    writer = RecordingChunkWriter(fail_delete=True)
    indexer = RecordingIndexer(fail_window=1, fail_delete=True)

    with pytest.raises(KnowledgeIngestRollbackError) as raised:
        execute(chunk_writer=writer, indexer=indexer)

    assert str(raised.value.cause) == "embedding or index write failed"
    assert [str(error) for error in raised.value.cleanup_errors] == [
        "index rollback failed",
        "chunk rollback failed",
    ]
