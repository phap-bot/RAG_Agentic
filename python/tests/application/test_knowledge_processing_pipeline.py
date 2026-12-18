from datetime import datetime, timezone
from types import SimpleNamespace

from rag_agentic.application.knowledge_document_parse import PreparedKnowledgeSource
from rag_agentic.application.knowledge_image_resolver import StoredImage
from rag_agentic.application.knowledge_ingest import KnowledgeImageFanoutOptions
from rag_agentic.application.knowledge_processing_pipeline import (
    process_prepared_knowledge_source,
)
from rag_agentic.application.knowledge_processing_state import KnowledgeProcessingState
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    multimodal_pending_key,
)
from rag_agentic.chunking import default_config
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.source_locations import SourceBlock


NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)


class ChunkWriter:
    def __init__(self):
        self.chunks = []

    def create_chunks(self, chunks):
        self.chunks.extend(chunks)

    def delete_chunks_by_id_list(self, _chunk_ids):
        raise AssertionError("successful indexing must not roll back chunks")


class Indexer:
    def __init__(self):
        self.rows = []

    def estimate_storage_size(self, rows, dimensions):
        self.rows.extend(rows)
        return 512 + dimensions

    def batch_index(self, _embedder, rows, _retriever_types):
        self.rows.extend(rows)

    def delete_by_chunk_id_list(self, _chunk_ids):
        raise AssertionError("successful indexing must not roll back vectors")


class Enqueuer:
    def __init__(self):
        self.tasks = []

    def enqueue(self, task):
        self.tasks.append(task)


def test_pipeline_carries_prepared_images_metadata_and_source_locators_to_fanout():
    markdown = "Quarterly report\n\n![diagram](resource://image-1)"
    original_markdown = (
        "Quarterly report\n\n![diagram](https://cdn.example/a-very-long-diagram-name.png)"
    )
    image = StoredImage(
        original_ref="parser://page-2/diagram",
        serving_url="resource://image-1",
        mime_type="image/png",
        inline=False,
        newly_stored=True,
        source_locators=({"type": "pdf", "page": 2},),
    )
    source = PreparedKnowledgeSource(
        kind="file",
        payload=DocumentProcessPayload(
            tenant_id=7,
            knowledge_id="knowledge-1",
            knowledge_base_id="kb-1",
        ),
        parse_result=SimpleNamespace(
            markdown_content=markdown,
            metadata={
                "image_source_type": "document",
                "image_source_types": '{"parser://page-2/diagram":"pdf_page"}',
            },
            source_blocks=[
                SourceBlock(0, len(original_markdown), {"type": "pdf", "page": 2})
            ],
        ),
        stored_images=(image,),
        original_markdown=original_markdown,
    )
    counter = MultimodalPendingCounter()
    queue = Enqueuer()
    image_options = KnowledgeImageFanoutOptions(
        images=(),  # Composition must take the prepared source's actual images.
        enabled=True,
        metadata={"stale": "metadata"},
        process_config={"image_pipeline_id": "smartocr"},
        language="vi-VN",
        attempt=6,
        counter=counter,
        enqueuer=queue,
        image_task_factory=lambda payload: {"kind": "image", "payload": payload},
        post_process_task_factory=lambda payload: {
            "kind": "post-process", "payload": payload
        },
        trace_context=None,
    )
    writer = ChunkWriter()
    indexer = Indexer()

    result = process_prepared_knowledge_source(
        source,
        splitter_config=default_config(),
        title="Annual report",
        chunk_writer=writer,
        indexer=indexer,
        embedder=object(),
        retriever_types=("vector",),
        embedding_dimensions=8,
        id_factory=lambda: "chunk-1",
        image_fanout=image_options,
        knowledge_state=KnowledgeProcessingState(parse_status="processing"),
        now=NOW,
    )

    assert result.chunk_plan.content == markdown
    assert len(writer.chunks) == result.ingest.indexed_chunk_count == 1
    assert writer.chunks[0].source_locators[0]["page"] == 2
    assert writer.chunks[0].source_locators[0]["quote"] == "Quarterly report"
    assert result.ingest.image_fanout.planned == result.ingest.image_fanout.enqueued == 1
    payload = queue.tasks[0]["payload"]
    assert payload["image_url"] == "resource://image-1"
    assert payload["chunk_id"] == "chunk-1"
    assert payload["image_source_type"] == "pdf_page"
    assert payload["source_locators"] == [{"type": "pdf", "page": 2}]
    assert result.ingest.processing_state.parse_status == "processing"
    assert counter.decrement(
        multimodal_pending_key("knowledge-1"), result.ingest.image_fanout.counter_batch
    ) == (0, True)
