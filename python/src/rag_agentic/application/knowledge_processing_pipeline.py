"""Compose parsed document images, chunking, indexing, and image fan-out.

This is the dependency-injected Python boundary corresponding to the ordered
work in Go ``knowledgeService.ProcessDocument`` and ``processChunks``. Database,
model, resource-catalog, and queue implementations remain application adapters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Callable
from threading import Event

from rag_agentic.application.knowledge_chunking import (
    KnowledgeChunk,
    KnowledgeChunkPlan,
    prepare_knowledge_chunks,
)
from rag_agentic.application.knowledge_document_parse import PreparedKnowledgeSource
from rag_agentic.application.knowledge_ingest import (
    KnowledgeChunkStore,
    KnowledgeImageFanoutOptions,
    KnowledgeIndex,
    KnowledgeIngestResult,
    TenantStorageAccountant,
    ingest_knowledge_chunk_plan,
)
from rag_agentic.application.knowledge_processing_state import KnowledgeProcessingState
from rag_agentic.chunking import SplitterConfig
from rag_agentic.source_locations import SourceBlock, remap_source_blocks


@dataclass(frozen=True, slots=True)
class KnowledgeProcessingPipelineResult:
    source: PreparedKnowledgeSource
    chunk_plan: KnowledgeChunkPlan
    ingest: KnowledgeIngestResult


def process_prepared_knowledge_source(
    source: PreparedKnowledgeSource,
    *,
    splitter_config: SplitterConfig,
    title: str | None,
    chunk_writer: KnowledgeChunkStore,
    indexer: KnowledgeIndex,
    embedder: Any | None,
    retriever_types: Sequence[str],
    embedding_dimensions: int,
    available_storage_bytes: int | None = None,
    index_window_size: int = 200,
    id_factory: Callable[[], str] | None = None,
    cancellation_event: Event | None = None,
    previous_document_storage: int = 0,
    current_tenant_storage_used: int | None = None,
    tenant_storage_accountant: TenantStorageAccountant | None = None,
    knowledge_state: KnowledgeProcessingState | None = None,
    image_fanout: KnowledgeImageFanoutOptions | None = None,
    parent_child: bool = False,
    parent_size: int = 4096,
    child_size: int = 384,
    now: datetime | None = None,
) -> KnowledgeProcessingPipelineResult:
    """Chunk and ingest a prepared source, carrying its images through fan-out.

    Image fan-out always receives the images returned by source preparation,
    parser metadata, and the same text chunks that were persisted and indexed.
    Passage sources bypass document parsing but enter the same indexing path.
    """
    payload = source.payload
    if source.kind == "passages":
        chunks = tuple(
            KnowledgeChunk(
                content=passage.content,
                context_header="",
                seq=passage.seq,
                start=passage.start,
                end=passage.end,
            )
            for passage in source.passage_chunks
        )
        plan = KnowledgeChunkPlan("".join(chunk.content for chunk in chunks), chunks)
        metadata: Mapping[str, Any] = {}
    else:
        parse_result = source.parse_result
        markdown = _string_field(parse_result, "markdown_content")
        blocks = _source_blocks(parse_result)
        if source.original_markdown and source.original_markdown != markdown:
            blocks = tuple(
                remap_source_blocks(blocks, source.original_markdown, markdown)
            )
        plan = prepare_knowledge_chunks(
            markdown,
            splitter_config,
            source_blocks=blocks,
            parent_child=parent_child,
            parent_size=parent_size,
            child_size=child_size,
        )
        metadata = _mapping_field(parse_result, "metadata")

    selected_fanout = None
    if image_fanout is not None:
        selected_fanout = replace(
            image_fanout,
            images=source.stored_images,
            metadata=metadata,
        )

    ingest = ingest_knowledge_chunk_plan(
        plan,
        tenant_id=payload.tenant_id,
        knowledge_id=payload.knowledge_id,
        knowledge_base_id=payload.knowledge_base_id,
        title=title,
        chunk_writer=chunk_writer,
        indexer=indexer,
        embedder=embedder,
        retriever_types=retriever_types,
        embedding_dimensions=embedding_dimensions,
        available_storage_bytes=available_storage_bytes,
        index_window_size=index_window_size,
        id_factory=id_factory,
        cancellation_event=cancellation_event,
        previous_document_storage=previous_document_storage,
        current_tenant_storage_used=current_tenant_storage_used,
        tenant_storage_accountant=tenant_storage_accountant,
        knowledge_state=knowledge_state,
        has_pending_multimodal=bool(
            selected_fanout
            and selected_fanout.enabled
            and selected_fanout.enqueuer is not None
            and any(not image.skip_multimodal for image in source.stored_images)
        ),
        image_fanout=selected_fanout,
        now=now,
    )
    return KnowledgeProcessingPipelineResult(source, plan, ingest)


def _string_field(value: Any, name: str) -> str:
    field = value.get(name, "") if isinstance(value, Mapping) else getattr(value, name, "")
    return field if isinstance(field, str) else ""


def _mapping_field(value: Any, name: str) -> Mapping[str, Any]:
    field = value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)
    return field if isinstance(field, Mapping) else {}


def _source_blocks(value: Any) -> tuple[SourceBlock, ...]:
    raw_blocks = value.get("source_blocks", ()) if isinstance(value, Mapping) else getattr(
        value, "source_blocks", ()
    )
    blocks: list[SourceBlock] = []
    for block in raw_blocks or ():
        if isinstance(block, SourceBlock):
            blocks.append(block)
            continue
        start = block.get("start") if isinstance(block, Mapping) else getattr(block, "start", None)
        end = block.get("end") if isinstance(block, Mapping) else getattr(block, "end", None)
        locator = block.get("locator") if isinstance(block, Mapping) else getattr(block, "locator", None)
        if type(start) is not int or type(end) is not int or not isinstance(locator, Mapping):
            raise ValueError("parser returned an invalid source block")
        blocks.append(SourceBlock(start, end, locator))
    return tuple(blocks)


__all__ = [
    "KnowledgeProcessingPipelineResult",
    "process_prepared_knowledge_source",
]
