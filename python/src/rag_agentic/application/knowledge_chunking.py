"""Prepare retrievable knowledge chunks from converted document text.

This is the Python application-layer port of the chunk assembly in Go's
``knowledge_process.go`` and ``knowledge_create.go``. Parsing, image storage,
embedding, and persistence stay behind their own interfaces; this module owns
the deterministic boundary between parsed Markdown and indexable chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Callable
from uuid import uuid4

from rag_agentic.chunking import (
    SplitterConfig,
    derive_parent_child_configs,
    normalize_line_endings,
    split,
    split_parent_child,
)
from rag_agentic.source_locations import SourceBlock, SourceIndex


@dataclass(frozen=True)
class KnowledgeChunk:
    """Text chunk ready for persistence and embedding."""

    content: str
    context_header: str
    seq: int
    start: int
    end: int
    parent_index: int = -1
    source_locators: tuple[Mapping[str, object], ...] = ()

    def embedding_content(self) -> str:
        """Return the exact trimmed body plus optional retrieval context."""
        body = self.content.strip()
        if not self.context_header:
            return body
        return f"{self.context_header}\n\n{body}"


@dataclass(frozen=True)
class KnowledgeParentChunk:
    """Context parent stored for expansion but not vector indexed."""

    content: str
    seq: int
    start: int
    end: int
    source_locators: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True)
class KnowledgeChunkPlan:
    """Immutable output of document splitting before DB/model side effects."""

    content: str
    chunks: tuple[KnowledgeChunk, ...]
    parents: tuple[KnowledgeParentChunk, ...] = ()


@dataclass(frozen=True)
class PersistedKnowledgeChunk:
    """Chunk row payload matching ``types.Chunk`` fields used by ingest."""

    id: str
    tenant_id: int
    knowledge_id: str
    knowledge_base_id: str
    content: str
    context_header: str
    chunk_index: int
    start_at: int
    end_at: int
    chunk_type: str
    parent_chunk_id: str
    pre_chunk_id: str
    next_chunk_id: str
    source_locators: tuple[Mapping[str, object], ...]
    is_enabled: bool
    flags: int
    status: int
    created_at: datetime
    updated_at: datetime

    def embedding_content(self) -> str:
        body = self.content.strip()
        if not self.context_header:
            return body
        return f"{self.context_header}\n\n{body}"


def build_knowledge_index_content(title: str | None, chunk: KnowledgeChunk) -> str:
    """Add document title to the text sent to vector/keyword indexing.

    Custom metadata intentionally remains document-scoped and is not repeated
    into every embedding. This mirrors Go's ``knowledge_index_content.go``.
    """
    content = chunk.embedding_content()
    normalized_title = (title or "").strip()
    return f"{normalized_title}\n{content}" if normalized_title else content


def materialize_knowledge_chunks(
    plan: KnowledgeChunkPlan,
    *,
    tenant_id: int,
    knowledge_id: str,
    knowledge_base_id: str,
    id_factory: Callable[[], str] | None = None,
    now: datetime | None = None,
) -> tuple[PersistedKnowledgeChunk, ...]:
    """Build parent/text DB rows and their relationship links.

    This is the deterministic row-construction part of Go ``processChunks``;
    callers still own transaction boundaries, persistence, and cleanup.
    Blank text chunks are dropped before links are calculated, so neighbors
    always point to the next row that will actually be written.
    """
    create_id = id_factory or (lambda: str(uuid4()))
    used_ids: set[str] = set()

    def new_id() -> str:
        identifier = create_id()
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("chunk ID factory must return a non-empty string")
        if identifier in used_ids:
            raise ValueError(f"chunk ID factory returned duplicate ID {identifier!r}")
        used_ids.add(identifier)
        return identifier

    timestamp = now or datetime.now(timezone.utc)
    parent_ids = [new_id() for _ in plan.parents]
    persisted: list[PersistedKnowledgeChunk] = []

    for index, parent in enumerate(plan.parents):
        persisted.append(
            PersistedKnowledgeChunk(
                id=parent_ids[index],
                tenant_id=tenant_id,
                knowledge_id=knowledge_id,
                knowledge_base_id=knowledge_base_id,
                content=parent.content,
                context_header="",
                chunk_index=parent.seq,
                start_at=parent.start,
                end_at=parent.end,
                chunk_type="parent_text",
                parent_chunk_id="",
                pre_chunk_id=parent_ids[index - 1] if index else "",
                next_chunk_id=(
                    parent_ids[index + 1] if index + 1 < len(parent_ids) else ""
                ),
                source_locators=parent.source_locators,
                is_enabled=True,
                flags=0,
                status=0,
                created_at=timestamp,
                updated_at=timestamp,
            )
        )

    text_rows: list[PersistedKnowledgeChunk] = []
    for chunk in plan.chunks:
        if not chunk.content.strip():
            continue
        if chunk.parent_index < -1 or chunk.parent_index >= len(parent_ids):
            raise ValueError("chunk plan contains an invalid parent index")
        text_rows.append(
            PersistedKnowledgeChunk(
                id=new_id(),
                tenant_id=tenant_id,
                knowledge_id=knowledge_id,
                knowledge_base_id=knowledge_base_id,
                content=chunk.content,
                context_header=chunk.context_header,
                chunk_index=chunk.seq,
                start_at=chunk.start,
                end_at=chunk.end,
                chunk_type="text",
                parent_chunk_id=(
                    parent_ids[chunk.parent_index] if chunk.parent_index >= 0 else ""
                ),
                pre_chunk_id="",
                next_chunk_id="",
                source_locators=chunk.source_locators,
                is_enabled=True,
                flags=0,
                status=0,
                created_at=timestamp,
                updated_at=timestamp,
            )
        )

    if not plan.parents:
        for index, row in enumerate(text_rows):
            text_rows[index] = replace(
                row,
                pre_chunk_id=text_rows[index - 1].id if index else "",
                next_chunk_id=(
                    text_rows[index + 1].id
                    if index + 1 < len(text_rows)
                    else ""
                ),
            )
    return tuple(persisted + text_rows)


def build_knowledge_index_rows(
    chunks: Sequence[PersistedKnowledgeChunk], title: str | None
) -> list[dict[str, object]]:
    """Create vector/keyword rows for text children; context parents stay DB-only."""
    rows: list[dict[str, object]] = []
    for chunk in chunks:
        if chunk.chunk_type != "text" or not chunk.content.strip():
            continue
        rows.append(
            {
                "content": build_knowledge_index_content(
                    title,
                    KnowledgeChunk(
                        content=chunk.content,
                        context_header=chunk.context_header,
                        seq=chunk.chunk_index,
                        start=chunk.start_at,
                        end=chunk.end_at,
                        source_locators=chunk.source_locators,
                    ),
                ),
                "source_id": chunk.id,
                "source_type": 0,
                "chunk_id": chunk.id,
                "knowledge_id": chunk.knowledge_id,
                "knowledge_base_id": chunk.knowledge_base_id,
                "tag_id": "",
                "is_enabled": chunk.is_enabled,
            }
        )
    return rows


def prepare_knowledge_chunks(
    markdown: str,
    config: SplitterConfig,
    *,
    source_blocks: Sequence[SourceBlock] = (),
    parent_child: bool = False,
    parent_size: int = 4096,
    child_size: int = 384,
) -> KnowledgeChunkPlan:
    """Normalize, split, and attach source locators without I/O.

    Offsets are Python Unicode code-point offsets, matching Go rune offsets.
    Parent indexes are stable positions into ``plan.parents``; ``-1`` marks
    a standalone chunk. Locators are attached independently to parents and
    children so either can be cited after persistence.
    """
    content = normalize_line_endings(markdown)
    source_index = SourceIndex.build(content, source_blocks)

    def locators(start: int, end: int) -> tuple[Mapping[str, object], ...]:
        if source_index is None:
            return ()
        return tuple(source_index.locators(start, end))

    if parent_child:
        parent_config, child_config = derive_parent_child_configs(
            config, parent_size, child_size
        )
        result = split_parent_child(content, parent_config, child_config)
        parents = tuple(
            KnowledgeParentChunk(
                content=chunk.content,
                seq=chunk.seq,
                start=chunk.start,
                end=chunk.end,
                source_locators=locators(chunk.start, chunk.end),
            )
            for chunk in result.parents
        )
        chunks = tuple(
            KnowledgeChunk(
                content=chunk.content,
                context_header=chunk.context_header,
                seq=chunk.seq,
                start=chunk.start,
                end=chunk.end,
                parent_index=chunk.parent_index,
                source_locators=locators(chunk.start, chunk.end),
            )
            for chunk in result.children
        )
        if any(
            chunk.parent_index < -1 or chunk.parent_index >= len(parents)
            for chunk in chunks
        ):
            raise ValueError("chunker produced an invalid parent index")
        return KnowledgeChunkPlan(content, chunks, parents)

    chunks = tuple(
        KnowledgeChunk(
            content=chunk.content,
            context_header=chunk.context_header,
            seq=chunk.seq,
            start=chunk.start,
            end=chunk.end,
            source_locators=locators(chunk.start, chunk.end),
        )
        for chunk in split(content, config)
    )
    return KnowledgeChunkPlan(content, chunks)


__all__ = [
    "KnowledgeChunk",
    "KnowledgeChunkPlan",
    "KnowledgeParentChunk",
    "PersistedKnowledgeChunk",
    "build_knowledge_index_rows",
    "build_knowledge_index_content",
    "materialize_knowledge_chunks",
    "prepare_knowledge_chunks",
]
