"""Prepare retrievable knowledge chunks from converted document text.

This is the Python application-layer port of the chunk assembly in Go's
``knowledge_process.go`` and ``knowledge_create.go``. Parsing, image storage,
embedding, and persistence stay behind their own interfaces; this module owns
the deterministic boundary between parsed Markdown and indexable chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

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


def build_knowledge_index_content(title: str | None, chunk: KnowledgeChunk) -> str:
    """Add document title to the text sent to vector/keyword indexing.

    Custom metadata intentionally remains document-scoped and is not repeated
    into every embedding. This mirrors Go's ``knowledge_index_content.go``.
    """
    content = chunk.embedding_content()
    normalized_title = (title or "").strip()
    return f"{normalized_title}\n{content}" if normalized_title else content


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
    "build_knowledge_index_content",
    "prepare_knowledge_chunks",
]
