"""Plan enrichment work from text, OCR, and caption chunks.

This ports the deterministic selection and task-counting rules in Go
``KnowledgePostProcessService.Handle``. Repository validation, state handoff,
task writes, and worker orchestration stay at the handler boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.searchutil import strip_markdown_images

QUESTION_GENERATION_BATCH_SIZE = 20
DEFAULT_QUESTION_COUNT = 3
MAX_QUESTION_COUNT = 10

_IMAGE_ORIGINAL_BLOCK = re.compile(
    r"(?is)<image_original\b[^>]*>.*?</image_original>"
)
_HTML_IMAGE_TAG = re.compile(r"(?i)<img\b[^>]*/?>")
_IMAGE_WRAPPER_TAG = re.compile(r"(?i)</?image[a-z_]*\b[^>]*/?>")


@dataclass(frozen=True, slots=True)
class QuestionGenerationBatch:
    batch_index: int
    chunk_ids: tuple[str, ...]
    previous_chunk_id: str = ""
    next_chunk_id: str = ""
    question_count: int = DEFAULT_QUESTION_COUNT


@dataclass(frozen=True, slots=True)
class KnowledgePostProcessPlan:
    text_chunks: tuple[ChunkRecord, ...]
    graph_chunks: tuple[ChunkRecord, ...]
    question_chunks: tuple[ChunkRecord, ...]
    question_batches: tuple[QuestionGenerationBatch, ...]
    will_spawn_summary: bool
    will_spawn_question: bool
    will_spawn_wiki: bool
    will_spawn_auto_tag: bool
    expected_subtasks: int


def chunk_has_extractable_text(content: str) -> bool:
    """Ignore image references/wrappers while retaining OCR and caption text."""
    content = strip_markdown_images(content)
    content = _IMAGE_ORIGINAL_BLOCK.sub("", content)
    content = _HTML_IMAGE_TAG.sub("", content)
    content = _IMAGE_WRAPPER_TAG.sub("", content)
    return bool(content.strip())


def select_graph_chunks(
    chunks: Sequence[ChunkRecord | None],
) -> tuple[ChunkRecord, ...]:
    """Select prose and scanned-page OCR, excluding captions and figure OCR."""
    text_by_id = {
        chunk.id: chunk
        for chunk in chunks
        if chunk is not None and chunk.chunk_type == "text"
    }
    selected: list[ChunkRecord] = []
    for chunk in chunks:
        if chunk is None:
            continue
        if chunk.chunk_type == "text":
            if chunk_has_extractable_text(chunk.content):
                selected.append(chunk)
        elif chunk.chunk_type == "image_ocr":
            if not chunk_has_extractable_text(chunk.content):
                continue
            parent = text_by_id.get(chunk.parent_chunk_id)
            if parent is not None and chunk_has_extractable_text(parent.content):
                continue
            selected.append(chunk)
        # Captions duplicate visual descriptions and are never graph input.
    return tuple(selected)


def plan_knowledge_post_process(
    chunks: Sequence[ChunkRecord | None],
    *,
    summary_enabled: bool,
    question_generation_enabled: bool,
    needs_embedding_model: bool,
    graph_enabled: bool,
    wiki_auto_generate_enabled: bool,
    auto_tag_enabled: bool,
    knowledge_base_type: str = "document",
    question_count: int = 0,
    batch_size: int = QUESTION_GENERATION_BATCH_SIZE,
) -> KnowledgePostProcessPlan:
    """Select inputs and calculate the exact number of counted child tasks."""
    if batch_size <= 0:
        raise ValueError("question-generation batch size must be positive")
    text_chunks = tuple(
        chunk
        for chunk in chunks
        if chunk is not None
        and chunk.chunk_type in {"text", "image_ocr", "image_caption"}
    )
    has_text_chunks = bool(text_chunks)

    will_spawn_summary = summary_enabled and has_text_chunks
    will_spawn_question = (
        question_generation_enabled and needs_embedding_model and has_text_chunks
    )
    will_spawn_wiki = wiki_auto_generate_enabled and has_text_chunks
    will_spawn_auto_tag = (
        auto_tag_enabled
        and knowledge_base_type == "document"
        and has_text_chunks
    )

    graph_candidates = select_graph_chunks(text_chunks)
    graph_chunks = graph_candidates if graph_enabled else ()
    question_chunks: tuple[ChunkRecord, ...] = ()
    batches: tuple[QuestionGenerationBatch, ...] = ()
    if will_spawn_question:
        question_chunks = tuple(
            sorted(
                (
                    chunk
                    for chunk in text_chunks
                    if chunk.chunk_type == "text"
                    and chunk_has_extractable_text(chunk.content)
                ),
                key=lambda chunk: chunk.start_at,
            )
        )
        batches = _question_batches(
            question_chunks,
            batch_size=batch_size,
            question_count=question_count,
        )

    expected_subtasks = (
        int(will_spawn_summary)
        + len(batches)
        + int(will_spawn_wiki)
        + len(graph_chunks)
    )
    return KnowledgePostProcessPlan(
        text_chunks=text_chunks,
        graph_chunks=graph_chunks,
        question_chunks=question_chunks,
        question_batches=batches,
        will_spawn_summary=will_spawn_summary,
        will_spawn_question=will_spawn_question,
        will_spawn_wiki=will_spawn_wiki,
        will_spawn_auto_tag=will_spawn_auto_tag,
        expected_subtasks=expected_subtasks,
    )


def _question_batches(
    chunks: Sequence[ChunkRecord], *, batch_size: int, question_count: int
) -> tuple[QuestionGenerationBatch, ...]:
    if question_count <= 0:
        question_count = DEFAULT_QUESTION_COUNT
    question_count = min(question_count, MAX_QUESTION_COUNT)
    batches: list[QuestionGenerationBatch] = []
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        batches.append(
            QuestionGenerationBatch(
                batch_index=len(batches),
                chunk_ids=tuple(chunk.id for chunk in chunks[start:end]),
                previous_chunk_id=chunks[start - 1].id if start else "",
                next_chunk_id=chunks[end].id if end < len(chunks) else "",
                question_count=question_count,
            )
        )
    return tuple(batches)


__all__ = [
    "DEFAULT_QUESTION_COUNT",
    "KnowledgePostProcessPlan",
    "MAX_QUESTION_COUNT",
    "QUESTION_GENERATION_BATCH_SIZE",
    "QuestionGenerationBatch",
    "chunk_has_extractable_text",
    "plan_knowledge_post_process",
    "select_graph_chunks",
]
