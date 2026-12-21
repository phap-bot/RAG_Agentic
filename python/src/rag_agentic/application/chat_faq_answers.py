"""Populate retrieval FAQ hits from their authoritative chunk metadata."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
import logging
from typing import Protocol

from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.search_text import _trim_go_space

logger = logging.getLogger(__name__)


class FAQChunkStorage(Protocol):
    """Authorized batch reads for FAQ chunks, including shared-KB hits."""

    def fetch_chunks_by_ids(self, tenant_id: int, ids: Sequence[str]) -> Sequence[ChunkRecord]: ...


class FAQAnswerPopulator:
    """Replace FAQ question-only hits with the stored question and answers."""

    def __init__(self, storage: FAQChunkStorage) -> None:
        self._storage = storage

    def populate(self, tenant_id: int, results: Sequence[SearchHit]) -> tuple[SearchHit, ...]:
        if not results:
            return ()
        result_map: dict[str, list[int]] = defaultdict(list)
        chunk_ids: list[str] = []
        seen: set[str] = set()
        for index, result in enumerate(results):
            if result.chunk_type != "faq" or not result.id:
                continue
            result_map[result.id].append(index)
            if result.id not in seen:
                seen.add(result.id)
                chunk_ids.append(result.id)
        if not chunk_ids:
            return tuple(results)

        try:
            chunks = self._storage.fetch_chunks_by_ids(tenant_id, chunk_ids)
        except Exception:
            logger.warning("FAQ chunk lookup failed", exc_info=True)
            return tuple(results)

        updated = list(results)
        for chunk in chunks:
            try:
                metadata = _faq_metadata(chunk.metadata_json)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                logger.warning("FAQ metadata parse failed for chunk %s: %s", chunk.id, exc)
                continue
            content = build_faq_answer_content(metadata)
            if not content:
                continue
            for index in result_map.get(chunk.id, ()):
                result = updated[index]
                updated[index] = replace(
                    result,
                    passage=replace(result.passage, content=content),
                )
        return tuple(updated)


def _faq_metadata(raw: str | bytes | Mapping[str, object] | None) -> dict[str, object] | None:
    if raw is None or raw == "" or raw == b"":
        return None
    try:
        value = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("invalid FAQ metadata JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError("FAQ metadata must be an object")
    question = value.get("standard_question", "")
    answers = value.get("answers", ())
    if question is not None and not isinstance(question, str):
        raise ValueError("standard_question must be a string")
    for field in ("similar_questions", "negative_questions", "answers"):
        items = value.get(field)
        if items is not None and (
            not isinstance(items, list)
            or any(item is not None and not isinstance(item, str) for item in items)
        ):
            raise ValueError(f"{field} must be an array of strings")
    for field in ("answer_strategy", "source"):
        field_value = value.get(field)
        if field_value is not None and not isinstance(field_value, str):
            raise ValueError(f"{field} must be a string")
    version = value.get("version")
    if version is not None and (type(version) is not int or not -(1 << 63) <= version < (1 << 63)):
        raise ValueError("version must be a signed 64-bit integer")
    # FAQChunkMetadata ignores unrelated fields, just as Go's typed JSON decode does.
    return {"standard_question": question or "", "answers": answers or []}


def build_faq_answer_content(metadata: Mapping[str, object] | None) -> str:
    """Format sanitized FAQ metadata exactly as the chat merge stage does."""
    if metadata is None:
        return ""
    question = _trim_go_space(str(metadata.get("standard_question") or ""))
    raw_answers = metadata.get("answers") or ()
    answers: list[str] = []
    seen: set[str] = set()
    for answer in raw_answers:
        if not isinstance(answer, str):
            continue
        answer = _trim_go_space(answer)
        if answer and answer not in seen:
            seen.add(answer)
            answers.append(answer)
    if not question and not answers:
        return ""
    sections: list[str] = []
    if question:
        sections.append(f"Q: {question}")
    if answers:
        sections.append("Answer:\n" + "\n".join(f"- {answer}" for answer in answers))
    return _trim_go_space("\n".join(sections))


__all__ = ["FAQAnswerPopulator", "FAQChunkStorage", "build_faq_answer_content"]
