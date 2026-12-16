"""Passage text preparation for relevance models.

Ported from ``internal/reranking/passage.go`` in Tencent/WeKnora. Prose loses
formatting noise while fenced code stays intact so URLs, markup, operators,
and XML that carry evidence are not rewritten as prose.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from typing import Any


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PassageSource:
    """Rerank-relevant fields from a retrieval result.

    This narrow DTO mirrors the fields ``internal/types.SearchResult`` uses
    for passage construction, without copying the full API/search result model.
    """

    content: str
    knowledge_title: str = ""
    context_header: str = ""
    chunk_type: str = ""
    image_info_json: str | bytes | None = None
    chunk_metadata_json: str | bytes | None = None
    skip_generated_questions: bool = False
    result_id: str = ""


_MARKDOWN_IMAGE = re.compile(
    r"!\[[^\]]*\]\([^() \t\r\n\f]*(?:\([^)]*\)[^() \t\r\n\f]*)*\)"
)
_LINKED_IMAGE = re.compile(
    r"\[!\[([^\]]*)\]\(([^() \t\r\n\f]*(?:\([^)]*\)[^() \t\r\n\f]*)*)\)\]"
    r"\([^() \t\r\n\f]*(?:\([^)]*\)[^() \t\r\n\f]*)*\)"
)
_MARKDOWN_LINK = re.compile(
    r"\[([^\]]+)\]\([^() \t\r\n\f]*(?:\([^)]*\)[^() \t\r\n\f]*)*\)"
)
_RAW_URL = re.compile(r"https?://[^ \t\r\n\f)\]>]+")
_LATEX_BLOCK = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_TABLE_SEPARATOR = re.compile(r"(?m)^[ \t]*\|[ \t:|-]+\|[ \t]*$")
_TABLE_ROW = re.compile(r"(?m)^[ \t]*\|(.+?)\|[ \t]*$")
_HEADING_PREFIX = re.compile(r"(?m)^#{1,6}[ \t\r\n\f]+")
_BLOCKQUOTE = re.compile(r"(?m)^>[ \t\r\n\f]?")
_BOLD_ITALIC_3 = re.compile(r"\*{3}(.+?)\*{3}")
_BOLD_ITALIC_2 = re.compile(r"\*{2}(.+?)\*{2}")
_BOLD_ITALIC_1 = re.compile(r"\*(.+?)\*")
_EXCESSIVE_NEWLINES = re.compile(r"\n{3,}")
_LIST_MARKER = re.compile(r"(?m)^[\t ]*(?:[-*+]|\d+\.)[ \t\r\n\f]+")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def _passage_fence(line: str) -> tuple[str, int, str]:
    """Recognize a top-level CommonMark fence with up to three leading spaces."""
    trimmed = line.lstrip(" ")
    if len(line) - len(trimmed) > 3 or not trimmed:
        return "", 0, ""
    marker = trimmed[0]
    if marker not in ("`", "~"):
        return "", 0, ""
    length = 0
    while length < len(trimmed) and trimmed[length] == marker:
        length += 1
    return marker, length, trimmed[length:]


def clean_passage(text: str) -> str:
    """Strip prose markup while unwrapping and preserving fenced code blocks."""
    output: list[str] = []
    prose: list[str] = []
    fence_char = ""
    fence_length = 0

    def flush_prose() -> None:
        if prose:
            output.append(_clean_passage_prose("".join(prose)))
            prose.clear()

    # Split only at LF, matching Go's strings.SplitAfterSeq(text, "\n").
    pieces = text.split("\n")
    for index, piece in enumerate(pieces):
        line = piece + ("\n" if index < len(pieces) - 1 else "")
        marker, length, tail = _passage_fence(line)
        if not fence_char:
            if length < 3 or (marker == "`" and "`" in tail):
                prose.append(line)
                continue
            flush_prose()
            fence_char, fence_length = marker, length
        elif (
            marker == fence_char
            and length >= fence_length
            and not tail.strip(" \t\r\n")
        ):
            fence_char, fence_length = "", 0
        else:
            output.append(line)

    flush_prose()
    return "".join(output).strip()


def enriched_passage(source: PassageSource) -> str:
    """Add distinct image captions/OCR and generated questions to clean text."""
    combined = clean_passage(source.content)
    body = source.content.strip()
    enrichments: list[str] = []

    if source.image_info_json:
        try:
            image_infos = _decode_json(source.image_info_json)
            if image_infos is None:
                image_infos = []
            if not isinstance(image_infos, list):
                raise ValueError("image info must be an array or null")
            for image in image_infos:
                if image is None:
                    image = {}
                image = _object(image, "image info entry")
                validate_image_info(image)
                for key in ("caption", "ocr_text"):
                    text = image.get(key) or ""
                    if text and text.strip() != body:
                        enrichments.append(text)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning(
                "[Rerank] Failed to parse image info of chunk %s: %s",
                source.result_id,
                exc,
            )

    if source.chunk_metadata_json:
        try:
            metadata = _decode_json(source.chunk_metadata_json)
            metadata = {} if metadata is None else _object(metadata, "chunk metadata")
            questions = _generated_questions(metadata)
            if not source.skip_generated_questions and questions:
                enrichments.append("; ".join(questions))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning(
                "[Rerank] Failed to parse chunk metadata of chunk %s: %s",
                source.result_id,
                exc,
            )

    if not enrichments:
        return combined
    if combined:
        combined += "\n\n"
    return combined + "\n".join(enrichments)


def model_passage(source: PassageSource) -> str:
    """Build the text scored by a reranker from title, breadcrumb, and body."""
    passage = enriched_passage(source)
    if not passage.strip() or source.chunk_type == "faq":
        return passage
    header = source.context_header.strip()
    title = source.knowledge_title.strip()
    if header:
        passage = header + "\n\n" + passage
    if title:
        passage = title + "\n\n" + passage
    return passage


def _decode_json(value: str | bytes) -> Any:
    return json.loads(value, parse_constant=_reject_json_constant)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _validate_string_fields(value: dict[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        item = value.get(field)
        if item is not None and not isinstance(item, str):
            raise ValueError(f"{field} must be a string or null")


def _validate_int_fields(value: dict[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        item = value.get(field)
        if item is not None and (
            type(item) is not int or not -(1 << 63) <= item <= (1 << 63) - 1
        ):
            raise ValueError(f"{field} must be an integer or null")


def validate_image_info(image: dict[str, Any]) -> None:
    """Validate one image-info object against Go's ``types.ImageInfo`` shape."""
    _validate_string_fields(
        image, ("sha256", "url", "original_url", "caption", "ocr_text")
    )
    _validate_int_fields(image, ("start_pos", "end_pos"))
    attrs = image.get("attrs")
    if attrs is None:
        return
    attrs = _object(attrs, "image attrs")
    _validate_string_fields(attrs, ("schema",))
    attr_source = attrs.get("source")
    if attr_source is not None:
        attr_source = _object(attr_source, "image attrs source")
        _validate_string_fields(attr_source, ("schema", "prompt"))
        custom = attr_source.get("custom")
        if custom is not None and not isinstance(custom, bool):
            raise ValueError("image attrs source custom must be a boolean or null")
    attr_values = attrs.get("attrs")
    if attr_values is not None:
        _object(attr_values, "image attrs values")


def _generated_questions(metadata: dict[str, Any]) -> list[str]:
    _validate_int_fields(metadata, ("generated_questions_revision",))
    questions = metadata.get("generated_questions")
    if questions is None:
        return []
    if not isinstance(questions, list):
        raise ValueError("generated_questions must be an array or null")
    strings = []
    for question in questions:
        if question is None:
            question = {}
        question = _object(question, "generated question")
        _validate_string_fields(question, ("id", "question"))
        _validate_int_fields(question, ("content_revision",))
        strings.append(question.get("question") or "")
    return strings


def _clean_passage_prose(text: str) -> str:
    text = _LATEX_BLOCK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = _LINKED_IMAGE.sub(r"![\1](\2)", text)
    text = _MARKDOWN_IMAGE.sub("", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _RAW_URL.sub("", text)
    text = _TABLE_SEPARATOR.sub("", text)

    def format_table_row(match: re.Match[str]) -> str:
        cells = (cell.strip() for cell in match.group(1).split("|"))
        return ", ".join(cell for cell in cells if cell)

    text = _TABLE_ROW.sub(format_table_row, text)
    text = _HEADING_PREFIX.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _BOLD_ITALIC_3.sub(r"\1", text)
    text = _BOLD_ITALIC_2.sub(r"\1", text)
    text = _BOLD_ITALIC_1.sub(r"\1", text)
    text = _LIST_MARKER.sub("", text)
    return _EXCESSIVE_NEWLINES.sub("\n\n", text)


__all__ = [
    "PassageSource",
    "clean_passage",
    "enriched_passage",
    "model_passage",
    "validate_image_info",
]
