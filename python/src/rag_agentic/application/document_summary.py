"""Document summary preparation and response validation.

This is the Python domain counterpart of ``knowledgeService.getSummary`` and
its summary-output helpers. Database access and task lifecycle stay in their
own application/transport boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping, Sequence
import unicodedata

from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.json_repair import repair_unescaped_value_quotes
from rag_agentic.searchutil import merge_text_chunks
from rag_agentic.models.api import ChatResponse


DEFAULT_SUMMARY_MAX_INPUT_CHARS = 8_192
DEFAULT_SUMMARY_MAX_TOKENS = 1_024
MIN_SUMMARY_TEXT_RUNES = 10
SUMMARY_FALLBACK_MAX_RUNES = 500
IMAGE_DOMINATED_TEXT_THRESHOLD = 200
OMIT_MARKER = "\n\n[...content omitted...]\n\n"

_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_IMAGE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_IMAGE_ORIGINAL_BLOCK = re.compile(
    r"<image_original>.*?</image_original>", re.DOTALL | re.IGNORECASE
)
_IMAGE_WRAPPER = re.compile(r"</?image(?:_caption|_ocr)?>", re.IGNORECASE)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class KnowledgeProfile:
    gist: str = ""
    topics: tuple[str, ...] = ()
    doc_type: str = ""
    typical_question: str = ""

    @classmethod
    def normalize(cls, value: Mapping[str, Any]) -> KnowledgeProfile | None:
        gist = _bounded_text(value.get("gist"), 120)
        doc_type = _bounded_text(value.get("doc_type"), 40)
        question = _bounded_text(value.get("typical_question"), 160)
        topics_raw = value.get("topics")
        topics: list[str] = []
        seen: set[str] = set()
        if isinstance(topics_raw, list):
            for raw in topics_raw:
                topic = _bounded_text(raw, 40)
                key = _topic_key(topic)
                if not key or key in seen:
                    continue
                seen.add(key)
                topics.append(topic)
                if len(topics) == 5:
                    break
        profile = cls(gist, tuple(topics), doc_type, question)
        return profile if any((gist, topics, doc_type, question)) else None


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    summary: str
    profile: KnowledgeProfile | None = None


class InsufficientSummaryContentError(ValueError):
    """The reconstructed body contains no usable text for an LLM call."""


class EmptySummaryOutputError(ValueError):
    """The summary model returned no user-visible content."""


class UnusableStructuredSummaryError(ValueError):
    """A JSON-shaped model response did not satisfy the summary contract."""


class TruncatedStructuredSummaryError(ValueError):
    """The provider truncated a structured JSON response at its token limit."""


def sort_summary_chunks(chunks: Sequence[ChunkRecord]) -> tuple[ChunkRecord, ...]:
    """Match Go's offset ordering, switching to index ordering after edits."""
    edited = any(chunk.content_revision > 0 for chunk in chunks)
    if edited:
        return tuple(sorted(chunks, key=lambda item: (item.chunk_index, item.id)))
    return tuple(sorted(chunks, key=lambda item: item.start_at))


def reconstruct_summary_content(chunks: Sequence[ChunkRecord]) -> str:
    """Rebuild the effective text body while preserving parser overlap rules."""
    ordered = sort_summary_chunks(chunks)
    if any(chunk.content_revision > 0 for chunk in ordered):
        return "\n\n".join(
            chunk.content
            for chunk in ordered
            if chunk.enabled and chunk.content.strip()
        )

    return merge_text_chunks(ordered, "")


def enrich_summary_images(
    content: str,
    chunks: Sequence[ChunkRecord],
    *,
    image_dominated_threshold: int = IMAGE_DOMINATED_TEXT_THRESHOLD,
) -> str:
    """Add image captions, and OCR for image-dominated documents, to the body."""
    source_ids = {chunk.id for chunk in chunks if chunk.chunk_type == "text"}
    by_identity: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if chunk.chunk_type not in {"image_ocr", "image_caption", "image_vector"}:
            continue
        if chunk.parent_chunk_id not in source_ids or not chunk.image_info_json:
            continue
        try:
            decoded = json.loads(chunk.image_info_json)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(decoded, list):
            continue
        for item in decoded:
            if not isinstance(item, Mapping):
                continue
            identity = str(item.get("url") or item.get("original_url") or "")
            if identity:
                by_identity.setdefault(identity, dict(item))
    if not by_identity:
        return content

    infos = sorted(
        by_identity.values(),
        key=lambda item: str(item.get("url") or item.get("original_url") or ""),
    )
    image_dominated = _real_text_rune_count(content) < image_dominated_threshold
    lookup: dict[str, Mapping[str, Any]] = {}
    for info in infos:
        for key in ("url", "original_url"):
            value = info.get(key)
            if isinstance(value, str) and value:
                lookup[value] = info

    processed: set[str] = set()

    def replace_image(match: re.Match[str]) -> str:
        image_url = match.group(2)
        processed.add(image_url)
        info = lookup.get(image_url)
        if info is None:
            return match.group(0)
        additions = []
        caption = info.get("caption")
        ocr_text = info.get("ocr_text")
        if isinstance(caption, str) and caption:
            additions.append(f"<image_caption>{caption}</image_caption>")
        if image_dominated and isinstance(ocr_text, str) and ocr_text:
            additions.append(f"<image_ocr>{ocr_text}</image_ocr>")
        return match.group(0) + ("\n" + "\n".join(additions) if additions else "")

    enriched = _MARKDOWN_IMAGE.sub(replace_image, content)
    extras: list[str] = []
    for info in infos:
        urls = {str(info.get("url") or ""), str(info.get("original_url") or "")} - {""}
        if urls & processed:
            continue
        caption = info.get("caption")
        ocr_text = info.get("ocr_text")
        if isinstance(caption, str) and caption:
            extras.append(f"<image_caption>{caption}</image_caption>")
        if image_dominated and isinstance(ocr_text, str) and ocr_text:
            extras.append(f"<image_ocr>{ocr_text}</image_ocr>")
    if extras:
        enriched += ("\n" if enriched else "") + "\n".join(extras)
    return enriched


def sample_long_content(content: str, max_chars: int) -> str:
    """Keep representative head, center and tail excerpts within a rune cap."""
    if max_chars <= 0:
        return ""
    runes = list(content)
    if len(runes) <= max_chars:
        return content
    marker_len = len(OMIT_MARKER)
    usable = max_chars - 2 * marker_len
    if usable < 100:
        return "".join(runes[:max_chars])
    head_len = usable * 60 // 100
    tail_len = usable * 20 // 100
    middle_len = usable - head_len - tail_len
    head = "".join(runes[:head_len])
    tail = "".join(runes[len(runes) - tail_len :])
    middle_start = max(head_len, len(runes) // 2 - middle_len // 2)
    middle_end = middle_start + middle_len
    if middle_end > len(runes) - tail_len:
        middle_end = len(runes) - tail_len
        middle_start = max(head_len, middle_end - middle_len)
    middle = "".join(runes[middle_start:middle_end])
    return head + OMIT_MARKER + middle + OMIT_MARKER + tail


def custom_metadata_text(value: str | bytes | Mapping[str, Any] | None) -> str:
    """Render user metadata deterministically; never expose ingestion metadata."""
    decoded: Any = value
    if isinstance(value, bytes):
        try:
            decoded = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return ""
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return ""
    if not isinstance(decoded, Mapping):
        return ""
    lines = []
    for raw_key in sorted(decoded, key=lambda item: str(item)):
        raw_value = decoded[raw_key]
        if raw_value is None:
            continue
        key = " ".join(str(raw_key).split())
        text = " ".join(str(raw_value).split())
        if key and text:
            lines.append(f"{key}: {text}")
    return "\n".join(lines)


def prepare_summary_input(
    content: str,
    custom_metadata: str | bytes | Mapping[str, Any] | None = None,
    *,
    max_input_chars: int = DEFAULT_SUMMARY_MAX_INPUT_CHARS,
    min_text_runes: int = MIN_SUMMARY_TEXT_RUNES,
) -> str:
    """Apply Go-compatible content sampling, sufficiency and metadata rules."""
    if max_input_chars <= 0:
        max_input_chars = DEFAULT_SUMMARY_MAX_INPUT_CHARS
    body = sample_long_content(content, max_input_chars)
    if _real_text_rune_count(body) < min_text_runes:
        raise InsufficientSummaryContentError(
            "insufficient text content for summary generation"
        )
    metadata = custom_metadata_text(custom_metadata)
    if metadata:
        body = f"Document metadata:\n{metadata}\n\nDocument content:\n{body}"
    return sample_long_content(body, max_input_chars)


def validate_summary_response(response: ChatResponse | None) -> str:
    if response is None:
        raise EmptySummaryOutputError("summary model returned empty output")
    content = _THINK_BLOCK.sub("", response.content).strip()
    if not content:
        raise EmptySummaryOutputError("summary model returned empty output")
    if _is_json_shaped(content) and _is_length_finish_reason(response.finish_reason):
        raise TruncatedStructuredSummaryError(
            "summary model output was truncated at the completion budget"
        )
    return content


def parse_document_summary_output(content: str) -> DocumentSummary:
    """Accept structured profiles and historical plain-text model replies."""
    content = content.strip().lstrip("\ufeff").strip()
    if not content:
        raise EmptySummaryOutputError("summary model returned empty output")
    json_shaped = _is_json_shaped(content)
    parsed = _parse_json_response(content)
    if parsed is None:
        if json_shaped:
            raise UnusableStructuredSummaryError(
                "summary model returned JSON without a usable summary"
            )
        return DocumentSummary(content)
    summary_value = parsed.get("summary")
    summary = summary_value.strip() if isinstance(summary_value, str) else ""
    profile = KnowledgeProfile.normalize(parsed)
    if not summary and profile is not None:
        summary = profile.gist
    if not summary:
        if json_shaped:
            raise UnusableStructuredSummaryError(
                "summary model returned JSON without a usable summary"
            )
        return DocumentSummary(content)
    return DocumentSummary(summary, profile)


def build_summary_chunk_content(summary: str, profile: KnowledgeProfile | None) -> str:
    summary = summary.strip()
    if (
        profile is not None
        and profile.gist.strip()
        and profile.gist.casefold() != summary.casefold()
    ):
        return f"# Summary\n{profile.gist.strip()}\n\n{summary}"
    return f"# Summary\n{summary}"


def _bounded_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    collapsed = " ".join(value.split())
    return collapsed[:limit].strip()


def _topic_key(value: str) -> str:
    value = " ".join(value.casefold().split())
    while value and unicodedata.category(value[0]).startswith("P"):
        if value[0] in "#@" and len(value) > 1 and value[1].isalnum():
            break
        value = value[1:].strip()
    while value and unicodedata.category(value[-1]).startswith("P"):
        if value[-1] in "#@" and len(value) > 1 and value[-2].isalnum():
            break
        value = value[:-1].strip()
    return value


def _real_text_rune_count(content: str) -> int:
    content = _IMAGE_ORIGINAL_BLOCK.sub("", content)
    content = _MARKDOWN_IMAGE.sub("", content)
    content = _HTML_IMAGE.sub("", content)
    content = _IMAGE_WRAPPER.sub("", content)
    return len(content.strip())


def _is_json_shaped(content: str) -> bool:
    if not content:
        return False
    if content[0] == "{":
        return True
    if content[0] != "[":
        return False
    try:
        return isinstance(json.loads(content), list)
    except json.JSONDecodeError:
        return content[1:].lstrip().startswith(("{", "[", '"'))


def _parse_json_response(content: str) -> Mapping[str, Any] | None:
    candidates = [content]
    fenced = _CODE_FENCE.search(content)
    if fenced:
        candidates.append(fenced.group(1).strip())
    balanced = _extract_balanced_json(content)
    if balanced:
        candidates.append(balanced)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            repaired = repair_unescaped_value_quotes(candidate)
            if repaired == candidate:
                continue
            try:
                value = json.loads(repaired)
            except json.JSONDecodeError:
                continue
        if isinstance(value, Mapping):
            return value
    return None


def _extract_balanced_json(content: str) -> str:
    positions = [(content.find(char), char) for char in "{["]
    positions = [(index, char) for index, char in positions if index >= 0]
    if not positions:
        return ""
    start, opener = min(positions)
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = escaped = False
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return content[start : index + 1].strip()
    return ""


def _is_length_finish_reason(reason: str) -> bool:
    return reason.strip().casefold() in {"length", "max_tokens", "max_output_tokens"}


__all__ = [
    "DEFAULT_SUMMARY_MAX_INPUT_CHARS",
    "DEFAULT_SUMMARY_MAX_TOKENS",
    "IMAGE_DOMINATED_TEXT_THRESHOLD",
    "MIN_SUMMARY_TEXT_RUNES",
    "SUMMARY_FALLBACK_MAX_RUNES",
    "DocumentSummary",
    "EmptySummaryOutputError",
    "InsufficientSummaryContentError",
    "KnowledgeProfile",
    "TruncatedStructuredSummaryError",
    "UnusableStructuredSummaryError",
    "build_summary_chunk_content",
    "custom_metadata_text",
    "enrich_summary_images",
    "parse_document_summary_output",
    "prepare_summary_input",
    "reconstruct_summary_content",
    "sample_long_content",
    "sort_summary_chunks",
    "validate_summary_response",
]
