"""Decode structured memory extraction output from chat model responses.

Ports the JSON boundary helpers in Go's ``internal/application/service/memory/extract.go``.
Prompt construction, model calls, and persistence remain separate service concerns.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from typing import Any

EXTRACT_MAX_MESSAGES_PER_RUN = 40
EXTRACT_MAX_LINE_RUNES = 1000
EXTRACT_CONTEXT_LINES = 4
EXTRACT_SEGMENT_GAP = timedelta(hours=1)


@dataclass(frozen=True, slots=True)
class MemoryExtractionDecision:
    action: str = ""
    kind: str = ""
    target: int | None = None
    topic: str = ""
    content: str = ""
    importance: int = 0
    source: int | None = None
    expires_at: str = ""
    inferred: bool = False


@dataclass(frozen=True, slots=True)
class MemoryExtractionResponse:
    memories: tuple[MemoryExtractionDecision, ...] = ()
    topics: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TranscriptMessage:
    id: str
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class TranscriptLine:
    session_id: str
    message_id: str
    at: datetime
    content: str


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    session_id: str
    lines: tuple[TranscriptLine, ...]
    context: tuple[str, ...]
    end: datetime | None
    end_id: str


def segment_transcript_page(
    session_id: str,
    messages: tuple[TranscriptMessage | None, ...] | list[TranscriptMessage | None],
    *,
    cutoff: datetime | None = None,
    prior_context: tuple[str, ...] | list[str] = (),
    max_messages: int = EXTRACT_MAX_MESSAGES_PER_RUN,
    max_line_runes: int = EXTRACT_MAX_LINE_RUNES,
    context_lines: int = EXTRACT_CONTEXT_LINES,
    segment_gap: timedelta = EXTRACT_SEGMENT_GAP,
) -> tuple[tuple[TranscriptSegment, ...], bool]:
    """Group a bounded message page into user transcript segments.

    Every non-null row advances the segment checkpoint, even if it is an
    assistant row or older than the clear cutoff. Only non-empty user messages
    become model input. ``prior_context`` is fetched by the caller and shown
    read-only for the first segment.
    """
    if max_messages < 0:
        raise ValueError("max_messages must be non-negative")
    has_more = len(messages) > max_messages
    page = messages[:max_messages]

    raw_segments: list[tuple[list[TranscriptLine], datetime | None, str]] = []
    lines: list[TranscriptLine] = []
    end: datetime | None = None
    end_id = ""
    has_rows = False
    last_user_at: datetime | None = None

    def flush() -> None:
        nonlocal lines, end, end_id, has_rows
        if has_rows:
            raw_segments.append((lines, end, end_id))
        lines = []
        end = None
        end_id = ""
        has_rows = False

    for message in page:
        if message is None:
            continue
        content = message.content.strip()
        is_user = message.role == "user" and bool(content)
        if (
            is_user
            and last_user_at is not None
            and message.created_at - last_user_at > segment_gap
        ):
            flush()

        end, end_id = message.created_at, message.id
        has_rows = True
        if cutoff is not None and message.created_at <= cutoff:
            continue
        if not is_user:
            continue

        last_user_at = message.created_at
        lines.append(
            TranscriptLine(
                session_id=session_id,
                message_id=message.id,
                at=message.created_at,
                content=content[:max_line_runes],
            )
        )
    flush()

    segments: list[TranscriptSegment] = []
    for index, (segment_lines, segment_end, segment_end_id) in enumerate(raw_segments):
        if not segment_lines:
            context: tuple[str, ...] = ()
        elif index == 0:
            context = tuple(prior_context[-context_lines:]) if context_lines > 0 else ()
        else:
            previous_lines = raw_segments[index - 1][0]
            context = tuple(line.content for line in previous_lines[-context_lines:])
        segments.append(
            TranscriptSegment(
                session_id=session_id,
                lines=tuple(segment_lines),
                context=context,
                end=segment_end,
                end_id=segment_end_id,
            )
        )
    return tuple(segments), has_more


def is_truncated_response(response: Any | None) -> bool:
    """Treat missing/blank content and provider length stops as truncation."""
    if response is None:
        return True
    content = _field(response, "content", "Content", default="")
    if not isinstance(content, str) or not content.strip():
        return True
    return _field(response, "finish_reason", "FinishReason", default="") == "length"


def parse_extraction_response(content: str) -> MemoryExtractionResponse:
    """Parse JSON wrapped in optional prose or a Markdown code fence."""
    trimmed = content.strip()
    if not trimmed:
        return MemoryExtractionResponse()

    fence_start = trimmed.find("```")
    if fence_start >= 0:
        rest = trimmed[fence_start + 3 :]
        newline = rest.find("\n")
        if newline >= 0:
            rest = rest[newline + 1 :]
        fence_end = rest.find("```")
        if fence_end >= 0:
            rest = rest[:fence_end]
        trimmed = rest.strip()

    start, end = trimmed.find("{"), trimmed.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in response")
    payload = json.loads(trimmed[start : end + 1])
    if payload is None:
        return MemoryExtractionResponse()
    if not isinstance(payload, dict):
        raise ValueError("memory extraction response must be an object")

    raw_memories = payload.get("memories")
    if raw_memories is None:
        raw_memories = []
    if not isinstance(raw_memories, list):
        raise ValueError("memory extraction memories must be an array")
    memories = tuple(_parse_decision(item) for item in raw_memories)

    raw_topics = payload.get("topics")
    if raw_topics is None:
        raw_topics = []
    if not isinstance(raw_topics, list) or any(not isinstance(topic, str) for topic in raw_topics):
        raise ValueError("memory extraction topics must be an array of strings")
    return MemoryExtractionResponse(memories=memories, topics=tuple(raw_topics))


def parse_memory_expiry(value: str, *, now: datetime | None = None) -> datetime | None:
    """Accept future YYYY-MM-DD or RFC3339 expiry values; ignore invalid/past dates."""
    value = value.strip()
    if not value or value.casefold() == "null":
        return None
    parsed: datetime | None = None
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            iso_value = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
            parsed = datetime.fromisoformat(iso_value)
            if parsed.tzinfo is None:
                parsed = None
        except ValueError:
            parsed = None
    if parsed is None:
        return None
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return parsed if parsed > current else None


def _parse_decision(value: Any) -> MemoryExtractionDecision:
    if not isinstance(value, dict):
        raise ValueError("memory extraction decision must be an object")
    string_fields = ("action", "kind", "topic", "content", "expires_at")
    fields: dict[str, str] = {}
    for name in string_fields:
        item = value.get(name, "")
        if item is None:
            item = ""
        if not isinstance(item, str):
            raise ValueError(f"memory extraction {name} must be a string")
        fields[name] = item

    integer_fields: dict[str, int | None] = {}
    for name in ("target", "source"):
        item = value.get(name)
        if item is not None and (not isinstance(item, int) or isinstance(item, bool)):
            raise ValueError(f"memory extraction {name} must be an integer or null")
        integer_fields[name] = item
    importance = value.get("importance", 0)
    if not isinstance(importance, int) or isinstance(importance, bool):
        raise ValueError("memory extraction importance must be an integer")
    inferred = value.get("inferred", False)
    if not isinstance(inferred, bool):
        raise ValueError("memory extraction inferred must be a boolean")
    return MemoryExtractionDecision(
        **fields,
        target=integer_fields["target"],
        source=integer_fields["source"],
        importance=importance,
        inferred=inferred,
    )


def _field(value: Any, snake_name: str, pascal_name: str, *, default: Any) -> Any:
    if isinstance(value, dict):
        return value.get(snake_name, value.get(pascal_name, default))
    return getattr(value, snake_name, getattr(value, pascal_name, default))


__all__ = [
    "EXTRACT_CONTEXT_LINES",
    "EXTRACT_MAX_LINE_RUNES",
    "EXTRACT_MAX_MESSAGES_PER_RUN",
    "EXTRACT_SEGMENT_GAP",
    "MemoryExtractionDecision",
    "MemoryExtractionResponse",
    "TranscriptLine",
    "TranscriptMessage",
    "TranscriptSegment",
    "is_truncated_response",
    "parse_extraction_response",
    "parse_memory_expiry",
    "segment_transcript_page",
]
