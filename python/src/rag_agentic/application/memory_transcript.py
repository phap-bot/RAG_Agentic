"""Build bounded, coherent transcript segments for durable memory extraction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

from rag_agentic.models.memory import (
    MemoryExtractionSession,
    MemoryMessageCursor,
    MemoryTranscriptMessage,
)

EXTRACT_MAX_MESSAGES_PER_RUN = 40
EXTRACT_SEGMENT_GAP = timedelta(hours=1)
EXTRACT_CONTEXT_LINES = 4
EXTRACT_MAX_LINE_RUNES = 1000


class TranscriptMessageRepository(Protocol):
    def list_session_messages_after_cursor(
        self, session_id: str, cursor: MemoryMessageCursor, limit: int
    ) -> list[MemoryTranscriptMessage]: ...

    def list_session_messages_before_time(
        self, session_id: str, before: datetime, limit: int
    ) -> list[MemoryTranscriptMessage]: ...


@dataclass(frozen=True, slots=True)
class TranscriptLine:
    session_id: str
    message_id: str
    created_at: datetime
    content: str


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    session_id: str
    lines: tuple[TranscriptLine, ...]
    context: tuple[str, ...]
    end: MemoryMessageCursor


def collect_session_segments(
    repository: TranscriptMessageRepository,
    extraction: MemoryExtractionSession,
    cutoff: datetime | None = None,
) -> tuple[list[TranscriptSegment], bool]:
    """Read one stable page, grouping user turns by silence without skipping rows."""
    messages = repository.list_session_messages_after_cursor(
        extraction.session_id,
        extraction.cursor,
        EXTRACT_MAX_MESSAGES_PER_RUN + 1,
    )
    more = len(messages) > EXTRACT_MAX_MESSAGES_PER_RUN
    if more:
        messages = messages[:EXTRACT_MAX_MESSAGES_PER_RUN]

    segments: list[TranscriptSegment] = []
    lines: list[TranscriptLine] = []
    end = MemoryMessageCursor()
    has_rows = False
    last_user_at: datetime | None = None

    def flush() -> None:
        nonlocal lines, end, has_rows
        if has_rows:
            segments.append(TranscriptSegment(extraction.session_id, tuple(lines), (), end))
        lines = []
        end = MemoryMessageCursor()
        has_rows = False

    for message in messages:
        content = message.content.strip()
        is_user = message.role == "user" and bool(content)
        created_at = _utc(message.created_at)
        if is_user and last_user_at is not None and created_at - last_user_at > EXTRACT_SEGMENT_GAP:
            flush()
        end = MemoryMessageCursor(created_at, message.id)
        has_rows = True
        if cutoff is not None and created_at <= _utc(cutoff):
            continue
        if not is_user:
            continue
        last_user_at = created_at
        lines.append(
            TranscriptLine(
                extraction.session_id,
                message.id,
                created_at,
                content[:EXTRACT_MAX_LINE_RUNES],
            )
        )
    flush()

    completed: list[TranscriptSegment] = []
    for index, segment in enumerate(segments):
        if not segment.lines:
            completed.append(segment)
            continue
        if index == 0:
            context = _prior_context(repository, extraction.session_id, segment.lines, cutoff)
        else:
            previous_lines = segments[index - 1].lines
            context = tuple(line.content for line in previous_lines[-EXTRACT_CONTEXT_LINES:])
        completed.append(
            TranscriptSegment(segment.session_id, segment.lines, context, segment.end)
        )
    return completed, more


def _prior_context(
    repository: TranscriptMessageRepository,
    session_id: str,
    lines: tuple[TranscriptLine, ...],
    cutoff: datetime | None,
) -> tuple[str, ...]:
    if not lines:
        return ()
    previous = repository.list_session_messages_before_time(
        session_id, lines[0].created_at, EXTRACT_CONTEXT_LINES * 4
    )
    content: list[str] = []
    for message in previous:
        if message.role != "user":
            continue
        if cutoff is not None and _utc(message.created_at) <= _utc(cutoff):
            continue
        value = message.content.strip()
        if value:
            content.append(value[:EXTRACT_MAX_LINE_RUNES])
    return tuple(content[-EXTRACT_CONTEXT_LINES:])


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "EXTRACT_CONTEXT_LINES",
    "EXTRACT_MAX_LINE_RUNES",
    "EXTRACT_MAX_MESSAGES_PER_RUN",
    "EXTRACT_SEGMENT_GAP",
    "TranscriptLine",
    "TranscriptSegment",
    "collect_session_segments",
]
