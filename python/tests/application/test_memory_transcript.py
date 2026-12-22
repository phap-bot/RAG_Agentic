from datetime import datetime, timedelta, timezone

from rag_agentic.application.memory_transcript import collect_session_segments
from rag_agentic.models.memory import MemoryExtractionSession, MemoryMessageCursor, MemoryTranscriptMessage


class _MessageRepo:
    def __init__(self, rows):
        self.rows = rows

    def list_session_messages_after_cursor(self, session_id, cursor, limit):
        rows = self.rows
        if cursor.at is not None or cursor.id:
            rows = [
                row
                for row in rows
                if row.created_at > cursor.at
                or (row.created_at == cursor.at and row.id > cursor.id)
            ]
        return rows[:limit]

    def list_session_messages_before_time(self, session_id, before, limit):
        rows = [row for row in self.rows if row.created_at < before]
        return rows[-limit:]


def test_transcript_segments_keep_cursor_boundaries_context_and_cutoff():
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    rows = [
        MemoryTranscriptMessage("a", "user", "prior one", start),
        MemoryTranscriptMessage("b", "assistant", "answer", start + timedelta(minutes=1)),
        MemoryTranscriptMessage("c", "user", "prior two", start + timedelta(minutes=2)),
        MemoryTranscriptMessage("d", "user", "old cutoff", start + timedelta(minutes=3)),
        MemoryTranscriptMessage("e", "assistant", "reply", start + timedelta(minutes=4)),
        MemoryTranscriptMessage("f", "user", "new turn", start + timedelta(minutes=5)),
        MemoryTranscriptMessage("g", "assistant", "reply", start + timedelta(minutes=6)),
        MemoryTranscriptMessage("h", "user", "after a long pause", start + timedelta(hours=2)),
    ]
    repository = _MessageRepo(rows)
    session = MemoryExtractionSession(
        1, "alice", "chat", cursor=MemoryMessageCursor(start + timedelta(minutes=4), "e")
    )

    segments, more = collect_session_segments(repository, session, cutoff=start + timedelta(minutes=1))

    assert not more
    assert [line.content for line in segments[0].lines] == ["new turn"]
    assert segments[0].context == ("prior two", "old cutoff")
    assert segments[0].end == MemoryMessageCursor(start + timedelta(minutes=6), "g")
    assert [line.content for line in segments[1].lines] == ["after a long pause"]
    assert segments[1].context == ("new turn",)
    assert segments[1].end == MemoryMessageCursor(start + timedelta(hours=2), "h")


def test_transcript_page_is_capped_without_advancing_past_unread_rows():
    start = datetime(2026, 2, 1, tzinfo=timezone.utc)
    rows = [
        MemoryTranscriptMessage(f"{index:02}", "user", f"line {index}", start + timedelta(seconds=index))
        for index in range(41)
    ]
    segments, more = collect_session_segments(_MessageRepo(rows), MemoryExtractionSession(1, "alice", "chat"))

    assert more
    assert len(segments[0].lines) == 40
    assert segments[0].end == MemoryMessageCursor(start + timedelta(seconds=39), "39")


def test_transcript_truncates_long_lines_by_unicode_code_point():
    start = datetime(2026, 3, 1, tzinfo=timezone.utc)
    text = "界" * 1001
    rows = [MemoryTranscriptMessage("a", "user", text, start)]

    segments, _ = collect_session_segments(_MessageRepo(rows), MemoryExtractionSession(1, "alice", "chat"))

    assert len(segments[0].lines[0].content) == 1000
