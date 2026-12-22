from datetime import datetime, timedelta, timezone

import pytest

from rag_agentic.application.memory_extraction import (
    TranscriptMessage,
    is_truncated_response,
    parse_extraction_response,
    parse_memory_expiry,
    segment_transcript_page,
)


def test_extraction_parser_accepts_fenced_json_and_model_prose():
    response = parse_extraction_response(
        "Here is the result:\n```json\n"
        '{"memories":[{"action":"add","kind":"fact","topic":"DB",'
        '"content":"uses PostgreSQL","source":2}],"topics":["database"]}\n```'
    )
    assert response.memories[0].action == "add"
    assert response.memories[0].source == 2
    assert response.topics == ("database",)


def test_extraction_parser_treats_empty_and_null_as_no_memories():
    assert parse_extraction_response("").memories == ()
    assert parse_extraction_response('{"memories":null,"topics":null}').memories == ()


@pytest.mark.parametrize(
    "content",
    [
        "No JSON here",
        '{"memories":"bad"}',
        '{"memories":[{"target":"one"}]}',
        '{"memories":[{"inferred":"yes"}]}',
    ],
)
def test_extraction_parser_rejects_missing_json_and_wrong_field_types(content):
    with pytest.raises((ValueError, TypeError)):
        parse_extraction_response(content)


def test_expiry_accepts_only_future_date_or_rfc3339_values():
    now = datetime(2026, 5, 2, tzinfo=timezone.utc)
    assert parse_memory_expiry(" 2026-05-03 ", now=now) == datetime(
        2026, 5, 3, tzinfo=timezone.utc
    )
    assert parse_memory_expiry("2026-05-03T04:30:00+02:00", now=now) == datetime(
        2026, 5, 3, 4, 30, tzinfo=timezone(timedelta(hours=2))
    )
    assert parse_memory_expiry("2026-05-02", now=now) is None
    assert parse_memory_expiry("tomorrow", now=now) is None


def test_truncation_uses_blank_content_and_provider_finish_reason():
    assert is_truncated_response(None)
    assert is_truncated_response({"content": "  ", "finish_reason": "stop"})
    assert is_truncated_response({"content": "partial", "finish_reason": "length"})
    assert not is_truncated_response({"content": "done", "finish_reason": "stop"})


def test_transcript_page_splits_only_after_gap_and_checkpoints_assistant_rows():
    start = datetime(2026, 2, 1, 10, tzinfo=timezone.utc)
    messages = [
        TranscriptMessage("u1", "user", " first ", start),
        TranscriptMessage("a1", "assistant", "answer", start + timedelta(minutes=2)),
        TranscriptMessage("u2", "user", "same segment", start + timedelta(hours=1)),
        TranscriptMessage("a2", "assistant", "tail checkpoint", start + timedelta(hours=1, minutes=1)),
        TranscriptMessage("u3", "user", "new segment", start + timedelta(hours=2, minutes=2)),
    ]

    segments, more = segment_transcript_page(
        "session", messages, prior_context=["old-1", "old-2"]
    )
    assert not more
    assert len(segments) == 2
    assert [line.content for line in segments[0].lines] == ["first", "same segment"]
    assert segments[0].context == ("old-1", "old-2")
    assert segments[0].end_id == "a2"
    assert [line.content for line in segments[1].lines] == ["new segment"]
    assert segments[1].context == ("first", "same segment")


def test_transcript_page_applies_cutoff_but_keeps_checkpoint_and_more_flag():
    start = datetime(2026, 2, 1, tzinfo=timezone.utc)
    messages = [
        TranscriptMessage("old", "user", "cleared", start),
        TranscriptMessage("keep", "user", "keep this", start + timedelta(days=1)),
        TranscriptMessage("next", "assistant", "next page", start + timedelta(days=2)),
    ]
    segments, more = segment_transcript_page(
        "session", messages, cutoff=start, max_messages=2
    )
    assert more
    assert len(segments) == 1
    assert [line.content for line in segments[0].lines] == ["keep this"]
    assert segments[0].end_id == "keep"


def test_transcript_page_limits_line_by_unicode_codepoint_and_ignores_null_rows():
    start = datetime(2026, 2, 1, tzinfo=timezone.utc)
    messages = [
        None,
        TranscriptMessage("u1", "user", "界" * 5, start),
        TranscriptMessage("u2", "user", "ignored by page limit", start),
    ]
    segments, more = segment_transcript_page(
        "session", messages, max_messages=2, max_line_runes=3
    )
    assert more
    assert [line.content for line in segments[0].lines] == ["界" * 3]
