from datetime import datetime, timedelta, timezone

import pytest

from rag_agentic.application.memory_extraction import (
    is_truncated_response,
    parse_extraction_response,
    parse_memory_expiry,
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
