import json

import pytest

from rag_agentic.models.api import API
from rag_agentic.models.protocols.anthropic_messages import (
    AnthropicMessagesSettings,
    collect_stream,
    map_stop_reason,
    parse_response,
    process_stream,
)
from rag_agentic.models.stream import ResponseType


def test_parse_response_maps_text_thinking_tools_usage_and_signed_blocks():
    response = parse_response(
        json.dumps(
            {
                "content": [
                    {"type": "thinking", "thinking": "one", "signature": "sig-1"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "hello"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "search",
                        "input": {"q": "x"},
                    },
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 24,
                    "output_tokens": 2,
                    "cache_creation_input_tokens": 100,
                    "cache_read_input_tokens": 900,
                },
            }
        ),
    )

    assert response.content == "hello"
    assert response.reasoning_content == "one"
    assert response.reasoning_signature == f"{API.ANTHROPIC_MESSAGES}:sig-1"
    assert response.reasoning_metadata["anthropic_thinking_blocks"] == [
        {"type": "thinking", "thinking": "one", "signature": "sig-1"},
        {"type": "redacted_thinking", "data": "opaque"},
    ]
    assert response.tool_calls[0].function.arguments == '{"q":"x"}'
    assert response.finish_reason == "tool_calls"
    assert response.usage.prompt_tokens == 1024
    assert response.usage.total_tokens == 1026
    assert response.usage.cache_read_tokens == 900
    assert response.usage.cache_write_tokens == 100
    assert response.usage.cache_miss_tokens == 124


def test_parse_response_errors_and_unsupported_cache_accounting():
    with pytest.raises(ValueError, match="API error: invalid"):
        parse_response(b'{"error":{"message":"invalid"}}')

    response = parse_response(
        b'{"content":[],"stop_reason":"max_tokens","usage":{"input_tokens":4,"output_tokens":3}}',
        settings=AnthropicMessagesSettings(prompt_cache_accounting=False),
    )
    assert response.finish_reason == "length"
    assert response.usage.prompt_tokens == 4
    assert response.usage.cache_status == "unsupported"
    assert not response.usage.cache_reported

    explicit_null = parse_response(
        b'{"content":[{"type":"tool_use","id":"t","name":"tool","input":null}],"usage":{"input_tokens":2,"cache_read_input_tokens":null}}'
    )
    assert explicit_null.tool_calls[0].function.arguments == "null"
    assert explicit_null.usage.cache_status == "unreported"


def test_stream_assembles_interleaved_thinking_tools_and_cumulative_usage():
    events = [
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 4,
                    "cache_creation_input_tokens": 2,
                }
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "think"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "s1"},
        },
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "hello"},
        },
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search"},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": '{"q":'},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": '"x"}'},
        },
        {"type": "content_block_stop", "index": 2},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    body = "".join(
        f"data: {json.dumps(event, separators=(',', ':'))}\n\n" for event in events
    )
    responses = list(process_stream(body, model="claude"))

    thinking = "".join(
        event.content
        for event in responses
        if event.response_type == ResponseType.THINKING
    )
    answer = "".join(
        event.content
        for event in responses
        if event.response_type == ResponseType.ANSWER
    )
    assert thinking == "think"
    assert answer == "hello"
    final = next(
        event
        for event in reversed(responses)
        if event.done and event.response_type == ResponseType.ANSWER
    )
    assert final.finish_reason == "tool_calls"
    assert final.tool_calls[0].function.arguments == '{"q":"x"}'
    assert final.usage.prompt_tokens == 16
    assert final.usage.completion_tokens == 9
    assert final.usage.total_tokens == 25
    assert final.usage.cache_read_tokens == 4
    assert final.data["reasoning_signature"] == f"{API.ANTHROPIC_MESSAGES}:s1"
    assert (
        final.data["reasoning_metadata"]["anthropic_thinking_blocks"][0]["signature"]
        == "s1"
    )


def test_stream_drops_unclosed_tool_and_marks_eof_incomplete():
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t", "name": "search"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "{"},
        },
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    responses = list(process_stream(body))
    final = responses[-1]
    assert final.done and final.response_type == ResponseType.ANSWER
    assert final.finish_reason == "incomplete"
    assert final.tool_calls is None


def test_stream_closes_zero_argument_tool_and_announces_it():
    events = [
        {
            "type": "content_block_start",
            "index": 3,
            "content_block": {
                "type": "tool_use",
                "id": "t",
                "name": "search",
                "input": {},
            },
        },
        {"type": "content_block_stop", "index": 3},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    responses = list(process_stream(body))
    assert any(event.response_type == ResponseType.TOOL_CALL for event in responses)
    final = next(
        event
        for event in reversed(responses)
        if event.done and event.response_type == ResponseType.ANSWER
    )
    assert final.tool_calls[0].function.arguments == "{}"


def test_stream_empty_json_delta_still_announces_the_initial_tool_input():
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "t",
                "name": "search",
                "input": {"query": "rag"},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": ""},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]
    body = "".join(
        f"data: {json.dumps(event, separators=(',', ':'))}\n\n" for event in events
    )

    responses = list(process_stream(body))
    final = next(
        event
        for event in reversed(responses)
        if event.done and event.response_type == ResponseType.ANSWER
    )

    assert any(event.response_type == ResponseType.TOOL_CALL for event in responses)
    assert json.loads(final.tool_calls[0].function.arguments) == {"query": "rag"}


def test_stream_empty_thinking_start_does_not_create_replay_metadata():
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    body = "".join(
        f"data: {json.dumps(event, separators=(',', ':'))}\n\n" for event in events
    )

    responses = list(process_stream(body))
    final = next(
        event
        for event in reversed(responses)
        if event.done and event.response_type == ResponseType.ANSWER
    )

    assert final.data is None


def test_stream_surfaces_provider_and_decode_errors():
    provider_error = list(
        process_stream('data: {"type":"error","error":{"message":"bad key"}}\n\n')
    )
    assert provider_error[-1].response_type == ResponseType.ERROR
    assert "API stream error: bad key" in provider_error[-1].content

    decode_error = list(process_stream("data: not-json\n\n"))
    assert decode_error[-1].response_type == ResponseType.ERROR
    assert "decode SSE response:" in decode_error[-1].content


@pytest.mark.parametrize(
    "event",
    [
        {"type": 42},
        {"type": "unknown_event", "delta": "not-an-object"},
        {"type": "unknown_event", "content_block": {"type": "text", "text": 42}},
        {"type": "unknown_event", "message": "not-an-object"},
        {"type": "error", "error": {"message": 42}},
        {"type": "content_block_delta", "index": 1 << 63},
        {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 1 << 63}},
        },
        {"type": "message_delta", "usage": {"output_tokens": -(1 << 63) - 1}},
    ],
)
def test_stream_rejects_malformed_typed_fields_before_ignoring_event(event):
    body = f"data: {json.dumps(event)}\n\n"

    responses = list(process_stream(body))

    assert responses[-1].response_type == ResponseType.ERROR
    assert "decode SSE response:" in responses[-1].content


def test_nonstream_usage_rejects_counts_outside_go_integer_range():
    with pytest.raises(ValueError, match="Go's 64-bit integer range"):
        parse_response({"usage": {"input_tokens": 1 << 63}})


def test_stream_null_content_index_matches_go_zero_value():
    body = (
        'data: {"type":"content_block_delta","index":null,'
        '"delta":{"type":"text_delta","text":"answer"}}\n\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
        'data: {"type":"message_stop"}\n\n'
    )

    responses = list(process_stream(body))

    assert any(
        event.response_type == ResponseType.ANSWER and event.content == "answer"
        for event in responses
    )


def test_collect_stream_returns_chat_response_and_forwards_diagnostics():
    packets = []
    usage_log = []
    body = (
        b'data: {"type":"message_start","message":{"usage":{"input_tokens":4}}}\n\n'
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"why"}}\n\n'
        b'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"answer"}}\n\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n'
        b'data: {"type":"message_stop"}\n\n'
    )

    response = collect_stream(body, model="claude")
    list(process_stream(body, on_packet=packets.append, on_usage=usage_log.append))

    assert response.content == "answer"
    assert response.reasoning_content == "why"
    assert response.finish_reason == "end_turn"
    assert response.usage.prompt_tokens == 4
    assert response.usage.completion_tokens == 2
    assert packets[0].startswith(b'{"type":"message_start"')
    assert usage_log[-1].total_tokens == 6


def test_collect_stream_stops_emitting_when_cancelled():
    body = (
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"should not emit"}}\n\n'
        b'data: {"type":"message_stop"}\n\n'
    )

    response = collect_stream(body, is_cancelled=lambda: True)

    assert response.content == ""


@pytest.mark.parametrize(
    ("reason", "tool_count", "incomplete", "expected"),
    [
        ("", 0, False, "incomplete"),
        ("max_tokens", 0, False, "length"),
        ("model_context_window_exceeded", 0, False, "length"),
        ("tool_use", 1, False, "tool_calls"),
        ("end_turn", 1, False, "tool_calls"),
        ("refusal", 0, False, "content_filter"),
        ("end_turn", 0, True, "incomplete"),
        ("custom", 0, False, "custom"),
    ],
)
def test_map_stop_reason(reason, tool_count, incomplete, expected):
    assert map_stop_reason(reason, tool_count, incomplete) == expected
