import io
import json

from rag_agentic.models.api import FunctionDef, Options, Tool
from rag_agentic.models.protocols.openai_completions import ResponseSettings, process_stream
from rag_agentic.models.stream import FinishReasonIncomplete, ResponseType


def sse(*events, done=True):
    body = bytearray()
    for event in events:
        if isinstance(event, str):
            data = event
        else:
            data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        body.extend(f"data: {data}\n\n".encode("utf-8"))
    if done:
        body.extend(b"data: [DONE]\n\n")
    return io.BytesIO(bytes(body))


def test_stream_decodes_typed_text_reasoning_refusal_usage_and_terminal_events():
    events = list(
        process_stream(
            sse(
                {"choices": [{"delta": {"reasoning_content": "plan", "reasoning_details": [{"type": "reasoning.text", "text": "plan"}]}}]},
                {
                    "choices": [{"delta": {
                        "content": [
                            {"type": "thinking", "thinking": [{"type": "text", "text": "detail"}]},
                            {"type": "text", "text": "Hello"},
                        ],
                        "refusal": " blocked",
                    }}]
                },
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10, "prompt_tokens_details": {"cached_tokens": 3}}},
            ),
            model="m",
            settings=ResponseSettings(prompt_cache_accounting=True),
        )
    )
    assert [(event.response_type, event.content, event.done) for event in events] == [
        (ResponseType.THINKING, "plan", False),
        (ResponseType.THINKING, "detail", False),
        (ResponseType.THINKING, "", True),
        (ResponseType.ANSWER, "Hello blocked", False),
        (ResponseType.ANSWER, "", True),
        (ResponseType.ANSWER, "", True),
    ]
    assert events[-1].finish_reason == "stop"
    assert events[-1].usage.prompt_tokens == 8
    assert events[-1].usage.cache_read_tokens == 3
    assert events[-1].usage.cache_status == "hit"
    assert events[-1].data == {
        "reasoning_metadata": {
            "reasoning_details": [{"type": "reasoning.text", "text": "plan"}]
        }
    }


def test_stream_accumulates_indexed_tool_fragments_and_provider_metadata():
    events = list(
        process_stream(
            sse(
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": {"name": "look"}, "extra_content": {"signature": "sig"}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "up", "arguments": "{\"q\":"}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"x\"}"}}]}, "finish_reason": "tool_calls"}]},
            ),
            model="m",
            settings=ResponseSettings(tool_call_extra_fields=("extra_content",)),
        )
    )
    notices = [event for event in events if event.response_type == ResponseType.TOOL_CALL]
    assert len(notices) == 1
    assert notices[0].data == {"tool_name": "lookup", "tool_call_id": "c0"}
    terminal = events[-1]
    assert terminal.tool_calls[0].function.name == "lookup"
    assert terminal.tool_calls[0].function.arguments == '{"q":"x"}'
    assert terminal.tool_calls[0].provider_metadata == {"extra_content": {"signature": "sig"}}


def test_indexless_parallel_calls_are_numbered_by_new_ids():
    events = list(
        process_stream(
            sse(
                {"choices": [{"delta": {"tool_calls": [{"id": "a", "function": {"name": "alpha", "arguments": "{}"}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"id": "b", "function": {"name": "beta", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]},
            )
        )
    )
    calls = events[-1].tool_calls
    assert [call.id for call in calls] == ["a", "b"]
    assert [call.function.name for call in calls] == ["alpha", "beta"]


def test_two_indexless_tool_calls_in_one_chunk_stay_separate():
    events = list(
        process_stream(
            sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "id": "a",
                                        "type": "function",
                                        "function": {
                                            "name": "weather",
                                            "arguments": "{}",
                                        },
                                    },
                                    {
                                        "id": "b",
                                        "type": "function",
                                        "function": {"name": "time", "arguments": "{}"},
                                    },
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )
        )
    )

    calls = events[-1].tool_calls
    assert [call.id for call in calls] == ["a", "b"]
    assert [call.function.name for call in calls] == ["weather", "time"]


def test_indexless_tool_fragments_continue_when_id_is_missing_or_repeated():
    events = list(
        process_stream(
            sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "id": "a",
                                        "type": "function",
                                        "function": {
                                            "name": "weather",
                                            "arguments": "",
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"function": {"arguments": '{"city":'}}
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "id": "a",
                                        "function": {"arguments": '"Paris"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            )
        )
    )

    calls = events[-1].tool_calls
    assert len(calls) == 1
    assert calls[0].function.name == "weather"
    assert calls[0].function.arguments == '{"city":"Paris"}'


def test_stream_recovers_dsml_calls_and_does_not_leak_protocol_markup():
    block = (
        '<｜DSML｜function_calls><｜DSML｜invoke name="search">'
        '<｜DSML｜parameter name="query" string="true">hello'
        '</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>'
    )
    opts = Options(tools=[Tool(type="function", function=FunctionDef(name="search"))])
    events = list(
        process_stream(
            sse(
                {"choices": [{"delta": {"content": "Searching.\n" + block}, "finish_reason": "stop"}]},
            ),
            model="m",
            options=opts,
        )
    )
    answer = "".join(event.content for event in events if event.response_type == ResponseType.ANSWER)
    assert "DSML" not in answer
    assert "Searching." in answer
    assert events[-1].tool_calls[0].function.name == "search"
    assert events[-1].tool_calls[0].function.arguments == '{"query":"hello"}'
    assert events[-1].finish_reason == "tool_calls"


def test_stream_errors_on_bad_packets_or_provider_error_and_marks_unfinished_eof():
    malformed = list(process_stream(sse('{broken', done=True)))
    assert malformed[-1].response_type == ResponseType.ERROR
    assert "decode stream chunk" in malformed[-1].content
    assert malformed[-1].finish_reason == FinishReasonIncomplete

    provider_error = list(process_stream(sse({"error": {"message": "rate limited"}})))
    assert provider_error[-1].response_type == ResponseType.ERROR
    assert provider_error[-1].content == "API stream error: rate limited"

    malformed_tool = list(
        process_stream(
            sse({"choices": [{"delta": {"tool_calls": [{"function": {"name": 42}}]}}]})
        )
    )
    assert malformed_tool[-1].response_type == ResponseType.ERROR
    assert "decode tool call 0" in malformed_tool[-1].content

    unfinished = list(process_stream(sse({"choices": [{"delta": {"content": "partial"}}]}, done=False)))
    assert unfinished[-1].finish_reason == FinishReasonIncomplete


def test_stream_rejects_integer_fields_outside_go_range():
    for chunk in (
        {"choices": [{"index": 1 << 63, "delta": {}}]},
        {"choices": [], "usage": {"prompt_tokens": 1 << 63}},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": -(1 << 63) - 1, "function": {}}
                        ]
                    }
                }
            ]
        },
    ):
        events = list(process_stream(sse(chunk)))
        assert events[-1].response_type == ResponseType.ERROR
        assert "64-bit range" in events[-1].content
