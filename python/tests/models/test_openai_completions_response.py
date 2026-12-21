import json

import pytest

from rag_agentic.models.protocols.openai_completions import ResponseSettings, parse_response


def test_parse_response_maps_answer_reasoning_refusal_metadata_and_native_tools():
    raw = {
        "choices": [{
            "message": {
                "content": "<think>plan</think>final",
                "refusal": " blocked",
                "reasoning": "provider reasoning",
                "reasoning_details": [{"type": "reasoning.text", "text": "opaque"}],
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"},
                    "extra_content": {"signature": "sig"},
                    "ignored": "field",
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
    }
    result = parse_response(
        json.dumps(raw),
        settings=ResponseSettings(
            reasoning_fields=("reasoning", "reasoning_content"),
            tool_call_extra_fields=("extra_content",),
            prompt_cache_accounting=True,
        ),
    )

    assert result.content == "final blocked"
    assert result.reasoning_content == "provider reasoning"
    assert result.reasoning_metadata == {"reasoning_details": [{"type": "reasoning.text", "text": "opaque"}]}
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0].id == "call-1"
    assert result.tool_calls[0].function.name == "lookup"
    assert result.tool_calls[0].function.arguments == '{"q":"x"}'
    assert result.tool_calls[0].provider_metadata == {"extra_content": {"signature": "sig"}}
    assert result.usage.prompt_tokens == 8
    assert result.usage.total_tokens == 11
    assert result.usage.cache_status == "unreported"


@pytest.mark.parametrize(
    ("usage", "accounting", "expected"),
    [
        ({"prompt_tokens": 100, "completion_tokens": 8}, True, (0, 0, 0, "unreported")),
        ({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 25, "cache_write_tokens": 5}}, True, (25, 5, 75, "hit")),
        ({"prompt_tokens": 100, "cache_read_input_tokens": 12, "cache_creation_input_tokens": 8}, True, (12, 8, 88, "hit")),
        ({"prompt_tokens": 100, "cached_tokens": -4}, True, (0, 0, 104, "miss")),
        ({"prompt_tokens": 100, "prompt_cache_hit_tokens": 7, "prompt_cache_miss_tokens": 93, "cached_tokens": 90}, True, (7, 0, 93, "hit")),
        (None, False, (0, 0, 0, "unsupported")),
    ],
)
def test_usage_normalizes_vendor_cache_shapes_with_go_precedence(usage, accounting, expected):
    raw = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": usage}
    result = parse_response(json.dumps(raw), settings=ResponseSettings(prompt_cache_accounting=accounting))
    assert (
        result.usage.cache_read_tokens,
        result.usage.cache_write_tokens,
        result.usage.cache_miss_tokens,
        result.usage.cache_status,
    ) == expected
    if result.usage.total_tokens == 0:
        assert result.usage.total_tokens == result.usage.prompt_tokens + result.usage.completion_tokens


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not-json", "decode response"),
        ('{"error":{"message":"bad key"},"choices":[]}', "API error: bad key"),
        ('{"choices":[]}', "no response from API"),
        ('{"choices":[{"message":{"tool_calls":[42]}}]}', "decode tool call 0"),
    ],
)
def test_parse_response_surfaces_invalid_envelopes_and_tool_calls(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_response(raw)


def test_parse_response_uses_first_choice_and_inline_reasoning_fallback():
    result = parse_response(
        '{"choices":[{"message":{"content":"<think>hidden</think> visible"},"finish_reason":"stop"},'
        '{"message":{"content":"ignored"}}]}'
    )
    assert result.content == "visible"
    assert result.reasoning_content == "hidden"
    assert result.finish_reason == "stop"


def test_parse_response_rejects_non_object_envelopes_and_incompatible_wire_types():
    for raw in (
        "[]",
        '{"choices":[{"message":{"content":42}}]}',
        '{"choices":[{"message":{"refusal":42}}]}',
        '{"choices":[{"message":{"reasoning_content":42,"reasoning":"valid"}}]}',
        '{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens_details":42}}',
    ):
        with pytest.raises(ValueError):
            parse_response(raw)


@pytest.mark.parametrize(
    "raw",
    [
        '{"choices":""}',
        '{"choices":{}}',
        '{"choices":[[]]}',
        '{"choices":[{"message":[]}]}',
    ],
)
def test_parse_response_rejects_falsy_values_with_incompatible_go_wire_types(raw):
    with pytest.raises(ValueError, match="must be an array|must be an object"):
        parse_response(raw)


def test_parse_response_treats_null_choices_as_missing_like_go():
    with pytest.raises(ValueError, match="no response from API"):
        parse_response('{"choices":null}')
