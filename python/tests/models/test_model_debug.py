import pytest

from rag_agentic.models.model_debug import (
    ModelDebugOptions,
    ModelDebugOptionsError,
    build_model_debug_preview,
    consume_model_debug_chat_stream,
    parse_model_debug_options,
    redact_debug_config,
)
from rag_agentic.models.provider_secrets import (
    ProviderSecretDefinition,
    ProviderSecretRegistry,
)
from rag_agentic.models.api import FunctionCall, LLMToolCall, TokenUsage
from rag_agentic.models.stream import ResponseType, StreamResponse


def test_parse_preserves_explicit_false_zero_and_limits():
    options = parse_model_debug_options(
        '{"thinking":false,"temperature":0,"top_p":1,"max_tokens":256}'
    )

    assert options.thinking is False
    assert options.temperature == 0.0
    assert options.top_p == 1.0
    assert options.max_tokens == 256


def test_parse_defaults_and_null_pointer_fields():
    assert parse_model_debug_options("  \n ") == parse_model_debug_options("{}")
    options = parse_model_debug_options(
        '{"temperature":null,"top_p":null,"max_tokens":null,"thinking":null}'
    )
    assert options.temperature is None
    assert options.top_p is None
    assert options.max_tokens is None
    assert options.thinking is None


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ('{"max_tokens":0}', "max_tokens must be between 1 and 8192"),
        ('{"max_tokens":8193}', "max_tokens must be between 1 and 8192"),
        ('{"temperature":-0.01}', "temperature must be between 0 and 2"),
        ('{"temperature":2.01}', "temperature must be between 0 and 2"),
        ('{"top_p":0}', "top_p must be greater than 0 and at most 1"),
        ('{"top_p":1.01}', "top_p must be greater than 0 and at most 1"),
        ('{"reasoning_effort":"ultra"}', "reasoning_effort must be one of"),
    ],
)
def test_parse_rejects_values_outside_go_limits(raw, message):
    with pytest.raises(ModelDebugOptionsError, match=message):
        parse_model_debug_options(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '"options"',
        '{"thinking":0}',
        '{"similarity":"false"}',
        '{"temperature":"0"}',
        '{"temperature":1e10000}',
        '{"max_tokens":1.0}',
        '{"max_tokens":9223372036854775808}',
        '{"temperature":NaN}',
        "{",
    ],
)
def test_parse_rejects_wrong_json_shapes_and_types(raw):
    with pytest.raises(ModelDebugOptionsError):
        parse_model_debug_options(raw)


def test_parse_uses_go_case_insensitive_field_matching_and_ignores_unknowns():
    options = parse_model_debug_options(
        '{"Thinking":false,"SIMILARITY":true,"future_option":42}'
    )

    assert options.thinking is False
    assert options.similarity is True


def test_redact_debug_config_masks_declared_and_heuristic_secrets():
    registry = ProviderSecretRegistry(
        [ProviderSecretDefinition("example", frozenset({"signing_material"}))]
    )

    assert redact_debug_config(
        {
            "thinking_control": "enable_thinking",
            "signing_material": "private",
            "access_token": "private-too",
        },
        registry=registry,
    ) == {
        "thinking_control": "enable_thinking",
        "signing_material": "[REDACTED]",
        "access_token": "[REDACTED]",
    }
    assert redact_debug_config({}) is None


def test_model_debug_preview_omits_empty_fields_and_redacts_config():
    preview = build_model_debug_preview(
        {
            "id": "model-1",
            "name": "chat-model",
            "type": "KnowledgeQA",
            "source": "remote",
            "is_builtin": False,
            "parameters": {
                "provider": "example",
                "extra_config": {
                    "signing_material": "secret-value",
                    "region": "ap-guangzhou",
                },
                "custom_headers": {"X-Debug": "private-value"},
            },
        },
        "hello",
        [],
        ModelDebugOptions(temperature=0, thinking=False),
        "input.png",
        12,
        registry=ProviderSecretRegistry(
            [ProviderSecretDefinition("example", frozenset({"signing_material"}))]
        ),
    )

    assert preview == {
        "model_id": "model-1",
        "model_name": "chat-model",
        "model_type": "KnowledgeQA",
        "source": "remote",
        "provider": "example",
        "input": "hello",
        "options": {"temperature": 0, "thinking": False},
        "file": {"name": "input.png", "size": 12},
        "model_extra_config": {
            "signing_material": "[REDACTED]",
            "region": "ap-guangzhou",
        },
        "custom_header_names": ["X-Debug"],
    }


def test_model_debug_preview_hides_builtin_integration_metadata_from_non_admin():
    preview = build_model_debug_preview(
        {
            "is_builtin": True,
            "parameters": {
                "provider": "volcengine",
                "extra_config": {"secret_key": "secret", "region": "cn-beijing"},
                "custom_headers": {"X-Internal": "value"},
            },
        },
        "",
        ["document"],
        ModelDebugOptions(),
        "",
        0,
    )
    assert "model_extra_config" not in preview
    assert "custom_header_names" not in preview
    assert preview["documents"] == ["document"]

    admin_preview = build_model_debug_preview(
        {"is_builtin": True, "parameters": {"extra_config": {"secret_key": "secret"}}},
        "",
        [],
        ModelDebugOptions(),
        "",
        0,
        system_admin=True,
    )
    assert admin_preview["model_extra_config"] == {"secret_key": "[REDACTED]"}


def test_consume_model_debug_chat_stream_aggregates_events_and_response_fields():
    usage = TokenUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7)
    call = LLMToolCall(
        id="call-1", type="function", function=FunctionCall("lookup", '{"q":"x"}')
    )
    response, error = consume_model_debug_chat_stream(
        [
            StreamResponse(response_type=ResponseType.THINKING, content="reason "),
            StreamResponse(
                response_type=ResponseType.THINKING, content="more", done=True
            ),
            StreamResponse(response_type=ResponseType.ANSWER, content="answer "),
            StreamResponse(response_type=ResponseType.TOOL_CALL, tool_calls=[call]),
            StreamResponse(
                response_type=ResponseType.ANSWER,
                content="done",
                finish_reason="stop",
                usage=usage,
            ),
        ]
    )

    assert error is None
    assert response.content == "answer done"
    assert response.reasoning_content == "reason more"
    assert response.finish_reason == "stop"
    assert response.tool_calls == (call,)
    assert response.usage is usage
    assert len(response.stream_events) == 5
    assert response.to_dict() == {
        "content": "answer done",
        "reasoning_content": "reason more",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q":"x"}'},
            }
        ],
        "finish_reason": "stop",
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
            "cache_reported": False,
        },
        "stream_events": list(response.stream_events),
    }


def test_consume_model_debug_chat_stream_returns_partial_result_on_error_event():
    response, error = consume_model_debug_chat_stream(
        [
            StreamResponse(response_type=ResponseType.THINKING, content="reason"),
            StreamResponse(response_type=ResponseType.ANSWER, content="partial"),
            StreamResponse(response_type=ResponseType.ERROR, content="provider failed"),
            StreamResponse(response_type=ResponseType.ANSWER, content="ignored"),
        ]
    )

    assert error == "provider failed"
    assert response.content == "partial"
    assert response.reasoning_content == "reason"
    assert len(response.stream_events) == 3
