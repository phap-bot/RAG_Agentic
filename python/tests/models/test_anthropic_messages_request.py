import base64
import pytest
from rag_agentic.models.api import (
    CACHE_RETENTION_LONG,
    CACHE_RETENTION_NONE,
    FunctionCall,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    REASONING_HIGH,
    REASONING_OFF,
    ThinkingLevelMap,
    Tool,
    FunctionDef,
    ToolCall,
)
from rag_agentic.models.protocols.anthropic_messages import (
    AnthropicMessagesSettings,
    beta_header,
    build_request_body,
    output_limit,
)


def test_output_limit_matches_request_including_thinking_budget():
    options = Options(max_tokens=2000, reasoning_effort=REASONING_HIGH)
    settings = AnthropicMessagesSettings()
    assert output_limit(options, settings) == 18384
    assert (
        build_request_body([], options, model="claude", settings=settings)["max_tokens"]
        == 18384
    )
    assert output_limit(Options(max_tokens=2000), settings) == 2000
    assert output_limit(None, settings) == settings.default_max_tokens


def test_budget_thinking_tool_messages_and_cache_breakpoints():
    settings = AnthropicMessagesSettings()
    options = Options(
        max_tokens=2000,
        temperature=0.3,
        reasoning_effort=REASONING_HIGH,
        cache_retention=CACHE_RETENTION_LONG,
        tools=[
            Tool(
                type="function",
                function=FunctionDef(
                    name="search", description="d", parameters={"type": "object"}
                ),
            )
        ],
    )
    messages = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="Hi"),
        Message(
            role="assistant",
            reasoning_content="let me think",
            reasoning_signature="anthropic-messages:sig1",
            tool_calls=[
                ToolCall(
                    id="toolu_1",
                    function=FunctionCall(name="search", arguments='{"q":"x"}'),
                )
            ],
        ),
        Message(role="tool", tool_call_id="toolu_1", content="result"),
    ]

    body = build_request_body(
        messages, options, model="claude-sonnet-4-5", stream=True, settings=settings
    )

    assert body["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert body["max_tokens"] == 18384
    assert "temperature" not in body
    assert body["stream"] is True
    assert body["system"][0]["text"] == "You are helpful."
    assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "let me think",
        "signature": "sig1",
    }
    assert body["messages"][1]["content"][1]["type"] == "tool_use"
    result = body["messages"][2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_1"
    assert result["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["tools"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["tool_choice"] == {"type": "auto"}


def test_adaptive_thinking_off_and_effort_mapping():
    settings = AnthropicMessagesSettings(
        thinking_mode="adaptive",
        supports_effort=True,
        thinking_off_type="between_tools",
        thinking_levels=ThinkingLevelMap({"xhigh": "max"}),
    )
    body = build_request_body(
        [Message(role="user", content="Hi")],
        Options(reasoning_effort="xhigh"),
        model="claude-opus",
        settings=settings,
    )
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "max"}

    off = build_request_body(
        [Message(role="user", content="Hi")],
        Options(reasoning_effort=REASONING_OFF),
        model="claude-opus",
        settings=settings,
    )
    assert off["thinking"] == {"type": "between_tools"}
    assert "output_config" not in off


def test_messages_images_tool_results_runtime_notice_and_cache_disabled():
    raw = b"\x89PNG\r\n\x1a\nimage-bytes"
    settings = AnthropicMessagesSettings(supports_cache_control=False)
    messages = [
        Message(
            role="system", multi_content=[MessageContentPart(type="text", text=" sys ")]
        ),
        Message(
            role="user",
            multi_content=[
                MessageContentPart(type="text", text=" question "),
                MessageContentPart(
                    type="image_url", image_url=ImageURL(url="resource://image/1")
                ),
            ],
        ),
        Message(role="tool", tool_call_id="one", content="first"),
        Message(role="tool", tool_call_id="two", content="second"),
    ]
    body = build_request_body(
        messages,
        Options(cache_retention=CACHE_RETENTION_NONE, runtime_notice="transient"),
        model="claude",
        settings=settings,
        storage_reader=lambda _url: raw,
    )
    assert body["system"] == "sys"
    assert body["messages"][0]["content"][0]["text"] == "question"
    image = body["messages"][0]["content"][1]["source"]
    assert image == {
        "type": "base64",
        "media_type": "image/png",
        "data": base64.b64encode(raw).decode(),
    }
    assert [item["tool_use_id"] for item in body["messages"][1]["content"]] == [
        "one",
        "two",
    ]
    assert body["messages"][-1] == {"role": "user", "content": "transient"}
    assert "tools" not in body


def test_extra_body_is_not_allowed_to_override_explicit_fields():
    settings = AnthropicMessagesSettings(
        extra_body={"model": "wrong", "temperature": 0.7, "metadata": {"x": 1}}
    )
    body = build_request_body(
        [Message(role="user", content="Hi")],
        Options(isolated=True, temperature=0.2),
        model="right",
        settings=settings,
    )
    assert body["model"] == "right"
    assert body["temperature"] == 0.0
    assert body["metadata"] == {"x": 1}


def test_beta_header_deduplicates_catalog_and_request_values():
    options = Options(
        reasoning_effort=REASONING_HIGH, tools=[Tool(function=FunctionDef(name="x"))]
    )
    settings = AnthropicMessagesSettings(
        beta_headers=["base,dup", "dup"], interleaved_thinking_beta="think"
    )
    value = beta_header(settings, {"type": "enabled"}, options, "dup,user")
    assert value == "base,dup,think,user"


def test_tool_input_preserves_valid_json_and_rejects_invalid_schema():
    message = Message(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="call", function=FunctionCall(name="array_tool", arguments="[1,2]")
            )
        ],
    )
    body = build_request_body(
        [message],
        None,
        model="claude",
        settings=AnthropicMessagesSettings(supports_cache_control=False),
    )
    assert body["messages"][0]["content"][0]["input"] == [1, 2]

    with pytest.raises(ValueError, match="marshal tool schema"):
        build_request_body(
            [Message(role="user", content="hi")],
            Options(
                tools=[Tool(function=FunctionDef(name="broken", parameters=b"{bad"))]
            ),
            model="claude",
        )
