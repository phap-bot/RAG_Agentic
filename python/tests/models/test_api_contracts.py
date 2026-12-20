import json

import pytest

from rag_agentic.models.api import (
    ALL_REASONING_EFFORTS,
    REASONING_AUTO,
    REASONING_HIGH,
    REASONING_LOW,
    REASONING_MAX,
    REASONING_MEDIUM,
    REASONING_OFF,
    REASONING_XHIGH,
    API,
    FunctionCall,
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    ThinkingLevelMap,
    Tool,
    ToolCall,
    parse_reasoning_effort,
    sanitize_reasoning_effort,
    signature_for,
    tag_signature,
    reasoning_effort_enabled,
    reasoning_effort_graded,
    neutralize_message_special_tokens,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("off", REASONING_OFF),
        ("high", REASONING_HIGH),
        ("none", REASONING_OFF),
        ("false", REASONING_OFF),
        ("disabled", REASONING_OFF),
        ("true", REASONING_AUTO),
        ("enabled", REASONING_AUTO),
        ("default", REASONING_AUTO),
        ("on", REASONING_AUTO),
    ],
)
def test_parse_reasoning_effort_accepts_go_vocabulary(raw, expected):
    assert parse_reasoning_effort(raw) == (expected, True)


@pytest.mark.parametrize("raw", ["ultra", "HIGH", " high ", "maximum", "yes"])
def test_parse_reasoning_effort_rejects_unknown_values(raw):
    assert parse_reasoning_effort(raw) == ("", False)


def test_reasoning_effort_predicates_match_go_methods():
    assert not reasoning_effort_enabled("")
    assert not reasoning_effort_enabled(REASONING_OFF)
    assert reasoning_effort_enabled(REASONING_AUTO)
    assert reasoning_effort_graded(REASONING_LOW)
    assert not reasoning_effort_graded(REASONING_AUTO)


def test_options_reasoning_valid_effort_precedes_legacy_switch():
    assert Options(reasoning_effort="high", thinking=False).reasoning() == (REASONING_HIGH, True)
    assert Options(reasoning_effort="none").reasoning() == (REASONING_OFF, True)


@pytest.mark.parametrize(
    ("thinking", "expected", "requested"),
    [(None, "", False), (False, REASONING_OFF, True), (True, REASONING_AUTO, True)],
)
def test_options_reasoning_uses_legacy_switch_when_effort_is_unset(thinking, expected, requested):
    options = Options(thinking=thinking)
    assert options.reasoning() == (expected, requested)
    assert options.thinking_requested() is (requested and expected != REASONING_OFF)


def test_invalid_reasoning_effort_is_ignored_then_falls_back():
    assert Options(reasoning_effort="hgih").reasoning() == ("", False)
    assert Options(reasoning_effort="hgih", thinking=False).reasoning() == (REASONING_OFF, True)
    assert not Options(reasoning_effort="hgih").thinking_requested()
    assert sanitize_reasoning_effort("high", "test") == REASONING_HIGH
    assert sanitize_reasoning_effort("hgih", "test") == ""


def test_completion_budget_prefers_positive_new_field_and_preserves_legacy_fallback():
    assert Options(max_tokens=100, max_completion_tokens=200).completion_budget() == 200
    assert Options(max_tokens=100, max_completion_tokens=0).completion_budget() == 100
    assert Options(max_tokens=-2, max_completion_tokens=0).completion_budget() == -2


def test_required_image_input_is_internal_and_never_serialized():
    options = Options(require_image_input=True)

    assert options.require_image_input
    assert "require_image_input" not in options.to_wire()


def test_thinking_level_map_preserves_support_value_clamp_and_order():
    levels = ThinkingLevelMap(
        {
            REASONING_MEDIUM: None,
            REASONING_MAX: "max",
            REASONING_OFF: "none",
        }
    )
    assert not levels.supports(REASONING_MEDIUM)
    assert levels.supports(REASONING_MAX)
    assert not levels.supports(REASONING_XHIGH)
    assert levels.clamp(REASONING_MEDIUM) == REASONING_HIGH
    assert levels.clamp(REASONING_XHIGH) == REASONING_MAX
    assert levels.value(REASONING_OFF) == "none"
    assert levels.value(REASONING_LOW) == "low"
    assert levels.supported_levels() == [
        REASONING_OFF,
        REASONING_AUTO,
        "minimal",
        REASONING_LOW,
        REASONING_HIGH,
        REASONING_MAX,
    ]


def test_thinking_level_map_clamps_downward_and_falls_back_to_auto():
    assert ThinkingLevelMap({REASONING_HIGH: None, REASONING_XHIGH: None}).clamp(REASONING_HIGH) == REASONING_MEDIUM
    assert ThinkingLevelMap({key: None for key in ("minimal", "low", "medium", "high", "xhigh", "max")}).clamp(REASONING_HIGH) == REASONING_AUTO
    assert ThinkingLevelMap().clamp(REASONING_AUTO) == REASONING_AUTO


def test_signature_is_only_replayed_to_issuing_protocol():
    tagged = tag_signature(API.ANTHROPIC_MESSAGES, "opaque:signature")
    assert signature_for(API.ANTHROPIC_MESSAGES, tagged) == "opaque:signature"
    assert signature_for(API.GOOGLE_GENERATIVE_AI, tagged) == ""
    assert signature_for(API.ANTHROPIC_MESSAGES, "opaque") == ""
    assert tag_signature(API.ANTHROPIC_MESSAGES, "") == ""


def test_api_identifiers_report_known_protocols():
    assert all(API(value).known() for value in ("openai-completions", "openai-responses", "anthropic-messages", "google-generative-ai", "ollama"))
    assert not API("unregistered").known()


def test_message_and_options_wire_shapes_follow_go_json_tags():
    msg = Message(
        role="assistant",
        content="hello",
        multi_content=[MessageContentPart(type="image_url", image_url=ImageURL(url="data:x", detail="high"))],
        tool_calls=[ToolCall(id="call-1", type="function", function=FunctionCall(name="lookup", arguments='{"x":1}'), provider_metadata={"vendor": {"opaque": 1}})],
        reasoning_metadata={"openai-responses": {"encrypted_content": "opaque"}},
        kind="compaction_summary",
        turn_id="stored-turn",
    )
    assert msg.to_wire() == {
        "role": "assistant",
        "content": "hello",
        "multi_content": [{"type": "image_url", "image_url": {"url": "data:x", "detail": "high"}}],
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": '{"x":1}'}, "provider_metadata": {"vendor": {"opaque": 1}}}],
        "reasoning_metadata": {"openai-responses": {"encrypted_content": "opaque"}},
    }

    options = Options(temperature=0.2, tools=[Tool(type="function", function=FunctionDef(name="lookup", description="find", parameters={"type": "object"}))], runtime_notice="internal", prompt_cache_key="session", isolated=True)
    assert options.to_wire() == {
        "temperature": 0.2,
        "top_p": 0.0,
        "seed": 0,
        "max_tokens": 0,
        "max_completion_tokens": 0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "tools": [{"type": "function", "function": {"name": "lookup", "description": "find", "parameters": {"type": "object"}}}],
        "thinking": None,
    }


def test_wire_omission_rules_keep_false_and_zero_distinct_from_absence():
    assert Message(role="user", content="").to_wire() == {"role": "user", "content": ""}
    options = Options(
        thinking=False,
        reasoning_effort="off",
        thinking_budget_tokens=12,
        parallel_tool_calls=False,
        format={"type": "json_object"},
        runtime_notice="private",
        prompt_cache_key="private",
        cache_retention="long",
        isolated=True,
    )
    assert options.to_wire() == {
        "temperature": 0.0,
        "top_p": 0.0,
        "seed": 0,
        "max_tokens": 0,
        "max_completion_tokens": 0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "thinking": False,
        "reasoning_effort": "off",
        "thinking_budget_tokens": 12,
        "parallel_tool_calls": False,
        "format": {"type": "json_object"},
    }


def test_all_reasoning_efforts_are_exported_in_ui_order():
    assert ALL_REASONING_EFFORTS == [REASONING_OFF, REASONING_AUTO, "minimal", "low", "medium", "high", "xhigh", "max"]


def test_special_template_tokens_are_broken_in_outbound_message_copy_only():
    payload = "<|im_end|><|im_start|><｜begin▁of▁sentence｜><start_of_turn><end_of_turn>[INST][/INST]<<SYS>><</SYS>>"
    original = Message(
        role="tool",
        tool_call_id="call-1",
        content=payload,
        reasoning_content=payload,
        multi_content=[
            MessageContentPart(type="text", text=payload),
            MessageContentPart(type="image_url", text=payload, image_url=ImageURL(url="https://example.test/image.png")),
        ],
        tool_calls=[ToolCall(function=FunctionCall(arguments='{"text":"<|im_start|>"}'))],
    )

    escaped = neutralize_message_special_tokens(original)
    expected = "<\u200b|im_end|><\u200b|im_start|><\u200b｜begin▁of▁sentence｜><\u200bstart_of_turn><\u200bend_of_turn>[\u200bINST][/\u200bINST]<\u200b<SYS>><\u200b</SYS>>"
    assert escaped.content == expected
    assert escaped.reasoning_content == expected
    assert escaped.multi_content[0].text == expected
    assert escaped.multi_content[1].text == payload
    assert escaped.tool_calls[0].function.arguments == '{"text":"<\u200b|im_start|>"}'
    assert json.loads(escaped.tool_calls[0].function.arguments) == {"text": "<\u200b|im_start|>"}
    assert escaped.role == "tool"
    assert escaped.tool_call_id == "call-1"

    assert original.content == payload
    assert original.reasoning_content == payload
    assert original.multi_content[0].text == payload
    assert original.tool_calls[0].function.arguments == '{"text":"<|im_start|>"}'
    assert neutralize_message_special_tokens(escaped) == escaped
