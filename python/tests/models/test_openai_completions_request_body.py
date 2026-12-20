import pytest

from rag_agentic.models.api import (
    apply_cache_control_breakpoints,
    clamp_prompt_cache_key,
    merge_extra_body,
    FunctionDef,
    Message,
    Options,
    Tool,
)
from rag_agentic.models.protocols.openai_completions import (
    THINKING_FORMAT_OPENAI,
    RequestSettings,
    ThinkingSettings,
    MessageSettings,
    build_request_body,
)


def build(messages=(), options=None, *, settings=None, stream=False, **kwargs):
    return build_request_body(
        messages,
        options,
        model="model-x",
        settings=settings or RequestSettings(),
        stream=stream,
        **kwargs,
    )


def test_stream_and_store_capabilities_control_top_level_fields():
    body = build(
        [Message(role="user", content="hello")],
        settings=RequestSettings(supports_store=True, supports_usage_in_streaming=True),
        stream=True,
    )
    assert body == {
        "model": "model-x",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
    }


def test_required_image_input_rejects_protocol_that_flattens_multimodal_content():
    with pytest.raises(ValueError, match="cannot receive required images"):
        build(
            [Message(role="user", content="question")],
            Options(require_image_input=True),
            message_settings=MessageSettings(supports_multi_content=False),
        )


def test_sampling_uses_only_positive_user_values_and_supported_seed():
    body = build(
        [Message(role="user", content="hello")],
        Options(temperature=0.7, top_p=0.9, frequency_penalty=0.2, presence_penalty=0.1, seed=42),
        settings=RequestSettings(supports_seed=True),
    )
    assert {key: body[key] for key in ("temperature", "top_p", "frequency_penalty", "presence_penalty", "seed")} == {
        "temperature": 0.7,
        "top_p": 0.9,
        "frequency_penalty": 0.2,
        "presence_penalty": 0.1,
        "seed": 42,
    }


def test_fixed_temperature_returns_before_other_sampling_fields():
    body = build(
        [Message(role="user", content="hello")],
        Options(temperature=0.2, top_p=0.9, frequency_penalty=0.5, presence_penalty=0.4, seed=9),
        settings=RequestSettings(fixed_temperature=1.0, supports_seed=True),
    )
    assert "temperature" in body and body["temperature"] == 1.0
    assert not {"top_p", "frequency_penalty", "presence_penalty", "seed"}.intersection(body)


def test_unsupported_sampling_drops_all_sampling_and_isolated_still_does_not_force_temperature():
    body = build(
        [Message(role="user", content="hello")],
        Options(isolated=True, temperature=0.3, top_p=0.8, seed=10),
        settings=RequestSettings(supports_temperature=False, supports_seed=True),
    )
    assert not {"temperature", "top_p", "seed"}.intersection(body)


def test_isolated_sampling_forces_zero_and_overrides_fixed_temperature():
    body = build(
        [Message(role="user", content="hello")],
        Options(isolated=True, top_p=0.8),
        settings=RequestSettings(fixed_temperature=1.0),
    )
    assert body["temperature"] == 0.0
    assert body["top_p"] == 0.8


def test_completion_budget_aliases_use_configured_field_and_remain_mutually_exclusive():
    body = build(
        [Message(role="user", content="hello")],
        Options(max_tokens=100, max_completion_tokens=200),
    )
    assert body["max_completion_tokens"] == 200
    assert "max_tokens" not in body

    legacy = build(
        [Message(role="user", content="hello")],
        Options(max_tokens=100),
        settings=RequestSettings(max_tokens_field="max_tokens"),
    )
    assert legacy["max_tokens"] == 100
    assert "max_completion_tokens" not in legacy


def test_extra_body_budget_conflicts_follow_configured_field_even_without_options():
    body = build(
        [Message(role="user", content="hello")],
        settings=RequestSettings(extra_body={"max_tokens": 900, "max_completion_tokens": 800}),
    )
    assert body["max_completion_tokens"] == 800
    assert "max_tokens" not in body


def test_tools_preserve_schema_and_optionality_with_allowed_choices():
    body = build(
        [Message(role="user", content="hello")],
        Options(
            tools=[Tool(type="", function=FunctionDef(name="search", description="Search", parameters={"type": "object"}))],
            tool_choice="required",
            parallel_tool_calls=False,
        ),
    )
    assert body["tools"] == [
        {"type": "function", "function": {"name": "search", "description": "Search", "parameters": {"type": "object"}}}
    ]
    assert body["tool_choice"] == "required"
    assert body["parallel_tool_calls"] is False


def test_tool_choice_is_gated_and_specific_names_require_function_mode():
    options = Options(tools=[Tool(function=FunctionDef(name="search"))], tool_choice="required")
    body = build([Message(role="user", content="hello")], options, settings=RequestSettings(tool_choice_modes=("auto", "function")))
    assert "tool_choice" not in body
    named = build(
        [Message(role="user", content="hello")],
        Options(tools=options.tools, tool_choice="search"),
        settings=RequestSettings(tool_choice_modes=("function",)),
    )
    assert named["tool_choice"] == {"type": "function", "function": {"name": "search"}}


def test_empty_tool_parameters_are_present_but_none_parameters_are_omitted():
    body = build(
        [Message(role="user", content="hello")],
        Options(tools=[Tool(function=FunctionDef(name="empty", parameters={})), Tool(function=FunctionDef(name="none"))]),
    )
    assert body["tools"][0]["function"]["parameters"] == {}
    assert "parameters" not in body["tools"][1]["function"]


def test_response_format_adds_json_instruction_to_last_string_message():
    body = build(
        [Message(role="user", content="return data")],
        Options(format={"type": "object", "properties": {"ok": {"type": "boolean"}}}),
    )
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][-1]["content"] == 'return data\nUse this JSON schema: {"type":"object","properties":{"ok":{"type":"boolean"}}}'


def test_response_format_does_not_rewrite_multimodal_last_message_or_unsupported_vendor():
    messages = [Message(role="user", content="fallback", multi_content=[])]
    # A plain string content is still rewritten when response format is supported.
    supported = build(messages, Options(format={"type": "object"}))
    assert supported["messages"][-1]["content"].endswith('{"type":"object"}')
    unsupported = build(messages, Options(format={"type": "object"}), settings=RequestSettings(supports_response_format=False))
    assert "response_format" not in unsupported
    assert unsupported["messages"][-1]["content"] == "fallback"


def test_response_format_does_not_rewrite_non_string_content():
    message = Message(role="user", multi_content=[])
    # Message conversion produces a string for this input; use image fallback to produce parts.
    message.images = ["https://images.example.test/a.png"]
    body = build([message], Options(format={"type": "object"}))
    assert isinstance(body["messages"][-1]["content"], list)
    assert body["messages"][-1]["content"][0]["image_url"]["url"] == "https://images.example.test/a.png"


def test_prompt_cache_key_falls_back_to_session_clamps_to_64_and_sets_long_retention():
    body = build(
        [Message(role="user", content="hello")],
        Options(cache_retention="long"),
        settings=RequestSettings(prompt_cache_key=True),
        session_id="s" * 80,
    )
    assert body["prompt_cache_key"] == "s" * 64
    assert body["prompt_cache_retention"] == "24h"


def test_prompt_cache_key_prefers_option_key_and_none_disables_cache():
    enabled = build(
        [Message(role="user", content="hello")],
        Options(prompt_cache_key="caller-key", cache_retention="short"),
        settings=RequestSettings(prompt_cache_key=True),
        session_id="session",
    )
    assert enabled["prompt_cache_key"] == "caller-key"
    assert "prompt_cache_retention" not in enabled
    disabled = build(
        [Message(role="user", content="hello")],
        Options(prompt_cache_key="caller-key", cache_retention="none"),
        settings=RequestSettings(prompt_cache_key=True),
        session_id="session",
    )
    assert "prompt_cache_key" not in disabled


def test_extra_body_fills_unset_fields_and_isolated_extra_keys_drop():
    body = build(
        [Message(role="user", content="hello")],
        Options(temperature=0.2, tools=[Tool(function=FunctionDef(name="search"))], isolated=True),
        settings=RequestSettings(extra_body={"temperature": 0.9, "tools": ["bad"], "tool_choice": "auto", "enable_search": True}),
    )
    assert body["temperature"] == 0.0
    assert body["tools"][0]["function"]["name"] == "search"
    assert "tool_choice" not in body
    assert body["enable_search"] is True


def test_runtime_notice_is_appended_and_reasoning_mapping_runs_in_body_builder():
    body = build(
        [Message(role="user", content="hello")],
        Options(runtime_notice="recover", reasoning_effort="high"),
        settings=RequestSettings(),
        message_settings=MessageSettings(supports_developer_role=True),
        thinking_settings=ThinkingSettings(format=THINKING_FORMAT_OPENAI, supports_reasoning_effort=True),
        reasoning=True,
    )
    assert body["messages"] == [
        {"role": "user", "content": "hello"},
        {"role": "developer", "content": "recover"},
    ]
    assert body["reasoning_effort"] == "high"


def test_anthropic_cache_control_marks_instruction_last_tool_and_last_conversation_message():
    body = build(
        [Message(role="system", content="rules"), Message(role="user", content="question")],
        Options(
            tools=[Tool(function=FunctionDef(name="first")), Tool(function=FunctionDef(name="last"))],
            cache_retention="long",
        ),
        settings=RequestSettings(cache_control_format="anthropic"),
    )
    marker = {"type": "ephemeral", "ttl": "1h"}
    assert body["messages"][0]["content"] == [{"type": "text", "text": "rules", "cache_control": marker}]
    assert body["tools"][-1]["cache_control"] == marker
    assert body["messages"][-1]["content"] == [{"type": "text", "text": "question", "cache_control": marker}]


def test_cache_control_none_disables_all_breakpoints_and_short_uses_no_ttl():
    disabled = build(
        [Message(role="user", content="question")],
        Options(cache_retention="none"),
        settings=RequestSettings(cache_control_format="anthropic"),
    )
    assert isinstance(disabled["messages"][0]["content"], str)

    short = build(
        [Message(role="user", content="question")],
        Options(),
        settings=RequestSettings(cache_control_format="anthropic"),
    )
    assert short["messages"][0]["content"] == [
        {"type": "text", "text": "question", "cache_control": {"type": "ephemeral"}}
    ]


def test_cache_control_skips_empty_or_non_text_last_message_content():
    body = build(
        [Message(role="user", content="question"), Message(role="assistant", content="")],
        Options(),
        settings=RequestSettings(cache_control_format="anthropic"),
    )
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "question", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["messages"][1]["content"] == ""


def test_budget_body_key_exclusion_runs_after_extra_body_merge():
    body = build(
        [Message(role="user", content="hello")],
        Options(max_tokens=100),
        settings=RequestSettings(extra_body={"max_tokens": 900, "max_completion_tokens": 800}),
    )
    assert body["max_completion_tokens"] == 100
    assert "max_tokens" not in body


def test_cache_key_limit_counts_unicode_characters():
    assert clamp_prompt_cache_key("語" * 70) == "語" * 64


def test_cache_breakpoint_does_not_skip_an_empty_first_instruction_message():
    payload = {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "developer", "content": "later instruction"},
            {"role": "user", "content": "question"},
        ]
    }
    marker = {"type": "ephemeral"}
    apply_cache_control_breakpoints(payload, marker)
    assert payload["messages"][0]["content"] == ""
    assert payload["messages"][1]["content"] == "later instruction"
    assert payload["messages"][2]["content"] == [
        {"type": "text", "text": "question", "cache_control": marker}
    ]


def test_extra_body_never_overwrites_existing_fields_and_isolated_filters_configured_keys():
    body = {"temperature": 0.0, "feature": "request"}
    merge_extra_body(
        body,
        {"temperature": 0.7, "feature": "extra", "tools": ["tool"], "enable_search": True},
        isolated=True,
    )
    assert body == {"temperature": 0.0, "feature": "request", "enable_search": True}
