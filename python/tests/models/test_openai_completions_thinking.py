import pytest

from rag_agentic.models.api import Options, ThinkingLevelMap
from rag_agentic.models.protocols.openai_completions import (
    THINKING_FORMAT_CHAT_TEMPLATE_KWARGS,
    THINKING_FORMAT_ENABLE_THINKING,
    THINKING_FORMAT_OPENAI,
    THINKING_FORMAT_OPENROUTER,
    THINKING_FORMAT_THINKING_TYPE,
    ThinkingSettings,
    apply_thinking,
)


@pytest.mark.parametrize(
    ("settings", "levels", "options", "stream", "expected"),
    [
        (
            ThinkingSettings(format=THINKING_FORMAT_OPENAI, supports_reasoning_effort=True),
            ThinkingLevelMap(),
            Options(reasoning_effort="high"),
            False,
            {"reasoning_effort": "high"},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_OPENAI, supports_reasoning_effort=True),
            ThinkingLevelMap({"off": "none"}),
            Options(thinking=False),
            False,
            {"reasoning_effort": "none"},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_THINKING_TYPE, supports_reasoning_effort=True),
            ThinkingLevelMap({"medium": "high"}),
            Options(reasoning_effort="medium"),
            True,
            {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_THINKING_TYPE),
            ThinkingLevelMap({"off": None}),
            Options(thinking=False),
            False,
            {},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_THINKING_TYPE),
            ThinkingLevelMap(),
            Options(thinking=False),
            False,
            {"thinking": {"type": "disabled"}},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_THINKING_TYPE, thinking_enabled_value="adaptive"),
            ThinkingLevelMap(),
            Options(thinking=True),
            False,
            {"thinking": {"type": "adaptive"}},
        ),
        (
            ThinkingSettings(
                format=THINKING_FORMAT_ENABLE_THINKING,
                thinking_budget_field="thinking_budget",
                thinking_always_send=True,
                thinking_disable_on_non_stream=True,
            ),
            ThinkingLevelMap(),
            Options(thinking=True, thinking_budget_tokens=4096),
            False,
            {"enable_thinking": False},
        ),
        (
            ThinkingSettings(
                format=THINKING_FORMAT_ENABLE_THINKING,
                thinking_budget_field="thinking_budget",
                thinking_always_send=True,
                thinking_disable_on_non_stream=True,
            ),
            ThinkingLevelMap(),
            Options(thinking=True, thinking_budget_tokens=4096),
            True,
            {"enable_thinking": True, "thinking_budget": 4096},
        ),
        (
            ThinkingSettings(
                format=THINKING_FORMAT_ENABLE_THINKING,
                thinking_budget_field="thinking_budget",
                thinking_budget_excludes_effort=True,
                supports_reasoning_effort=True,
            ),
            ThinkingLevelMap({"max": "xhigh"}),
            Options(reasoning_effort="max", thinking_budget_tokens=4096),
            True,
            {"enable_thinking": True, "reasoning_effort": "xhigh"},
        ),
        (
            ThinkingSettings(
                format=THINKING_FORMAT_ENABLE_THINKING,
                thinking_budget_field="thinking_budget",
                thinking_budget_excludes_effort=True,
            ),
            ThinkingLevelMap(),
            Options(thinking=True, thinking_budget_tokens=4096),
            True,
            {"enable_thinking": True, "thinking_budget": 4096},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_CHAT_TEMPLATE_KWARGS),
            ThinkingLevelMap(),
            Options(thinking=True, reasoning_effort="high"),
            False,
            {"chat_template_kwargs": {"enable_thinking": True}},
        ),
        (
            ThinkingSettings(
                format=THINKING_FORMAT_CHAT_TEMPLATE_KWARGS,
                supports_reasoning_effort=True,
            ),
            ThinkingLevelMap(),
            Options(thinking=True, reasoning_effort="high"),
            False,
            {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_OPENROUTER, supports_reasoning_effort=True),
            ThinkingLevelMap(),
            Options(reasoning_effort="high"),
            False,
            {"reasoning": {"effort": "high"}},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_OPENROUTER),
            ThinkingLevelMap(),
            Options(reasoning_effort="auto"),
            False,
            {"reasoning": {"enabled": True}},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_ENABLE_THINKING, thinking_always_send=True),
            ThinkingLevelMap(),
            Options(),
            False,
            {"enable_thinking": False},
        ),
        (
            ThinkingSettings(format=THINKING_FORMAT_ENABLE_THINKING),
            ThinkingLevelMap(),
            None,
            False,
            {},
        ),
    ],
)
def test_apply_thinking_matches_openai_compatible_vendor_dialects(settings, levels, options, stream, expected):
    body = {}
    apply_thinking(body, options, settings, levels, stream)
    assert body == expected


def test_apply_thinking_clamps_unsupported_effort_up_before_down():
    body = {}
    apply_thinking(
        body,
        Options(reasoning_effort="medium"),
        ThinkingSettings(format=THINKING_FORMAT_OPENAI, supports_reasoning_effort=True),
        ThinkingLevelMap({"medium": None}),
        True,
    )
    assert body == {"reasoning_effort": "high"}


def test_invalid_effort_falls_back_to_legacy_switch():
    body = {}
    apply_thinking(
        body,
        Options(reasoning_effort="hgih", thinking=True),
        ThinkingSettings(format=THINKING_FORMAT_THINKING_TYPE),
        ThinkingLevelMap(),
        True,
    )
    assert body == {"thinking": {"type": "enabled"}}
