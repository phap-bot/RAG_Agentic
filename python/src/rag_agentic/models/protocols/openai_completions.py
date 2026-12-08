"""OpenAI Chat Completions protocol behavior shared by compatible vendors.

Thinking request mapping is ported from Tencent/WeKnora's
``internal/models/api/openaicompletions/request.go`` and
``internal/models/api/compat_settings.go`` (see the repository LICENSE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag_agentic.models.api import (
    REASONING_OFF,
    Options,
    ThinkingLevelMap,
    reasoning_effort_enabled,
    reasoning_effort_graded,
)

THINKING_FORMAT_NONE = "none"
THINKING_FORMAT_OPENAI = "openai"
THINKING_FORMAT_THINKING_TYPE = "thinking-type"
THINKING_FORMAT_ENABLE_THINKING = "enable-thinking"
THINKING_FORMAT_CHAT_TEMPLATE_KWARGS = "chat-template-kwargs"
THINKING_FORMAT_OPENROUTER = "openrouter"


@dataclass
class ThinkingSettings:
    """Resolved vendor settings consumed by the thinking request mapper."""

    format: str = THINKING_FORMAT_NONE
    thinking_enabled_value: str = ""
    thinking_always_send: bool = False
    thinking_disable_on_non_stream: bool = False
    thinking_budget_field: str = ""
    thinking_budget_excludes_effort: bool = False
    reasoning_effort_field: str = ""
    supports_reasoning_effort: bool = False


def apply_thinking(
    body: dict[str, Any],
    options: Options | None,
    settings: ThinkingSettings,
    levels: ThinkingLevelMap,
    stream: bool,
) -> None:
    """Add the configured vendor dialect for requested reasoning to body."""
    if settings.format in (THINKING_FORMAT_NONE, ""):
        return

    level, requested = options.reasoning() if options is not None else ("", False)
    if not requested:
        if not settings.thinking_always_send:
            return
        level = REASONING_OFF

    if reasoning_effort_graded(level):
        level = levels.clamp(level)

    enabled = reasoning_effort_enabled(level)
    if enabled and settings.thinking_disable_on_non_stream and not stream:
        enabled = False
    if not enabled and not levels.supports(REASONING_OFF):
        # An always-on reasoning model rejects an explicit request to disable it.
        return

    effort = ""
    if enabled and reasoning_effort_graded(level) and settings.supports_reasoning_effort:
        effort = levels.value(level)

    effort_field = settings.reasoning_effort_field or "reasoning_effort"
    budget = 0
    if enabled and options is not None and settings.thinking_budget_field:
        budget = options.thinking_budget_tokens
    if effort and settings.thinking_budget_excludes_effort:
        budget = 0
    if budget > 0:
        body[settings.thinking_budget_field] = budget

    if settings.format == THINKING_FORMAT_OPENAI:
        if enabled:
            if effort:
                body[effort_field] = effort
        else:
            off_value = levels.values.get(REASONING_OFF)
            if off_value:
                body[effort_field] = off_value
    elif settings.format == THINKING_FORMAT_THINKING_TYPE:
        if enabled:
            body["thinking"] = {"type": settings.thinking_enabled_value or "enabled"}
            if effort:
                body[effort_field] = effort
        else:
            body["thinking"] = {"type": "disabled"}
    elif settings.format == THINKING_FORMAT_ENABLE_THINKING:
        body["enable_thinking"] = enabled
        if effort:
            body[effort_field] = effort
    elif settings.format == THINKING_FORMAT_CHAT_TEMPLATE_KWARGS:
        body["chat_template_kwargs"] = {"enable_thinking": enabled}
        if effort:
            body[effort_field] = effort
    elif settings.format == THINKING_FORMAT_OPENROUTER:
        if enabled:
            body["reasoning"] = {"effort": effort} if effort else {"enabled": True}
        else:
            body["reasoning"] = {"enabled": False}
