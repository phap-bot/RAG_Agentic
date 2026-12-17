"""Typed request options for exercising a saved model configuration.

Ports ``ModelDebugOptions`` validation from ``internal/handler/model.go``;
the repository's open-source license and upstream attribution remain in force.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from rag_agentic.models.api import ALL_REASONING_EFFORTS, LLMToolCall, TokenUsage
from rag_agentic.models.provider_secrets import (
    DEFAULT_PROVIDER_SECRET_REGISTRY,
    ProviderSecretRegistry,
)
from rag_agentic.models.stream import ResponseType, StreamResponse


@dataclass(frozen=True, slots=True)
class ModelDebugOptions:
    """Cross-provider options accepted by the model debug request.

    Optional numeric and boolean values preserve the distinction between an
    omitted field and an explicit zero or ``false`` sent by the caller.
    """

    system_prompt: str = ""
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    thinking: bool | None = None
    reasoning_effort: str = ""
    similarity: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize using Go's JSON omission rules for debug options."""
        result: dict[str, Any] = {}
        if self.system_prompt:
            result["system_prompt"] = self.system_prompt
        if self.temperature is not None:
            result["temperature"] = self.temperature
        if self.top_p is not None:
            result["top_p"] = self.top_p
        if self.max_tokens is not None:
            result["max_tokens"] = self.max_tokens
        if self.thinking is not None:
            result["thinking"] = self.thinking
        if self.reasoning_effort:
            result["reasoning_effort"] = self.reasoning_effort
        if self.similarity:
            result["similarity"] = True
        return result


class ModelDebugOptionsError(ValueError):
    """The model debug options are malformed or outside supported limits."""


@dataclass(frozen=True, slots=True)
class ModelDebugChatResponse:
    """Aggregated chat response plus the original provider-neutral events."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[LLMToolCall, ...] = ()
    finish_reason: str = ""
    usage: TokenUsage | None = None
    stream_events: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"content": self.content}
        if self.reasoning_content:
            result["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            result["tool_calls"] = [
                _tool_call_to_dict(call) for call in self.tool_calls
            ]
        if self.finish_reason:
            result["finish_reason"] = self.finish_reason
        if self.usage is not None:
            result["usage"] = _token_usage_to_dict(self.usage)
        result["stream_events"] = list(self.stream_events)
        return result


def parse_model_debug_options(raw: str) -> ModelDebugOptions:
    """Parse and validate the options JSON accepted by Go's ModelHandler.

    Unknown keys are ignored for forward compatibility. Null pointer-like
    fields become ``None``; explicit ``0`` and ``false`` remain present.
    """
    if not isinstance(raw, str):
        raise ModelDebugOptionsError("options must be a string")
    if not raw.strip():
        return ModelDebugOptions()
    try:
        payload = json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ModelDebugOptionsError(f"invalid options: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModelDebugOptionsError("invalid options: expected a JSON object")

    fields = _case_insensitive_fields(payload)
    system_prompt = _string_field(fields, "system_prompt")
    temperature = _optional_number(fields, "temperature")
    top_p = _optional_number(fields, "top_p")
    max_tokens = _optional_integer(fields, "max_tokens")
    thinking = _optional_boolean(fields, "thinking")
    reasoning_effort = _string_field(fields, "reasoning_effort")
    similarity = _boolean_field(fields, "similarity")

    if max_tokens is not None and not 1 <= max_tokens <= 8192:
        raise ModelDebugOptionsError("max_tokens must be between 1 and 8192")
    if temperature is not None and not 0 <= temperature <= 2:
        raise ModelDebugOptionsError("temperature must be between 0 and 2")
    if top_p is not None and not 0 < top_p <= 1:
        raise ModelDebugOptionsError("top_p must be greater than 0 and at most 1")
    if reasoning_effort not in ALL_REASONING_EFFORTS and reasoning_effort != "":
        choices = "[" + " ".join(ALL_REASONING_EFFORTS) + "]"
        raise ModelDebugOptionsError(f"reasoning_effort must be one of {choices}")

    return ModelDebugOptions(
        system_prompt=system_prompt,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        similarity=similarity,
    )


def redact_debug_config(
    config: dict[str, str] | None,
    *,
    registry: ProviderSecretRegistry = DEFAULT_PROVIDER_SECRET_REGISTRY,
) -> dict[str, str] | None:
    """Mask provider-declared credentials and credential-like keys."""
    if not config:
        return None
    declared = registry.all_secret_keys()
    redacted: dict[str, str] = {}
    for key, value in config.items():
        lowered = key.casefold()
        if key in declared or any(
            marker in lowered
            for marker in (
                "secret",
                "token",
                "password",
                "api_key",
                "apikey",
                "authorization",
            )
        ):
            redacted[key] = "[REDACTED]"
        else:
            redacted[key] = value
    return redacted


def build_model_debug_preview(
    model: Mapping[str, Any],
    input_text: str,
    documents: list[str],
    options: ModelDebugOptions,
    file_name: str,
    file_size: int,
    *,
    system_admin: bool = False,
    registry: ProviderSecretRegistry = DEFAULT_PROVIDER_SECRET_REGISTRY,
) -> dict[str, Any]:
    """Build the safe request preview returned alongside a debug result."""
    parameters = model.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        raise ValueError("model parameters must be an object")
    preview: dict[str, Any] = {
        "model_id": model.get("id", ""),
        "model_name": model.get("name", ""),
        "model_type": model.get("type", ""),
        "source": model.get("source", ""),
        "provider": parameters.get("provider", ""),
        "input": input_text,
        "options": options.to_dict(),
    }
    if documents:
        preview["documents"] = list(documents)
    if file_name:
        preview["file"] = {"name": file_name, "size": file_size}
    if model.get("is_builtin") is not True or system_admin:
        extra_config = parameters.get("extra_config")
        if extra_config is not None:
            if not isinstance(extra_config, Mapping) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in extra_config.items()
            ):
                raise ValueError("model extra_config must map strings to strings")
            preview["model_extra_config"] = redact_debug_config(
                dict(extra_config), registry=registry
            )
        custom_headers = parameters.get("custom_headers") or {}
        if not isinstance(custom_headers, Mapping):
            raise ValueError("model custom_headers must be an object")
        if custom_headers:
            preview["custom_header_names"] = list(custom_headers)
    return preview


def consume_model_debug_chat_stream(
    stream: Iterable[StreamResponse],
) -> tuple[ModelDebugChatResponse, str | None]:
    """Aggregate thinking/answer/tool events as Go's model debug handler does."""
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: tuple[LLMToolCall, ...] = ()
    finish_reason = ""
    usage = None
    events: list[dict[str, Any]] = []
    for event in stream:
        events.append(_stream_response_to_dict(event))
        response_type = _response_type(event.response_type)
        if response_type == ResponseType.THINKING.value:
            reasoning.append(event.content)
        elif response_type == ResponseType.ANSWER.value:
            content.append(event.content)
            if event.tool_calls:
                tool_calls = tuple(event.tool_calls)
            if event.finish_reason:
                finish_reason = event.finish_reason
            if event.usage is not None:
                usage = event.usage
        elif response_type == ResponseType.TOOL_CALL.value:
            if event.tool_calls:
                tool_calls = tuple(event.tool_calls)
        elif response_type == ResponseType.ERROR.value:
            return (
                ModelDebugChatResponse(
                    "".join(content),
                    "".join(reasoning),
                    tool_calls,
                    finish_reason,
                    usage,
                    tuple(events),
                ),
                event.content,
            )
    return (
        ModelDebugChatResponse(
            "".join(content),
            "".join(reasoning),
            tool_calls,
            finish_reason,
            usage,
            tuple(events),
        ),
        None,
    )


def _case_insensitive_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Match encoding/json's case-insensitive struct field lookup."""
    accepted = {
        "system_prompt",
        "temperature",
        "top_p",
        "max_tokens",
        "thinking",
        "reasoning_effort",
        "similarity",
    }
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(key, str) and key.casefold() in accepted:
            normalized[key.casefold()] = value
    return normalized


def _string_field(fields: dict[str, Any], name: str) -> str:
    value = fields.get(name, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ModelDebugOptionsError(f"invalid options: {name} must be a string")
    return value


def _optional_number(fields: dict[str, Any], name: str) -> float | None:
    value = fields.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelDebugOptionsError(f"invalid options: {name} must be a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ModelDebugOptionsError(
            f"invalid options: {name} must be a finite number"
        ) from exc
    if not math.isfinite(number):
        raise ModelDebugOptionsError(f"invalid options: {name} must be finite")
    return number


def _optional_integer(fields: dict[str, Any], name: str) -> int | None:
    value = fields.get(name)
    if value is None:
        return None
    if type(value) is not int or not -(1 << 63) <= value <= (1 << 63) - 1:
        raise ModelDebugOptionsError(f"invalid options: {name} must be an integer")
    return value


def _optional_boolean(fields: dict[str, Any], name: str) -> bool | None:
    value = fields.get(name)
    if value is None:
        return None
    if type(value) is not bool:
        raise ModelDebugOptionsError(f"invalid options: {name} must be a boolean")
    return value


def _boolean_field(fields: dict[str, Any], name: str) -> bool:
    value = fields.get(name, False)
    if value is None:
        return False
    if type(value) is not bool:
        raise ModelDebugOptionsError(f"invalid options: {name} must be a boolean")
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _response_type(value: ResponseType | str) -> str:
    return value.value if isinstance(value, ResponseType) else value


def _tool_call_to_dict(call: LLMToolCall) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": call.id,
        "type": call.type,
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }
    if call.provider_metadata:
        result["provider_metadata"] = dict(call.provider_metadata)
    return result


def _token_usage_to_dict(usage: TokenUsage) -> dict[str, Any]:
    result: dict[str, Any] = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cache_reported": usage.cache_reported,
    }
    for key, value in (
        ("cached_tokens", usage.cached_tokens),
        ("cache_read_tokens", usage.cache_read_tokens),
        ("cache_write_tokens", usage.cache_write_tokens),
        ("cache_miss_tokens", usage.cache_miss_tokens),
        ("cache_status", usage.cache_status),
        ("context_token_scale", usage.context_token_scale),
    ):
        if value:
            result[key] = value
    return result


def _stream_response_to_dict(event: StreamResponse) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": event.id,
        "response_type": _response_type(event.response_type),
        "content": event.content,
        "done": event.done,
    }
    if event.tool_calls:
        result["tool_calls"] = [_tool_call_to_dict(call) for call in event.tool_calls]
    if event.data:
        result["data"] = event.data
    if event.usage is not None:
        result["usage"] = _token_usage_to_dict(event.usage)
    if event.finish_reason:
        result["finish_reason"] = event.finish_reason
    return result


__all__ = [
    "ModelDebugChatResponse",
    "ModelDebugOptions",
    "ModelDebugOptionsError",
    "build_model_debug_preview",
    "consume_model_debug_chat_stream",
    "parse_model_debug_options",
    "redact_debug_config",
]
