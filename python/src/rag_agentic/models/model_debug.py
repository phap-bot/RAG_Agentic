"""Typed request options for exercising a saved model configuration.

Ports ``ModelDebugOptions`` validation from ``internal/handler/model.go``;
the repository's open-source license and upstream attribution remain in force.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

from rag_agentic.models.api import ALL_REASONING_EFFORTS
from rag_agentic.models.provider_secrets import (
    DEFAULT_PROVIDER_SECRET_REGISTRY,
    ProviderSecretRegistry,
)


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


class ModelDebugOptionsError(ValueError):
    """The model debug options are malformed or outside supported limits."""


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


__all__ = [
    "ModelDebugOptions",
    "ModelDebugOptionsError",
    "parse_model_debug_options",
    "redact_debug_config",
]
