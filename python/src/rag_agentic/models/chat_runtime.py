"""Map persisted chat model rows into local or remote client runtimes.

Behavior follows Tencent/WeKnora's ``chat.ConfigFromModel`` and
``service.GetChatModel``; attribution and license terms remain in the repository
LICENSE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from rag_agentic.models.api import API
from rag_agentic.models.chat_factory import create_chat_client, decorate_chat_client
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.runtime import ModelRef, ModelRuntime


@dataclass(frozen=True)
class ChatConfig:
    """The chat fields mapped from one tenant-scoped model row."""

    source: str = ""
    model_type: str = ""
    base_url: str = ""
    model_name: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    provider: str = ""
    max_concurrency: int = 0
    extra_config: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict)
    spec: Mapping[str, Any] | None = None
    app_id: str = field(default="", repr=False)
    app_secret: str = field(default="", repr=False)


def config_from_model(
    model: Mapping[str, Any] | None,
    app_id: str = "",
    app_secret: str = "",
) -> ChatConfig | None:
    """Port Go's ``chat.ConfigFromModel`` field mapping and zero values."""
    if model is None:
        return None
    parameters = _object(model.get("parameters"), "model parameters")
    spec = parameters.get("spec")
    if spec is not None and not isinstance(spec, Mapping):
        raise ValueError("model parameters spec must be an object")
    return ChatConfig(
        source=_string(model.get("source"), "model source"),
        model_type=_string(model.get("type"), "model type"),
        base_url=_string(parameters.get("base_url"), "model base_url"),
        model_name=_string(model.get("name"), "model name"),
        api_key=_string(parameters.get("api_key"), "model api_key"),
        model_id=_string(model.get("id"), "model id"),
        provider=_string(parameters.get("provider"), "model provider"),
        max_concurrency=_integer(
            parameters.get("max_concurrency"), "model max_concurrency"
        ),
        extra_config=_string_map(parameters.get("extra_config"), "extra_config"),
        custom_headers=_string_map(parameters.get("custom_headers"), "custom_headers"),
        spec=spec,
        app_id=app_id,
        app_secret=app_secret,
    )


def create_chat_model(
    config: ChatConfig,
    *,
    runtime: ModelRuntime | None = None,
    ollama_service: OllamaService | None = None,
):
    """Build the selected protocol client and install the Go chat decorators."""
    source = config.source.casefold()
    if source == "local":
        service = ollama_service or OllamaService()
        endpoint = Endpoint(
            base_url=service.base_url,
            model=config.model_name,
            model_id=config.model_id,
        )
        client = create_chat_client(API.OLLAMA, endpoint, service=service)
        return decorate_chat_client(client, config.max_concurrency)
    if source != "remote":
        raise ValueError(f"unsupported chat model source: {config.source}")

    resolved = (runtime or ModelRuntime()).resolve(
        ModelRef(
            provider=config.provider,
            model=config.model_name,
            model_type=config.model_type,
            base_url=config.base_url,
            api_key=config.api_key,
            model_id=config.model_id,
            extra=config.extra_config,
            custom_headers=config.custom_headers,
            override=config.spec,
            max_concurrency=config.max_concurrency,
            app_id=config.app_id,
            app_secret=config.app_secret,
        )
    )
    return resolved.create_client()


def _object(value: Any, field_name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be an object")
    return value


def _string(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    return value


def _integer(value: Any, field_name: str) -> int:
    if value is None:
        return 0
    if type(value) is not int or not -(1 << 63) <= value <= (1 << 63) - 1:
        raise ValueError(f"{field_name} must be an integer")
    return value


def _string_map(value: Any, field_name: str) -> Mapping[str, str]:
    raw = _object(value, field_name)
    for key, item in raw.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise ValueError(f"{field_name} must contain only string keys and values")
    return dict(raw)


__all__ = ["ChatConfig", "config_from_model", "create_chat_model"]
