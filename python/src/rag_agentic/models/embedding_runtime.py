"""Configuration mapping and local-source embedding construction.

This ports the local Ollama branch of ``internal/models/embedding/embedder.go``
and ``ConfigFromModel``. Remote source providers and runtime decorators remain
separate migration responsibilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from rag_agentic.models.embedding_concurrency import ConcurrencyEmbedder
from rag_agentic.models.protocols.ollama_embedding import OllamaEmbedder
from rag_agentic.models.protocols.ollama_service import OllamaService


@dataclass
class EmbeddingConfig:
    source: str = ""
    base_url: str = ""
    model_name: str = ""
    api_key: str = field(default="", repr=False)
    truncate_prompt_tokens: int = 0
    dimensions: int = 0
    supports_dimension_override: bool = False
    model_id: str = ""
    provider: str = ""
    max_concurrency: int = 0
    spec: Mapping[str, Any] | None = None
    extra_config: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    app_id: str = ""
    app_secret: str = field(default="", repr=False)


class UnsupportedPythonEmbeddingSource(NotImplementedError):
    """Raised when a Go-supported embedding source has not migrated yet."""

    def __init__(self, source: str):
        self.source = source
        super().__init__(
            f"Python embedder source {source!r} has not been ported yet; "
            "keep this source on the Go compatibility path"
        )


def _object(value: Any, field_name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"model {field_name} must be an object")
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
    if type(value) is not int or value < -(1 << 63) or value > (1 << 63) - 1:
        raise ValueError(f"{field_name} must be an integer")
    return value


def _boolean(value: Any, field_name: str) -> bool:
    if value is None:
        return False
    if type(value) is not bool:
        raise ValueError(f"{field_name} must be a boolean")
    return value


def _string_map(value: Any, field_name: str) -> Mapping[str, str]:
    mapping = _object(value, field_name)
    if any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in mapping.items()
    ):
        raise ValueError(f"model parameters {field_name} must contain string values")
    return mapping


def config_from_model(
    model: Mapping[str, Any] | None,
    app_id: str = "",
    app_secret: str = "",
) -> EmbeddingConfig:
    """Map the model row fields used by Go's ``ConfigFromModel``."""
    if model is None:
        return EmbeddingConfig()
    parameters = _object(model.get("parameters"), "parameters")
    embedding = _object(parameters.get("embedding_parameters"), "embedding_parameters")
    extra_config = _string_map(parameters.get("extra_config"), "extra_config")
    custom_headers = _string_map(parameters.get("custom_headers"), "custom_headers")
    spec = parameters.get("spec")
    if spec is not None and not isinstance(spec, Mapping):
        raise ValueError("model parameters spec must be an object")
    return EmbeddingConfig(
        source=_string(model.get("source"), "model.source"),
        base_url=_string(parameters.get("base_url"), "model parameters base_url"),
        model_name=_string(model.get("name"), "model.name"),
        api_key=_string(parameters.get("api_key"), "model parameters api_key"),
        truncate_prompt_tokens=_integer(
            embedding.get("truncate_prompt_tokens"),
            "embedding_parameters.truncate_prompt_tokens",
        ),
        dimensions=_integer(
            embedding.get("dimension"), "embedding_parameters.dimension"
        ),
        supports_dimension_override=_boolean(
            embedding.get("supports_dimension_override"),
            "embedding_parameters.supports_dimension_override",
        ),
        model_id=_string(model.get("id"), "model.id"),
        provider=_string(parameters.get("provider"), "model parameters provider"),
        max_concurrency=_integer(
            parameters.get("max_concurrency"), "model parameters max_concurrency"
        ),
        spec=spec,
        extra_config=extra_config,
        custom_headers=custom_headers,
        app_id=app_id,
        app_secret=app_secret,
    )


def create_local_ollama_embedder(
    config: EmbeddingConfig, *, service: OllamaService, pooler=None
) -> ConcurrencyEmbedder:
    """Build the local Ollama embedder from the shared model-row config."""
    source = config.source.lower()
    if source == "remote":
        raise UnsupportedPythonEmbeddingSource(config.source)
    if source != "local":
        raise ValueError(f"unsupported embedder source: {config.source}")
    return ConcurrencyEmbedder(
        OllamaEmbedder(
            service=service,
            model_name=config.model_name,
            truncate_prompt_tokens=config.truncate_prompt_tokens,
            dimensions=config.dimensions,
            model_id=config.model_id,
            supports_dimension_override=config.supports_dimension_override,
            extra_config=config.extra_config,
        ),
        max_concurrency=config.max_concurrency,
        pooler=pooler,
    )
