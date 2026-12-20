"""Configuration mapping and local-source embedding construction.

This ports the local Ollama branch of ``internal/models/embedding/embedder.go``
and ``ConfigFromModel``. Remote source providers and runtime decorators remain
separate migration responsibilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event
from typing import Any, Mapping

from rag_agentic.models.batch_embedding import (
    EmbeddingCancelledError,
    default_batch_embedder,
)
from rag_agentic.models.embedding_context import current_embed_input_type
from rag_agentic.models.embedding_contracts import (
    EmbeddingAPI,
    EmbeddingImage,
    EmbeddingsSettings,
    ImageInputLimits,
    split_batches,
)
from rag_agentic.models.embedding_concurrency import ConcurrencyEmbedder
from rag_agentic.models.endpoint import RetryPolicy
from rag_agentic.models.protocols.openai_embeddings_client import (
    OpenAIEmbeddingsClient,
)
from rag_agentic.models.protocols.dashscope_embeddings_client import (
    DashScopeEmbeddingsClient,
)
from rag_agentic.models.protocols.ark_embeddings_client import ArkEmbeddingsClient
from rag_agentic.models.protocols.google_embeddings_client import (
    GoogleEmbeddingsClient,
)
from rag_agentic.models.protocols.ollama_embedding import OllamaEmbedder
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.security import validate_url_for_ssrf
from rag_agentic.models.usage_observer import run_metered_batch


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


class UnsupportedPythonEmbeddingProtocol(NotImplementedError):
    """Raised when a resolved remote protocol has not migrated to Python."""

    def __init__(self, protocol: str):
        self.protocol = protocol
        super().__init__(
            f"Python embedding protocol {protocol!r} has not been ported yet; "
            "keep this model on the Go compatibility path"
        )


class _RemoteEmbeddingAdapter:
    """Apply the shared Go embedder batching and model/image contracts."""

    def __init__(
        self,
        client: OpenAIEmbeddingsClient,
        settings: EmbeddingsSettings,
        *,
        model_name: str,
        model_id: str,
        dimensions: int,
        model_accepts_images: bool,
    ):
        self.client = client
        self.settings = settings
        self._model_name = model_name
        self._model_id = model_id
        self._dimensions = dimensions
        self._accepts_images = model_accepts_images and client.accepts_images()

    def embed(
        self, text: str, *, cancellation_event: Event | None = None
    ) -> list[float]:
        try:
            vectors = self.batch_embed([text], cancellation_event=cancellation_event)
        except Exception as exc:
            raise RuntimeError(f"failed to embed text: {exc}") from exc
        if not vectors:
            raise RuntimeError(
                "failed to embed text: remote endpoint returned no vectors"
            )
        return vectors[0]

    def batch_embed(
        self,
        texts,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        batches = split_batches(texts, limits=self.settings.batch_limits())
        output: list[list[float] | None] = [None] * len(texts)
        kind = current_embed_input_type()
        for batch in batches:
            self._raise_if_cancelled(cancellation_event)
            vectors = run_metered_batch(
                "",
                batch.items,
                0,
                lambda: self.client.embed_batch(
                    batch.items,
                    kind,
                    cancellation_event=cancellation_event,
                ),
            )
            if len(vectors) != len(batch.items):
                raise ValueError(
                    f"{self._model_name} embedding: {len(vectors)} vectors for "
                    f"{len(batch.items)} inputs"
                )
            output[batch.start : batch.start + len(batch.items)] = vectors
        self._raise_if_cancelled(cancellation_event)
        return [vector for vector in output if vector is not None]

    def accepts_images(self) -> bool:
        return self._accepts_images

    def image_limits(self) -> ImageInputLimits:
        return self.client.image_limits()

    def batch_embed_images(
        self,
        images: list[EmbeddingImage],
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        if not self.accepts_images():
            raise ValueError("embedding model does not accept images")
        if not images:
            return []
        limits = self.image_limits()
        for index, image in enumerate(images):
            try:
                limits.check(image)
            except ValueError as exc:
                raise ValueError(
                    f"{self._model_name} embedding: image {index}: {exc}"
                ) from exc

        batch_size = self.settings.image_batch_limit()
        output: list[list[float] | None] = [None] * len(images)
        kind = current_embed_input_type()
        for start in range(0, len(images), batch_size):
            self._raise_if_cancelled(cancellation_event)
            batch = images[start : start + batch_size]
            vectors = run_metered_batch(
                "",
                (),
                len(batch),
                lambda: self.client.embed_images(
                    batch,
                    kind,
                    cancellation_event=cancellation_event,
                ),
            )
            if len(vectors) != len(batch):
                raise ValueError(
                    f"{self._model_name} embedding: {len(vectors)} vectors for "
                    f"{len(batch)} images"
                )
            output[start : start + len(batch)] = vectors
        self._raise_if_cancelled(cancellation_event)
        return [vector for vector in output if vector is not None]

    @staticmethod
    def _raise_if_cancelled(cancellation_event: Event | None) -> None:
        if cancellation_event is not None and cancellation_event.is_set():
            raise EmbeddingCancelledError("embedding batch canceled")

    def get_model_name(self) -> str:
        return self._model_name

    def get_model_id(self) -> str:
        return self._model_id

    def get_dimensions(self) -> int:
        return self._dimensions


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
) -> Any:
    """Build the local Ollama embedder from the shared model-row config."""
    source = config.source.lower()
    if source == "remote":
        raise UnsupportedPythonEmbeddingSource(config.source)
    if source != "local":
        raise ValueError(f"unsupported embedder source: {config.source}")
    if pooler is None:
        pooler = default_batch_embedder()
    embedder = ConcurrencyEmbedder(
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
    from rag_agentic.models.embedding_langfuse import wrap_langfuse_embedder

    return wrap_langfuse_embedder(embedder)


def create_remote_embedder(
    config: EmbeddingConfig,
    *,
    runtime: ModelRuntime | None = None,
    retry: RetryPolicy | None = None,
    pooler=None,
) -> Any:
    """Build a supported remote embedding stack from a model row."""
    if config.source.lower() != "remote":
        raise ValueError(f"unsupported embedder source: {config.source}")
    if not config.model_name.strip():
        raise ValueError("model name is required")
    if pooler is None:
        pooler = default_batch_embedder()
    runtime = runtime or ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider=config.provider,
            model=config.model_name,
            base_url=config.base_url,
            api_key=config.api_key,
            model_id=config.model_id,
            extra=config.extra_config,
            custom_headers=config.custom_headers,
            override=config.spec,
            truncate_prompt_tokens=config.truncate_prompt_tokens,
            app_id=config.app_id,
            app_secret=config.app_secret,
        )
    )
    if resolved.protocol not in (
        EmbeddingAPI.OPENAI,
        EmbeddingAPI.DASHSCOPE,
        EmbeddingAPI.ARK,
        EmbeddingAPI.GOOGLE,
    ):
        raise UnsupportedPythonEmbeddingProtocol(str(resolved.protocol))
    try:
        validate_url_for_ssrf(resolved.base_url)
    except ValueError as exc:
        raise ValueError(f"base URL SSRF check failed: {exc}") from exc

    if resolved.endpoint.url:
        try:
            validate_url_for_ssrf(resolved.endpoint.url)
        except ValueError as exc:
            raise ValueError(f"embedding endpoint SSRF check failed: {exc}") from exc

    request_dimensions = config.dimensions if config.supports_dimension_override else 0
    if resolved.protocol == EmbeddingAPI.DASHSCOPE:
        client = DashScopeEmbeddingsClient(
            resolved.endpoint,
            resolved.settings,
            dimensions=request_dimensions,
            retry=retry,
        )
    elif resolved.protocol == EmbeddingAPI.ARK:
        client = ArkEmbeddingsClient(
            resolved.endpoint,
            resolved.settings,
            dimensions=request_dimensions,
            retry=retry,
        )
    elif resolved.protocol == EmbeddingAPI.GOOGLE:
        client = GoogleEmbeddingsClient(
            resolved.endpoint,
            resolved.settings,
            dimensions=request_dimensions,
            retry=retry,
        )
    else:
        client = OpenAIEmbeddingsClient(
            resolved.endpoint,
            resolved.settings,
            dimensions=request_dimensions,
            retry=retry,
            model_name=config.model_name,
            reported_dimensions=config.dimensions,
        )
    adapter = _RemoteEmbeddingAdapter(
        client,
        resolved.settings,
        model_name=config.model_name,
        model_id=config.model_id,
        dimensions=config.dimensions,
        model_accepts_images=resolved.accepts_images,
    )
    embedder = ConcurrencyEmbedder(
        adapter,
        max_concurrency=config.max_concurrency,
        pooler=pooler,
    )
    from rag_agentic.models.embedding_langfuse import wrap_langfuse_embedder

    return wrap_langfuse_embedder(embedder)
