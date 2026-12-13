"""Tenant-scoped model lookup and construction for application workflows."""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Protocol

from rag_agentic.application.audio_transcription import Transcriber
from rag_agentic.models.transcription_runtime import (
    TranscriptionConfig,
    config_from_model,
    create_remote_transcriber,
)
from rag_agentic.models.tool_images import ToolImageDescriber, adapt_vlm_tool_image_describer
from rag_agentic.models.vlm_runtime import VLMConfig, create_vlm

logger = logging.getLogger(__name__)


class ModelRepository(Protocol):
    def get_by_id(
        self, tenant_id: int, model_id: str
    ) -> Mapping[str, Any] | None: ...


class ModelNotFoundError(LookupError):
    """The tenant-scoped model repository returned no model row."""

    def __init__(self):
        super().__init__("model not found")


TranscriberFactory = Callable[[TranscriptionConfig], Transcriber]
VLMFactory = Callable[[VLMConfig], Any]
VLMCloudCredentialsResolver = Callable[[int, Mapping[str, Any]], tuple[str, str] | None]
VLMSecretDecryptor = Callable[[str], str]


class ModelService:
    """Resolve persisted model rows and construct their ASR clients."""

    def __init__(
        self,
        repository: ModelRepository,
        *,
        transcriber_factory: TranscriberFactory | None = None,
        vlm_factory: VLMFactory | None = None,
        vlm_cloud_credentials_resolver: VLMCloudCredentialsResolver | None = None,
        vlm_secret_decryptor: VLMSecretDecryptor | None = None,
    ) -> None:
        self._repository = repository
        self._transcriber_factory = transcriber_factory or create_remote_transcriber
        self._vlm_factory = vlm_factory or create_vlm
        self._vlm_cloud_credentials_resolver = vlm_cloud_credentials_resolver
        self._vlm_secret_decryptor = vlm_secret_decryptor or (lambda value: value)

    def get_asr_model(self, tenant_id: int, model_id: str) -> Transcriber:
        """Build the ASR client for a model visible to the given tenant.

        Go's ``GetASRModel`` does not gate construction on model type or status;
        the repository tenant scope and the ASR constructor define this path.
        """
        if model_id == "":
            raise ValueError("model ID cannot be empty")

        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load ASR model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if model is None:
            logger.error(
                "ASR model not found model_id=%s tenant_id=%s", model_id, tenant_id
            )
            raise ModelNotFoundError()

        config = config_from_model(model)
        if config is None:
            raise ModelNotFoundError()
        logger.info("initializing ASR model name=%s source=%s", config.model_name, config.source)
        try:
            return self._transcriber_factory(config)
        except Exception:
            logger.exception(
                "failed to initialize ASR model model_id=%s name=%s",
                config.model_id,
                config.model_name,
            )
            raise

    def get_vlm_model(self, tenant_id: int, model_id: str):
        """Build a vision model from the tenant-visible model row."""
        if model_id == "":
            raise ValueError("model ID cannot be empty")
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load VLM model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if model is None:
            logger.error("VLM model not found model_id=%s tenant_id=%s", model_id, tenant_id)
            raise ModelNotFoundError()

        parameters = model.get("parameters") or {}
        if not isinstance(parameters, Mapping):
            raise ValueError("model parameters must be an object")
        extra = parameters.get("extra_config") or {}
        headers = parameters.get("custom_headers") or {}
        if not isinstance(extra, Mapping) or not isinstance(headers, Mapping):
            raise ValueError("VLM model extra_config and custom_headers must be objects")
        source = model.get("source", "")
        interface_type = parameters.get("interface_type", "")
        if not interface_type:
            interface_type = "ollama" if source == "local" else "openai"
        try:
            max_concurrency = int(parameters.get("max_concurrency", 0) or 0)
        except (ValueError, TypeError) as exc:
            raise ValueError("model max_concurrency must be an integer") from exc
        app_id = parameters.get("app_id", "")
        app_secret = parameters.get("app_secret", "")
        if app_secret:
            app_secret = self._vlm_secret_decryptor(app_secret)
        if (
            parameters.get("provider", "").lower() in {"weknoracloud", "weknora-cloud"}
            and (not app_id or not app_secret)
            and self._vlm_cloud_credentials_resolver is not None
        ):
            credentials = self._vlm_cloud_credentials_resolver(tenant_id, parameters)
            if credentials is not None:
                app_id = app_id or credentials[0]
                app_secret = app_secret or credentials[1]
        config = VLMConfig(
            source=source,
            base_url=parameters.get("base_url", ""),
            model_name=model.get("name", ""),
            api_key=parameters.get("api_key", ""),
            model_id=model.get("id", model_id),
            interface_type=interface_type,
            provider=parameters.get("provider", ""),
            max_concurrency=max_concurrency,
            extra=dict(extra),
            custom_headers=dict(headers),
            override=parameters.get("spec"),
            app_id=app_id,
            app_secret=app_secret,
        )
        logger.info("initializing VLM model name=%s source=%s", config.model_name, config.source)
        try:
            return self._vlm_factory(config)
        except Exception:
            logger.exception(
                "failed to initialize VLM model model_id=%s name=%s",
                model_id,
                config.model_name,
            )
            raise

    def get_tool_image_describer(self, tenant_id: int, model_id: str) -> ToolImageDescriber:
        """Resolve a tenant VLM as the Agent round runner's image fallback."""
        return adapt_vlm_tool_image_describer(self.get_vlm_model(tenant_id, model_id))
