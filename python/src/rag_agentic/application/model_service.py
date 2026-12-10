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


class ModelService:
    """Resolve persisted model rows and construct their ASR clients."""

    def __init__(
        self,
        repository: ModelRepository,
        *,
        transcriber_factory: TranscriberFactory | None = None,
    ) -> None:
        self._repository = repository
        self._transcriber_factory = transcriber_factory or create_remote_transcriber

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
