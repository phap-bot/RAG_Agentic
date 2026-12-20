"""Runtime bridge for the platform-wide model concurrency setting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Callable

from rag_agentic.application.system_setting_resolver import (
    SystemSettingResolver,
    SystemSettingStore,
)
from rag_agentic.application.system_settings_service import SystemSettingsService
from rag_agentic.models.embedding_concurrency import set_global_limit


MODEL_MAX_CONCURRENCY_KEY = "model.max_concurrency"
MODEL_MAX_CONCURRENCY_ENV = "WEKNORA_MODEL_MAX_CONCURRENCY"
DEFAULT_MODEL_MAX_CONCURRENCY = 32


class ModelConcurrencySettings:
    """Resolve, persist, and apply the process-wide model concurrency limit."""

    def __init__(
        self,
        repository: SystemSettingStore,
        *,
        environ: Mapping[str, str] | None = None,
        apply_limit: Callable[[int], None] = set_global_limit,
    ) -> None:
        self._resolver = SystemSettingResolver(repository, environ=environ)
        self._settings = SystemSettingsService(
            repository,
            environ=environ,
            apply_model_limit=apply_limit,
        )
        self._apply_limit = apply_limit

    def get_int(
        self,
        key: str = MODEL_MAX_CONCURRENCY_KEY,
        env_name: str = MODEL_MAX_CONCURRENCY_ENV,
        default: int = DEFAULT_MODEL_MAX_CONCURRENCY,
    ) -> int:
        if key != MODEL_MAX_CONCURRENCY_KEY:
            raise ValueError(f"unsupported model concurrency setting: {key}")
        return self._resolver.get_int(key, env_name, default)

    def initialize(self) -> int:
        limit = self.get_int()
        self._apply_limit(limit)
        return limit

    def update(self, raw_value: object, *, actor_id: str = "") -> dict[str, object]:
        return self._settings.update(
            MODEL_MAX_CONCURRENCY_KEY, raw_value, actor_id=actor_id
        )

    def reset(self) -> bool:
        return self._settings.reset(MODEL_MAX_CONCURRENCY_KEY)


__all__ = [
    "DEFAULT_MODEL_MAX_CONCURRENCY",
    "MODEL_MAX_CONCURRENCY_ENV",
    "MODEL_MAX_CONCURRENCY_KEY",
    "ModelConcurrencySettings",
    "SystemSettingResolver",
    "SystemSettingStore",
]
