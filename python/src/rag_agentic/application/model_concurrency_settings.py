"""Persist and apply the platform-wide model concurrency setting.

Ports the ``model.max_concurrency`` resolver and runtime bridge from
``internal/application/service/system_setting.go``. The complete system
settings CRUD service is a separate application migration responsibility.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
import math
import os
import re
from typing import Protocol

from rag_agentic.models.embedding_concurrency import set_global_limit


logger = logging.getLogger(__name__)
MODEL_MAX_CONCURRENCY_KEY = "model.max_concurrency"
MODEL_MAX_CONCURRENCY_ENV = "WEKNORA_MODEL_MAX_CONCURRENCY"
DEFAULT_MODEL_MAX_CONCURRENCY = 32
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_INT_PATTERN = re.compile(r"[+-]?[0-9]+\Z")


class SystemSettingStore(Protocol):
    """Persistence operations needed by the model concurrency setting."""

    def get(self, key: str) -> dict[str, object] | None: ...

    def upsert(self, setting: Mapping[str, object]) -> None: ...

    def delete(self, key: str) -> bool: ...


class ModelConcurrencySettings:
    """Resolve DB → environment → default and retune the live governor."""

    def __init__(
        self,
        repository: SystemSettingStore,
        *,
        environ: Mapping[str, str] | None = None,
        apply_limit=set_global_limit,
    ) -> None:
        self._repository = repository
        self._environ = os.environ if environ is None else environ
        self._apply_limit = apply_limit

    def get_int(
        self,
        key: str = MODEL_MAX_CONCURRENCY_KEY,
        env_name: str = MODEL_MAX_CONCURRENCY_ENV,
        default: int = DEFAULT_MODEL_MAX_CONCURRENCY,
    ) -> int:
        """Resolve the integer setting, degrading DB errors to env/default."""
        if key != MODEL_MAX_CONCURRENCY_KEY:
            raise ValueError(f"unsupported model concurrency setting: {key}")
        row = None
        try:
            row = self._repository.get(key)
        except Exception:
            logger.warning("system setting read failed for %s", key, exc_info=True)

        if row is not None and not self._is_bootstrap_default(row):
            parsed = _parse_stored_int(row.get("value"))
            if parsed is not None:
                return parsed
            logger.warning("system setting %s cannot be parsed as int", key)

        env_value = self._environ.get(env_name, "") if env_name else ""
        parsed_env = _parse_int_string(env_value)
        return default if parsed_env is None else parsed_env

    def initialize(self) -> int:
        """Apply the current setting during application startup."""
        limit = self.get_int()
        self._apply_limit(limit)
        return limit

    def update(self, raw_value: object, *, actor_id: str = "") -> dict[str, object]:
        """Validate, persist, and immediately apply an operator override."""
        value = _coerce_update_int(raw_value)
        row: dict[str, object] = {
            "key": MODEL_MAX_CONCURRENCY_KEY,
            "value": value,
            "value_type": "int",
            "category": "worker",
            "description": (
                "后台任务（文档入库/富化）对单个模型的默认并发上限，按模型 ID 全副本共享。"
                "每次调用实时读取，修改后立即生效、无需重启。0 或负数表示关闭默认限制"
                "（各模型仍会尊重自身在模型管理里配置的上限）。仅影响后台任务，不影响交互式对话。"
            ),
            "is_secret": False,
            "requires_restart": False,
            "last_modified_by": actor_id,
        }
        self._repository.upsert(row)
        try:
            persisted = self._repository.get(MODEL_MAX_CONCURRENCY_KEY)
        except Exception:
            persisted = None
        if persisted is not None:
            row = persisted
        self._apply_limit(value)
        return row

    def reset(self) -> bool:
        """Remove the DB override and reapply environment/default fallback."""
        deleted = self._repository.delete(MODEL_MAX_CONCURRENCY_KEY)
        self.initialize()
        return deleted

    @staticmethod
    def _is_bootstrap_default(row: Mapping[str, object]) -> bool:
        return (
            not str(row.get("last_modified_by") or "").strip()
            and type(row.get("value")) is int
            and row.get("value") == DEFAULT_MODEL_MAX_CONCURRENCY
        )


def _parse_stored_int(value: object) -> int | None:
    if type(value) is int:
        return value if _fits_int64(value) else None
    if isinstance(value, str):
        return _parse_int_string(value)
    return None


def _parse_int_string(value: str) -> int | None:
    if _INT_PATTERN.fullmatch(value) is None:
        return None
    parsed = int(value)
    return parsed if _fits_int64(parsed) else None


def _coerce_update_int(value: object) -> int:
    if type(value) is int:
        parsed = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        parsed = int(value)
    elif isinstance(value, str):
        parsed_value = _parse_int_string(value)
        if parsed_value is None:
            raise ValueError(f"expected integer, got {value!r}")
        parsed = parsed_value
    else:
        raise ValueError(f"expected integer, got {type(value).__name__}")
    if not _fits_int64(parsed):
        raise ValueError("integer value is outside the signed 64-bit range")
    return parsed


def _fits_int64(value: int) -> bool:
    return _INT64_MIN <= value <= _INT64_MAX


__all__ = [
    "DEFAULT_MODEL_MAX_CONCURRENCY",
    "MODEL_MAX_CONCURRENCY_ENV",
    "MODEL_MAX_CONCURRENCY_KEY",
    "ModelConcurrencySettings",
    "SystemSettingStore",
]
