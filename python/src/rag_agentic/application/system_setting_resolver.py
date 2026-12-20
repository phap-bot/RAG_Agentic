"""Three-tier DB, environment, and default resolver for system settings."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import re
from typing import Callable, Protocol

from rag_agentic.application.system_setting_registry import SYSTEM_SETTING_REGISTRY


logger = logging.getLogger(__name__)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_INT_PATTERN = re.compile(r"[+-]?[0-9]+\Z")


class SystemSettingStore(Protocol):
    """Persistence operations used by the settings application service."""

    def get(self, key: str) -> dict[str, object] | None: ...

    def upsert(self, setting: Mapping[str, object]) -> None: ...

    def delete(self, key: str) -> bool: ...


class SystemSettingResolver:
    """Resolve platform settings with DB → ENV → default precedence."""

    def __init__(
        self,
        repository: SystemSettingStore,
        *,
        environ: Mapping[str, str] | None = None,
        row_getter: Callable[[str], dict[str, object] | None] | None = None,
    ) -> None:
        self._environ = os.environ if environ is None else environ
        self._row_getter = row_getter or repository.get

    def get_int(self, key: str, env_name: str, default: int) -> int:
        row = self._read_row(key)
        if row is not None and not self._is_bootstrap_default(key, row):
            parsed = _parse_stored_int(row.get("value"))
            if parsed is not None:
                return parsed
            logger.warning("system setting %s cannot be parsed as int", key)
        parsed_env = _parse_int_string(self._env_value(env_name))
        return default if parsed_env is None else parsed_env

    def get_string(self, key: str, env_name: str, default: str) -> str:
        row = self._read_row(key)
        if row is not None:
            value = row.get("value")
            if isinstance(value, str):
                return value
            logger.warning("system setting %s cannot be parsed as string", key)
        return self._env_value(env_name) or default

    def get_bool(self, key: str, env_name: str, default: bool) -> bool:
        row = self._read_row(key)
        if row is not None:
            value = row.get("value")
            if type(value) is bool:
                return value
            logger.warning("system setting %s cannot be parsed as bool", key)
        parsed_env = _parse_bool_string(self._env_value(env_name))
        return default if parsed_env is None else parsed_env

    def get_string_list(
        self, key: str, env_name: str, default: list[str] | None
    ) -> list[str]:
        row = self._read_row(key)
        if row is not None:
            value = row.get("value")
            if value is None:
                return []
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                return value
            logger.warning("system setting %s cannot be parsed as string_list", key)
        env_value = self._env_value(env_name)
        if env_value:
            return [item.strip() for item in env_value.split(",") if item.strip()]
        return [] if default is None else default

    def _read_row(self, key: str) -> dict[str, object] | None:
        try:
            return self._row_getter(key)
        except Exception:
            logger.warning("system setting read failed for %s", key, exc_info=True)
            return None

    def _env_value(self, env_name: str) -> str:
        return self._environ.get(env_name, "") if env_name else ""

    @staticmethod
    def _is_bootstrap_default(key: str, row: Mapping[str, object]) -> bool:
        spec = SYSTEM_SETTING_REGISTRY.get(key)
        if spec is None or str(row.get("last_modified_by") or "").strip():
            return False
        default = list(spec.default) if isinstance(spec.default, tuple) else spec.default
        stored = row.get("value")
        return type(stored) is type(default) and stored == default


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


def _parse_bool_string(value: str) -> bool | None:
    normalized = value.lower()
    if normalized in {"1", "t", "true"}:
        return True
    if normalized in {"0", "f", "false"}:
        return False
    return None


def _fits_int64(value: int) -> bool:
    return _INT64_MIN <= value <= _INT64_MAX


__all__ = ["SystemSettingResolver", "SystemSettingStore"]
