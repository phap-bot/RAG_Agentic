"""Application service for registry-backed platform system settings.

Ports the management CRUD and fallback-row behavior from
``internal/application/service/system_setting.go``. Persistence and audit are
injected so the service remains usable with the existing Python SQL repository.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from threading import Event, RLock, Thread, current_thread
from typing import Any, Callable, Protocol, cast
from uuid import uuid4

from rag_agentic.application.system_setting_resolver import (
    SystemSettingResolver,
    SystemSettingStore,
)
from rag_agentic.application.system_setting_registry import (
    SYSTEM_SETTING_REGISTRY,
    SettingSpec,
    encode_setting_value,
    validate_setting_update,
)
from rag_agentic.models.embedding_concurrency import set_global_limit
from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.sandbox.effective_config import set_docker_backend_enabled


logger = logging.getLogger(__name__)
LEGACY_REMOVED_SETTING_KEY = "asynq.concurrency"
SYSTEM_SETTING_CHANGED_CHANNEL = "weknora:system_settings:changed"
_UNSET = object()


class SystemSettingRepository(SystemSettingStore, Protocol):
    def list(self) -> list[dict[str, object]]: ...


@dataclass(frozen=True, slots=True)
class SystemSettingAuditEvent:
    tenant_id: int
    actor_user_id: str
    actor_role: str
    action: str
    target_type: str
    target_id: str
    outcome: str
    details: Mapping[str, object]


class SystemSettingAuditSink(Protocol):
    def log(self, event: SystemSettingAuditEvent) -> None: ...


class UnknownSystemSettingError(ValueError):
    """The key is absent from the in-code system setting registry."""


class SystemSettingsService:
    """Resolve and manage the platform's explicitly registered settings."""

    def __init__(
        self,
        repository: SystemSettingRepository,
        *,
        environ: Mapping[str, str] | None = None,
        audit_sink: SystemSettingAuditSink | None = None,
        registration_mode: str | None = None,
        apply_model_limit: Callable[[int], None] = set_global_limit,
        apply_ssrf_whitelist: Callable[[str], None] = set_ssrf_whitelist_from_raw,
        apply_docker_backend_enabled: Callable[[bool], None] = set_docker_backend_enabled,
        on_setting_change: Callable[[str, object], None] | None = None,
        redis_client: Any = None,
        instance_id: str | None = None,
    ) -> None:
        self._repository = repository
        self._environ = os.environ if environ is None else environ
        self._cache_lock = RLock()
        self._cache: dict[str, dict[str, object]] = {}
        self._cache_loaded = False
        self._resolver = SystemSettingResolver(
            repository, environ=self._environ, row_getter=self._get_for_resolver
        )
        self._audit_sink = audit_sink
        self._registration_mode = registration_mode
        self._apply_model_limit = apply_model_limit
        self._apply_ssrf_whitelist = apply_ssrf_whitelist
        self._apply_docker_backend_enabled = apply_docker_backend_enabled
        self._on_setting_change = on_setting_change
        self._redis = redis_client
        self._instance_id = instance_id or str(uuid4())
        self._shutdown = Event()
        self._subscriber_lock = RLock()
        self._subscriber_thread: Thread | None = None

    def preload(self) -> bool:
        """Load persisted rows and apply settings with process-wide effects."""
        try:
            rows = self._repository.list()
        except Exception:
            logger.warning("system settings preload failed", exc_info=True)
            return False
        cache = {str(row["key"]): dict(row) for row in rows}
        with self._cache_lock:
            self._cache = cache
            self._cache_loaded = True
        logger.info("system settings cache loaded %d keys", len(cache))
        for key in (
            "ssrf.whitelist",
            "model.max_concurrency",
            "sandbox.docker_enabled",
        ):
            self._dispatch_change(key)
        return True

    def subscribe_redis(self) -> bool:
        """Start one cancellable Redis subscriber; return false in lite mode."""
        if self._redis is None:
            return False
        with self._subscriber_lock:
            if self._subscriber_thread is not None and self._subscriber_thread.is_alive():
                return True
            if self._shutdown.is_set():
                return False
            self._subscriber_thread = Thread(
                target=self._run_subscriber,
                name="system-setting-subscriber",
                daemon=True,
            )
            self._subscriber_thread.start()
        return True

    def close(self, timeout: float = 2.0) -> None:
        """Stop the subscriber during application shutdown."""
        self._shutdown.set()
        with self._subscriber_lock:
            thread = self._subscriber_thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout=max(0.0, timeout))

    def _get_for_resolver(self, key: str) -> dict[str, object] | None:
        with self._cache_lock:
            if self._cache_loaded:
                row = self._cache.get(key)
                return dict(row) if row is not None else None
        return self._repository.get(key)

    def _reload(self, key: str) -> None:
        try:
            row = self._repository.get(key)
        except Exception:
            logger.warning("system setting reload failed for %s", key, exc_info=True)
            return
        with self._cache_lock:
            if row is None:
                self._cache.pop(key, None)
            else:
                self._cache[key] = dict(row)
        self._dispatch_change(key)

    def _publish_change(self, key: str) -> None:
        if self._redis is None:
            return
        payload = json.dumps({"key": key, "origin_id": self._instance_id})
        try:
            self._redis.publish(self._pubsub_channel(), payload)
        except Exception:
            logger.warning("publish system setting change failed for %s", key, exc_info=True)

    def _run_subscriber(self) -> None:
        backoff = 1.0
        while not self._shutdown.is_set():
            pubsub = None
            try:
                pubsub = self._redis.pubsub()
                pubsub.subscribe(self._pubsub_channel())
                message = pubsub.get_message(
                    ignore_subscribe_messages=False, timeout=1.0
                )
                if not message or message.get("type") != "subscribe":
                    raise ConnectionError("Redis system settings subscription was not acknowledged")
                backoff = 1.0
                while not self._shutdown.is_set():
                    message = pubsub.get_message(
                        ignore_subscribe_messages=True, timeout=1.0
                    )
                    if message is None or message.get("type") != "message":
                        continue
                    try:
                        data = message.get("data")
                        if isinstance(data, bytes):
                            data = data.decode("utf-8")
                        payload = json.loads(data)
                        key = payload.get("key")
                        if (
                            payload.get("origin_id") != self._instance_id
                            and isinstance(key, str)
                            and key
                        ):
                            self._reload(key)
                    except (TypeError, ValueError, AttributeError, UnicodeDecodeError):
                        logger.warning("ignore malformed system setting change payload")
            except Exception:
                if not self._shutdown.is_set():
                    logger.warning("system setting Redis subscriber disconnected", exc_info=True)
                    self._shutdown.wait(backoff)
                    backoff = min(backoff * 2, 30.0)
            finally:
                if pubsub is not None:
                    try:
                        pubsub.close()
                    except Exception:
                        pass

    def _pubsub_channel(self) -> str:
        namespace = self._environ.get("WEKNORA_REDIS_NAMESPACE", "").strip()
        return f"{SYSTEM_SETTING_CHANGED_CHANNEL}:{namespace}" if namespace else SYSTEM_SETTING_CHANGED_CHANNEL

    def resolve(self, key: str) -> object:
        spec = self._spec(key)
        default = self._default_value(spec)
        if key == "auth.registration_mode" and self._registration_mode:
            default = self._registration_mode.strip() or default
        if spec.value_type == "int":
            return self._resolver.get_int(key, spec.env_name, default)
        if spec.value_type == "string":
            return self._resolver.get_string(key, spec.env_name, default)
        if spec.value_type == "bool":
            return self._resolver.get_bool(key, spec.env_name, default)
        if spec.value_type == "string_list":
            return self._resolver.get_string_list(key, spec.env_name, default)
        raise ValueError(f"unsupported system setting type: {spec.value_type}")

    def list(self) -> list[dict[str, object]]:
        rows = self._repository.list()
        by_key = {str(row["key"]): dict(row) for row in rows}
        by_key.pop(LEGACY_REMOVED_SETTING_KEY, None)
        result: list[dict[str, object]] = []

        for key in sorted(SYSTEM_SETTING_REGISTRY):
            spec = SYSTEM_SETTING_REGISTRY[key]
            row = by_key.pop(key, None)
            if row is None:
                row = self._virtual_row(key, spec)
            else:
                self._attach_enum(row, spec)
                if self._is_bootstrap_default(key, row, spec):
                    row["value"] = self._fallback_value(key, spec)
            result.append(row)

        result.extend(by_key[key] for key in sorted(by_key))
        return result

    def get(self, key: str) -> dict[str, object]:
        spec = self._spec(key)
        row = self._repository.get(key)
        if row is None:
            return self._virtual_row(key, spec)
        result = dict(row)
        self._attach_enum(result, spec)
        if self._is_bootstrap_default(key, result, spec):
            result["value"] = self._fallback_value(key, spec)
        return result

    def update(
        self, key: str, raw_value: object, *, actor_id: str = ""
    ) -> dict[str, object]:
        spec = self._spec(key)
        value = validate_setting_update(key, raw_value)
        try:
            previous = self._repository.get(key)
        except Exception:
            previous = None

        if previous is None:
            category = spec.category or "general"
            description = spec.description
            is_secret = False
            requires_restart = spec.requires_restart
            old_value = None
        else:
            category = str(previous.get("category") or "")
            description = str(previous.get("description") or "")
            is_secret = bool(previous.get("is_secret", False))
            requires_restart = bool(previous.get("requires_restart", False))
            old_value = previous.get("value")

        row: dict[str, object] = {
            "id": 0,
            "key": key,
            "value": value,
            "value_type": spec.value_type,
            "category": category,
            "description": description,
            "is_secret": is_secret,
            "requires_restart": requires_restart,
            "last_modified_by": actor_id,
            "created_at": datetime.min.replace(tzinfo=timezone.utc),
            "updated_at": datetime.min.replace(tzinfo=timezone.utc),
        }
        self._repository.upsert(row)
        try:
            persisted = self._repository.get(key)
        except Exception:
            persisted = None
        result = dict(persisted) if persisted is not None else row
        self._attach_enum(result, spec)
        with self._cache_lock:
            self._cache[key] = dict(result)

        self._dispatch_change(key, result["value"])
        self._publish_change(key)
        self._emit_audit(key, spec.value_type, actor_id, old_value, value)
        return result

    def reset(self, key: str, *, actor_id: str = "") -> bool:
        spec = self._spec(key)
        try:
            previous = self._repository.get(key)
        except Exception:
            previous = None
        deleted = self._repository.delete(key)
        with self._cache_lock:
            self._cache.pop(key, None)
        self._dispatch_change(key)
        self._publish_change(key)
        if deleted and previous is not None:
            self._emit_audit(
                key, spec.value_type, actor_id, previous.get("value"), None
            )
        return deleted

    def _fallback_value(self, key: str, spec: SettingSpec) -> object:
        if key == "auth.registration_mode" and self._registration_mode:
            return self._registration_mode.strip() or spec.default
        default = self._default_value(spec)
        raw = self._environ.get(spec.env_name, "").strip() if spec.env_name else ""
        if raw:
            try:
                if spec.value_type == "bool":
                    normalized = raw.lower()
                    if normalized in {"1", "t", "true"}:
                        return True
                    if normalized in {"0", "f", "false"}:
                        return False
                    raise ValueError("invalid bool")
                return encode_setting_value(spec.value_type, raw)
            except ValueError:
                pass
        return default

    @staticmethod
    def _default_value(spec: SettingSpec) -> object:
        if spec.value_type == "string_list":
            return list(spec.default) if isinstance(spec.default, tuple) else []
        return spec.default

    def _virtual_row(self, key: str, spec: SettingSpec) -> dict[str, object]:
        row: dict[str, object] = {
            "id": 0,
            "key": key,
            "value": self._fallback_value(key, spec),
            "value_type": spec.value_type,
            "category": spec.category or "general",
            "description": spec.description,
            "is_secret": False,
            "requires_restart": spec.requires_restart,
            "last_modified_by": "",
            "created_at": datetime.min.replace(tzinfo=timezone.utc),
            "updated_at": datetime.min.replace(tzinfo=timezone.utc),
        }
        self._attach_enum(row, spec)
        return row

    @staticmethod
    def _attach_enum(row: dict[str, object], spec: SettingSpec) -> None:
        if spec.enum:
            row["enum"] = list(spec.enum)
        else:
            row.pop("enum", None)

    def _dispatch_change(self, key: str, updated_value: object = _UNSET) -> None:
        try:
            value = self.resolve(key) if updated_value is _UNSET else updated_value
            if key == "model.max_concurrency":
                self._apply_model_limit(int(value))
            elif key == "ssrf.whitelist":
                merged = ",".join(cast(list[str], value))
                extra = self._environ.get("SSRF_WHITELIST_EXTRA", "").strip()
                if extra:
                    merged = f"{merged},{extra}" if merged else extra
                self._apply_ssrf_whitelist(merged)
            elif key == "sandbox.docker_enabled":
                self._apply_docker_backend_enabled(bool(value))
            if self._on_setting_change is not None:
                self._on_setting_change(key, value)
        except Exception:
            logger.exception("system setting runtime apply failed for %s", key)

    def _emit_audit(
        self,
        key: str,
        value_type: str,
        actor_id: str,
        old_value: object,
        new_value: object,
    ) -> None:
        if self._audit_sink is None:
            return
        event = SystemSettingAuditEvent(
            tenant_id=0,
            actor_user_id=actor_id,
            actor_role="system_admin",
            action="system.setting_changed",
            target_type="system_setting",
            target_id=key,
            outcome="success",
            details={
                "key": key,
                "value_type": value_type,
                "old_value": old_value,
                "new_value": new_value,
            },
        )
        try:
            self._audit_sink.log(event)
        except Exception:
            logger.exception("system setting audit write failed for %s", key)

    @staticmethod
    def _spec(key: str) -> SettingSpec:
        spec = SYSTEM_SETTING_REGISTRY.get(key)
        if spec is None:
            raise UnknownSystemSettingError(f"unknown setting key {key!r}")
        return spec

    @staticmethod
    def _is_bootstrap_default(
        key: str, row: Mapping[str, object], spec: SettingSpec
    ) -> bool:
        if str(row.get("last_modified_by") or "").strip():
            return False
        stored = row.get("value")
        default = spec.default
        if isinstance(default, tuple):
            default = list(default)
        if isinstance(stored, list) and isinstance(default, list):
            return stored == default
        return type(stored) is type(default) and stored == default


__all__ = [
    "SystemSettingAuditEvent",
    "SystemSettingAuditSink",
    "SystemSettingsService",
    "UnknownSystemSettingError",
]
