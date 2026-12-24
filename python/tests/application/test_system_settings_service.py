from datetime import datetime, timezone
from queue import Empty, Queue
from threading import Event
import time

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.system_setting_registry import SYSTEM_SETTING_REGISTRY
from rag_agentic.application.repository.system_setting import (
    SQLSystemSettingRepository,
    metadata,
)
from rag_agentic.application.system_settings_service import (
    SystemSettingAuditEvent,
    SystemSettingsService,
    UnknownSystemSettingError,
)
from rag_agentic.sandbox.effective_config import (
    clear_docker_backend_enabled_override,
    docker_backend_enabled,
)


class MemorySettingsRepository:
    def __init__(self, rows=()):
        self.rows = {row["key"]: dict(row) for row in rows}
        self.fail_readback = False

    def get(self, key):
        if self.fail_readback:
            raise ConnectionError("read unavailable")
        row = self.rows.get(key)
        return dict(row) if row is not None else None

    def list(self):
        return [dict(row) for row in self.rows.values()]

    def upsert(self, setting):
        previous = self.rows.get(setting["key"], {})
        self.rows[setting["key"]] = {
            **previous,
            **dict(setting),
        }

    def delete(self, key):
        return self.rows.pop(key, None) is not None


class FakePubSub:
    def __init__(self, redis):
        self.redis = redis
        self.messages = Queue()
        self.closed = False

    def subscribe(self, channel):
        self.redis.add_subscriber(channel, self)
        self.messages.put({"type": "subscribe", "channel": channel})

    def get_message(self, *, ignore_subscribe_messages=True, timeout=0.0):
        try:
            message = self.messages.get(timeout=timeout)
        except Empty:
            return None
        if ignore_subscribe_messages and message.get("type") == "subscribe":
            return None
        return message

    def close(self):
        self.closed = True


class FakeRedis:
    def __init__(self):
        self.subscribers = {}
        self.ready = Event()

    def pubsub(self):
        return FakePubSub(self)

    def add_subscriber(self, channel, subscriber):
        self.subscribers.setdefault(channel, []).append(subscriber)
        self.ready.set()

    def publish(self, channel, payload):
        for subscriber in self.subscribers.get(channel, []):
            subscriber.messages.put(
                {"type": "message", "channel": channel, "data": payload}
            )


def test_list_includes_virtual_settings_and_preserves_unknown_rows():
    repository = MemorySettingsRepository(
        [
            {
                "key": "tenant.max_owned_per_user",
                "value": 10,
                "value_type": "int",
                "category": "tenant",
                "last_modified_by": "",
            },
            {"key": "unknown.setting", "value": "raw"},
            {"key": "asynq.concurrency", "value": 20},
        ]
    )
    service = SystemSettingsService(
        repository,
        environ={"WEKNORA_TENANT_MAX_OWNED_PER_USER": "14"},
    )

    rows = service.list()
    by_key = {row["key"]: row for row in rows}

    assert len([key for key in by_key if key in SYSTEM_SETTING_REGISTRY]) == 19
    assert by_key["tenant.max_owned_per_user"]["value"] == 14
    assert by_key["auth.registration_mode"]["enum"] == [
        "self_serve",
        "invite_register",
        "invite_only",
    ]
    assert "unknown.setting" in by_key
    assert "asynq.concurrency" not in by_key
    assert [row["key"] for row in rows[:19]] == sorted(SYSTEM_SETTING_REGISTRY)


def test_get_returns_virtual_fallback_and_rejects_unregistered_key():
    service = SystemSettingsService(
        MemorySettingsRepository(),
        environ={
            "WEKNORA_AUTH_COMPLEX_PASSWORD_ENABLED": "true",
            "WEKNORA_TENANT_MAX_OWNED_PER_USER": " 14 ",
            "SSRF_WHITELIST": " one.example, two.example ",
        },
        registration_mode="invite_only",
    )

    assert service.get("auth.complex_password_enabled")["value"] is True
    assert service.get("tenant.max_owned_per_user")["value"] == 14
    assert service.get("ssrf.whitelist")["value"] == [
        "one.example",
        "two.example",
    ]
    registration = service.get("auth.registration_mode")
    assert registration["value"] == "invite_only"
    assert registration["id"] == 0
    assert registration["created_at"] == datetime.min.replace(tzinfo=timezone.utc)
    assert registration["updated_at"] == datetime.min.replace(tzinfo=timezone.utc)
    with pytest.raises(UnknownSystemSettingError, match="unknown setting"):
        service.get("anything.goes")


def test_update_preserves_existing_ui_metadata_and_emits_audit():
    repository = MemorySettingsRepository(
        [
            {
                "key": "auth.registration_mode",
                "value": "self_serve",
                "value_type": "string",
                "category": "auth-custom",
                "description": "operator copy",
                "is_secret": True,
                "requires_restart": True,
                "last_modified_by": "old-admin",
            }
        ]
    )
    events = []

    class AuditSink:
        def log(self, event):
            events.append(event)

    service = SystemSettingsService(repository, audit_sink=AuditSink())
    updated = service.update(
        "auth.registration_mode", "invite_only", actor_id="new-admin"
    )

    assert updated["value"] == "invite_only"
    assert updated["enum"] == ["self_serve", "invite_register", "invite_only"]
    assert updated["category"] == "auth-custom"
    assert updated["description"] == "operator copy"
    assert updated["is_secret"] is True
    assert updated["requires_restart"] is True
    assert updated["last_modified_by"] == "new-admin"
    assert len(events) == 1
    assert isinstance(events[0], SystemSettingAuditEvent)
    assert events[0].actor_user_id == "new-admin"
    assert events[0].details == {
        "key": "auth.registration_mode",
        "value_type": "string",
        "old_value": "self_serve",
        "new_value": "invite_only",
    }


def test_update_uses_registry_metadata_on_first_write_and_survives_readback_failure():
    repository = MemorySettingsRepository()
    repository.fail_readback = True
    service = SystemSettingsService(repository)

    row = service.update("model.max_concurrency", 12, actor_id="operator")
    spec = SYSTEM_SETTING_REGISTRY["model.max_concurrency"]

    assert row["value"] == 12
    assert row["category"] == spec.category
    assert row["description"] == spec.description
    assert row["requires_restart"] is False
    assert "enum" not in row


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("unknown.key", 1),
        ("auth.registration_mode", "other"),
        ("asynq.core_concurrency", 0),
        ("ssrf.whitelist", ["bad.*.example"]),
    ],
)
def test_update_rejects_invalid_values_without_writing(key, value):
    repository = MemorySettingsRepository()
    service = SystemSettingsService(repository)

    with pytest.raises(ValueError):
        service.update(key, value)
    assert repository.rows == {}


def test_reset_is_idempotent_and_audits_only_actual_deletions():
    events = []

    class AuditSink:
        def log(self, event):
            events.append(event)

    repository = MemorySettingsRepository(
        [{"key": "tenant.max_owned_per_user", "value": 3}]
    )
    service = SystemSettingsService(repository, audit_sink=AuditSink())

    assert service.reset("tenant.max_owned_per_user", actor_id="operator") is True
    assert service.reset("tenant.max_owned_per_user", actor_id="operator") is False
    assert "tenant.max_owned_per_user" not in repository.rows
    assert len(events) == 1
    assert events[0].details["old_value"] == 3
    assert events[0].details["new_value"] is None


def test_update_applies_live_model_and_ssrf_side_effects():
    repository = MemorySettingsRepository()
    applied_limits = []
    applied_whitelists = []
    service = SystemSettingsService(
        repository,
        environ={"SSRF_WHITELIST_EXTRA": "internal.example"},
        apply_model_limit=applied_limits.append,
        apply_ssrf_whitelist=applied_whitelists.append,
    )

    service.update("model.max_concurrency", 11)
    service.update("ssrf.whitelist", ["public.example"])

    assert applied_limits == [11]
    assert applied_whitelists == ["public.example,internal.example"]


def test_audit_failure_does_not_fail_system_setting_update(caplog):
    class BrokenAuditSink:
        def log(self, _event):
            raise RuntimeError("audit unavailable")

    repository = MemorySettingsRepository()
    service = SystemSettingsService(repository, audit_sink=BrokenAuditSink())

    row = service.update("auth.registration_mode", "invite_register")

    assert row["value"] == "invite_register"
    assert "system setting audit write failed" in caplog.text


def test_system_settings_service_roundtrips_through_sql_repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = SQLSystemSettingRepository(sessionmaker(bind=engine))
    service = SystemSettingsService(repository)
    try:
        updated = service.update(
            "tenant.max_owned_per_user", 15, actor_id="system-admin"
        )
        persisted = service.get("tenant.max_owned_per_user")

        assert updated["value"] == 15
        assert persisted["value"] == 15
        assert persisted["last_modified_by"] == "system-admin"
        assert service.resolve("tenant.max_owned_per_user") == 15
        service.reset("tenant.max_owned_per_user")
        assert service.resolve("tenant.max_owned_per_user") == 10
    finally:
        service.close()
        engine.dispose()


def test_preload_makes_cache_authoritative_until_reload():
    repository = MemorySettingsRepository(
        [{"key": "tenant.max_owned_per_user", "value": 3, "last_modified_by": "admin"}]
    )
    service = SystemSettingsService(repository)
    try:
        assert service.preload() is True
        repository.rows["tenant.max_owned_per_user"]["value"] = 5
        assert service.resolve("tenant.max_owned_per_user") == 3

        service._reload("tenant.max_owned_per_user")
        assert service.resolve("tenant.max_owned_per_user") == 5
    finally:
        service.close()


def test_failed_preload_keeps_database_fallback_active():
    class BrokenListRepository(MemorySettingsRepository):
        def list(self):
            raise ConnectionError("database unavailable")

    repository = BrokenListRepository(
        [{"key": "tenant.max_owned_per_user", "value": 6, "last_modified_by": "admin"}]
    )
    service = SystemSettingsService(repository)
    assert service.preload() is False
    assert service.resolve("tenant.max_owned_per_user") == 6


def test_redis_pubsub_refreshes_peer_cache_and_stops_cleanly():
    repository = MemorySettingsRepository(
        [{"key": "tenant.max_owned_per_user", "value": 4, "last_modified_by": "admin"}]
    )
    redis_client = FakeRedis()
    peer = SystemSettingsService(
        repository,
        redis_client=redis_client,
        instance_id="peer-instance",
        environ={"WEKNORA_REDIS_NAMESPACE": "test"},
    )
    writer = SystemSettingsService(
        repository,
        redis_client=redis_client,
        instance_id="writer-instance",
        environ={"WEKNORA_REDIS_NAMESPACE": "test"},
        apply_model_limit=lambda _limit: None,
        apply_ssrf_whitelist=lambda _raw: None,
    )
    try:
        assert peer.preload() is True
        assert peer.resolve("tenant.max_owned_per_user") == 4
        assert peer.subscribe_redis() is True
        assert redis_client.ready.wait(1)

        writer.update("tenant.max_owned_per_user", 9)

        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if peer.resolve("tenant.max_owned_per_user") == 9:
                break
            time.sleep(0.01)
        assert peer.resolve("tenant.max_owned_per_user") == 9
    finally:
        peer.close()
        writer.close()
    assert peer._subscriber_thread is not None
    assert not peer._subscriber_thread.is_alive()


def test_docker_setting_preload_update_and_reset_apply_runtime_gate():
    clear_docker_backend_enabled_override()
    repository = MemorySettingsRepository(
        [{"key": "sandbox.docker_enabled", "value": False, "last_modified_by": "admin"}]
    )
    service = SystemSettingsService(
        repository,
        environ={"WEKNORA_SANDBOX_DOCKER_ENABLED": "true"},
    )
    try:
        assert service.preload() is True
        assert not docker_backend_enabled()  # database setting takes priority over env
        service.update("sandbox.docker_enabled", True)
        assert docker_backend_enabled()
        service.reset("sandbox.docker_enabled")
        assert docker_backend_enabled()  # reset falls back to the deployment env
    finally:
        service.close()
        clear_docker_backend_enabled_override()
