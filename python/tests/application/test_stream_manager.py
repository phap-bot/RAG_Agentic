from datetime import datetime, timezone

import fakeredis
import pytest
from redis import Redis

from rag_agentic.application.redis_stream_manager import RedisStreamManager
from rag_agentic.application.stream_manager import (
    LiveRunExistsError,
    MemoryStreamManager,
    StreamEvent,
    create_stream_manager,
)


def test_memory_stream_offsets_clamp_negative_values_and_keep_requested_high_offset():
    manager = MemoryStreamManager()
    manager.append_event("s1", "m1", StreamEvent(id="e1"))
    manager.append_event("s1", "m1", StreamEvent(id="e2"))

    events, next_offset = manager.get_events("s1", "m1", -9)
    assert [event.id for event in events] == ["e1", "e2"]
    assert next_offset == 2
    assert manager.get_events("missing", "m1", -4) == ([], 0)
    assert manager.get_events("s1", "m1", 9) == ([], 9)


def test_memory_stream_append_sets_timestamp_and_reset_keeps_steer_events():
    manager = MemoryStreamManager()
    event = StreamEvent(id="e1")
    steer = StreamEvent(id="s1")
    manager.append_event("s1", "m1", event)
    manager.append_steer_events("s1", "m1", [steer])

    assert isinstance(event.timestamp, datetime)
    assert event.timestamp.tzinfo == timezone.utc
    assert isinstance(steer.timestamp, datetime)
    manager.reset_events("s1", "m1")
    assert manager.get_events("s1", "m1", 0) == ([], 0)
    events, next_offset = manager.get_steer_events("s1", "m1", 0)
    assert [item.id for item in events] == ["s1"]
    assert next_offset == 1


def test_memory_stream_deduplicates_nonempty_steer_ids_and_merges_data():
    manager = MemoryStreamManager()
    manager.append_steer_events(
        "s1",
        "m1",
        [
            StreamEvent(id="same", data={"before": 1}),
            StreamEvent(id="same", data={"ignored": True}),
            StreamEvent(data={"empty_id": 1}),
            StreamEvent(data={"empty_id": 2}),
        ],
    )
    events, next_offset = manager.get_steer_events("s1", "m1", 0)
    assert [event.id for event in events] == ["same", "", ""]
    assert next_offset == 3
    old_data = events[0].data
    assert manager.update_steer_event_data(
        "s1", "m1", "same", {"after": 2, "before": 3}
    )
    assert old_data == {"before": 1}
    updated, _ = manager.get_steer_events("s1", "m1", 0)
    assert updated[0].data == {"before": 3, "after": 2}
    assert not manager.update_steer_event_data("s1", "m1", "missing", {"x": 1})


def test_memory_stream_does_not_delete_consumed_steer_events():
    manager = MemoryStreamManager()
    manager.append_steer_events(
        "s1",
        "m1",
        [
            StreamEvent(id="pending"),
            StreamEvent(id="consumed", data={"consumed": True}),
        ],
    )

    assert manager.delete_steer_event("s1", "m1", "pending")
    assert not manager.delete_steer_event("s1", "m1", "consumed")
    assert not manager.delete_steer_event("s1", "m1", "missing")
    events, _ = manager.get_steer_events("s1", "m1", 0)
    assert [event.id for event in events] == ["consumed"]


def test_memory_stream_live_run_is_exclusive_and_clear_is_compare_and_set():
    manager = MemoryStreamManager()
    manager.set_live_run("s1", "assistant-1", "request-1")
    manager.set_live_run("s1", "assistant-1", "request-2")
    assert manager.get_live_run("s1") == ("assistant-1", "request-2")
    with pytest.raises(LiveRunExistsError, match="session already has a live run"):
        manager.set_live_run("s1", "assistant-2", "request-3")

    manager.clear_live_run("s1", "assistant-2")
    assert manager.get_live_run("s1") == ("assistant-1", "request-2")
    manager.claim_live_run("s1", "assistant-2", "request-3")
    manager.clear_live_run("s1", "assistant-1")
    assert manager.get_live_run("s1") == ("assistant-2", "request-3")
    manager.clear_live_run("s1", "assistant-2")
    assert manager.get_live_run("s1") == ("", "")


def test_memory_stream_drop_removes_event_and_steer_buffers_and_matching_live_run():
    manager = MemoryStreamManager()
    manager.append_event("s1", "m1", StreamEvent(id="e1"))
    manager.append_steer_events("s1", "m1", [StreamEvent(id="s1")])
    manager.set_live_run("s1", "m1", "request-1")

    manager.drop_message_streams("s1", ["m1"])

    assert manager.get_events("s1", "m1", 0) == ([], 0)
    assert manager.get_steer_events("s1", "m1", 0) == ([], 0)
    assert manager.get_live_run("s1") == ("", "")


def test_stream_factory_prefers_memory_when_unconfigured_and_honors_explicit_memory():
    redis_client = fakeredis.FakeRedis()

    assert isinstance(create_stream_manager(environ={}), MemoryStreamManager)
    manager = create_stream_manager(
        redis_client=redis_client, environ={"STREAM_MANAGER_TYPE": "memory"}
    )
    assert isinstance(manager, MemoryStreamManager)


def test_stream_factory_uses_shared_redis_client_and_unknown_mode_falls_back_to_memory():
    redis_client = fakeredis.FakeRedis()
    manager = create_stream_manager(redis_client=redis_client, environ={})
    assert isinstance(manager, RedisStreamManager)
    assert manager.client is redis_client
    assert not manager.owns_client
    assert isinstance(
        create_stream_manager(environ={"STREAM_MANAGER_TYPE": "unexpected"}),
        MemoryStreamManager,
    )


def test_stream_factory_requires_address_for_explicit_redis_without_client():
    with pytest.raises(ValueError, match="REDIS_ADDR is required"):
        create_stream_manager(environ={"STREAM_MANAGER_TYPE": "redis"})


def test_stream_factory_enables_verified_tls_with_optional_insecure_override(
    monkeypatch,
):
    captured = []
    client = fakeredis.FakeRedis()

    def fake_from_url(_cls, url, **options):
        captured.append((url, options))
        return client

    monkeypatch.setattr(Redis, "from_url", classmethod(fake_from_url))
    manager = create_stream_manager(
        environ={"REDIS_ADDR": "cache.internal:6379", "REDIS_USE_TLS": " TRUE "}
    )
    assert isinstance(manager, RedisStreamManager)
    assert captured[0][0] == "redis://cache.internal:6379"
    assert captured[0][1]["ssl"] is True
    assert captured[0][1]["ssl_check_hostname"] is True

    create_stream_manager(
        environ={
            "REDIS_ADDR": "cache.internal:6379",
            "REDIS_USE_TLS": "true",
            "REDIS_TLS_INSECURE_SKIP_VERIFY": "true",
        }
    )
    assert captured[1][1]["ssl_check_hostname"] is False
