import json
from concurrent.futures import ThreadPoolExecutor

import fakeredis
import pytest

from rag_agentic.application.redis_stream_manager import RedisStreamManager
from rag_agentic.application.stream_manager import LiveRunExistsError, StreamEvent
from rag_agentic.models.api import TokenUsage


def _manager(ttl_seconds=3600):
    client = fakeredis.FakeRedis(decode_responses=True)
    return RedisStreamManager(
        client, prefix="test:stream", ttl_seconds=ttl_seconds
    ), client


def test_redis_stream_append_read_offsets_reset_and_timestamp():
    manager, _client = _manager()
    first = StreamEvent(id="e1", type="thinking", content="hello")
    second = StreamEvent(id="e2", type="answer", content="world", done=True)
    manager.append_event("s1", "m1", first)
    manager.append_event("s1", "m1", second)

    events, next_offset = manager.get_events("s1", "m1", 0)
    assert [(event.id, event.type, event.content, event.done) for event in events] == [
        ("e1", "thinking", "hello", False),
        ("e2", "answer", "world", True),
    ]
    assert next_offset == 2
    assert first.timestamp is not None
    assert manager.get_events("s1", "m1", 1)[1] == 2
    manager.reset_events("s1", "m1")
    assert manager.get_events("s1", "m1", 0) == ([], 0)


def test_redis_stream_skip_invalid_payload_but_advance_offset_by_raw_entries():
    manager, client = _manager()
    key = manager._key("s1", "m1")
    client.rpush(
        key,
        "not-json",
        "[]",
        json.dumps({"id": "good", "type": "answer", "content": "ok"}),
    )

    events, next_offset = manager.get_events("s1", "m1", 0)

    assert [event.id for event in events] == ["good"]
    assert next_offset == 3


def test_redis_stream_preserves_redis_negative_offset_semantics():
    manager, _client = _manager()
    for event_id in ("e1", "e2", "e3"):
        manager.append_event("s1", "m1", StreamEvent(id=event_id))

    events, next_offset = manager.get_events("s1", "m1", -1)

    assert [event.id for event in events] == ["e3"]
    assert next_offset == 0


def test_redis_stream_steer_dedup_merge_delete_and_reset_isolation():
    manager, _client = _manager()
    manager.append_steer_events(
        "s1",
        "m1",
        [
            StreamEvent(id="same", data={"before": 1}),
            StreamEvent(id="same", data={"ignored": True}),
        ],
    )
    events, offset = manager.get_steer_events("s1", "m1", 0)
    assert [event.id for event in events] == ["same"]
    assert offset == 1
    assert manager.update_steer_event_data("s1", "m1", "same", {"after": 2})
    assert manager.get_steer_events("s1", "m1", 0)[0][0].data == {
        "before": 1,
        "after": 2,
    }
    manager.append_event("s1", "m1", StreamEvent(id="e1"))
    manager.reset_events("s1", "m1")
    assert manager.get_steer_events("s1", "m1", 0)[0][0].id == "same"
    assert manager.delete_steer_event("s1", "m1", "same")
    assert not manager.delete_steer_event("s1", "m1", "same")


def test_redis_stream_does_not_delete_consumed_steer_and_handles_missing_ids():
    manager, _client = _manager()
    manager.append_steer_events(
        "s1", "m1", [StreamEvent(id="consumed", data={"consumed": True})]
    )

    assert not manager.delete_steer_event("s1", "m1", "consumed")
    assert not manager.update_steer_event_data("s1", "m1", "missing", {"x": 1})
    assert not manager.delete_steer_event("s1", "m1", "missing")


def test_redis_stream_live_run_exclusive_claim_and_compare_and_set_clear():
    manager, _client = _manager()
    manager.set_live_run("s1", "assistant-1", "request-1")
    manager.set_live_run("s1", "assistant-1", "request-2")
    assert manager.get_live_run("s1") == ("assistant-1", "request-1")
    with pytest.raises(LiveRunExistsError):
        manager.set_live_run("s1", "assistant-2", "request-3")
    manager.clear_live_run("s1", "assistant-2")
    assert manager.get_live_run("s1") == ("assistant-1", "request-1")
    manager.claim_live_run("s1", "assistant-2", "request-3")
    manager.clear_live_run("s1", "assistant-1")
    assert manager.get_live_run("s1") == ("assistant-2", "request-3")
    manager.clear_live_run("s1", "assistant-2")
    assert manager.get_live_run("s1") == ("", "")


def test_redis_stream_drop_clears_message_buffers_and_matching_live_run():
    manager, client = _manager()
    manager.append_event("s1", "m1", StreamEvent(id="e1"))
    manager.append_steer_events("s1", "m1", [StreamEvent(id="s1")])
    manager.set_live_run("s1", "m1", "request-1")

    manager.drop_message_streams("s1", ["m1"])

    assert manager.get_events("s1", "m1", 0) == ([], 0)
    assert manager.get_steer_events("s1", "m1", 0) == ([], 0)
    assert manager.get_live_run("s1") == ("", "")
    assert client.get(manager._live_run_key("s1")) is None


def test_redis_stream_concurrent_steer_appends_deduplicate_ids_atomically():
    manager, _client = _manager()
    event = StreamEvent(id="same-client-id", data={"delivery": "after"})
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(
            executor.map(
                lambda _index: manager.append_steer_events("s1", "m1", [event]),
                range(8),
            )
        )

    events, offset = manager.get_steer_events("s1", "m1", 0)
    assert len(events) == 1
    assert offset == 1
    assert events[0].data == {"delivery": "after"}


def test_redis_stream_refreshes_live_run_ttl_on_append_and_poll():
    manager, client = _manager(ttl_seconds=3600)
    manager.set_live_run("s1", "m1", "request-1")
    live_key = manager._live_run_key("s1")
    client.expire(live_key, 5)
    manager.append_event("s1", "m1", StreamEvent(id="e1"))
    assert client.ttl(live_key) > 3000

    client.expire(live_key, 5)
    manager.get_events("s1", "m1", 0)
    assert client.ttl(live_key) > 3000

    client.expire(live_key, 5)
    manager.append_steer_events("s1", "m1", [StreamEvent(id="s1")])
    assert client.ttl(live_key) > 3000


def test_redis_stream_rejects_corrupt_live_run_marker_and_restores_usage_type():
    manager, client = _manager()
    client.set(manager._live_run_key("s1"), "not-json")
    with pytest.raises(RuntimeError, match="failed to decode live run marker"):
        manager.get_live_run("s1")

    manager.append_event(
        "s2",
        "m2",
        StreamEvent(id="e1", usage=TokenUsage(prompt_tokens=7)),
    )
    event = manager.get_events("s2", "m2", 0)[0][0]
    assert event.usage is not None
    assert event.usage.prompt_tokens == 7
