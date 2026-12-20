from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import fakeredis
import pytest

from rag_agentic.models.embedding_concurrency import (
    EmbeddingRuntimeStat,
    configure_governor,
    runtime_stats,
)
from rag_agentic.models.redis_limiter import RedisModelLimiter, RedisRuntimeStatsError


def _limiter(*, ttl=1.0, poll=0.01):
    client = fakeredis.FakeRedis(decode_responses=True)
    return RedisModelLimiter(client, lease_ttl=ttl, poll_interval=poll), client


def test_redis_limiter_caps_concurrency_and_releases_waiter():
    limiter, client = _limiter()
    key = "model-a"
    release_one = limiter.acquire(key, 2)
    release_two = limiter.acquire(key, 2)
    assert client.zcard(limiter.redis_key(key)) == 2

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(limiter.acquire, key, 2)
        time.sleep(0.04)
        assert not waiter.done()
        assert limiter.runtime_stats()[0].waiting == 1
        release_one()
        release_three = waiter.result(timeout=1)

    assert client.zcard(limiter.redis_key(key)) == 2
    release_two()
    release_three()
    assert client.zcard(limiter.redis_key(key)) == 0


def test_redis_limiter_reclaims_expired_lease():
    limiter, client = _limiter()
    key = "expired"
    client.zadd(limiter.redis_key(key), {"dead-holder": int(time.time() * 1000) - 1000})

    release = limiter.acquire(key, 1)

    assert client.zcard(limiter.redis_key(key)) == 1
    assert client.zscore(limiter.redis_key(key), "dead-holder") is None
    release()


def test_redis_limiter_keeps_model_budgets_independent():
    limiter, client = _limiter()
    first = limiter.acquire("model-a", 1)
    second = limiter.acquire("model-b", 1)

    try:
        assert client.zcard(limiter.redis_key("model-a")) == 1
        assert client.zcard(limiter.redis_key("model-b")) == 1
    finally:
        first()
        second()


def test_redis_limiter_cancelled_wait_fails_open():
    limiter, _client = _limiter()
    held = limiter.acquire("model", 1)
    cancelled = Event()

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(limiter.acquire, "model", 1, cancellation_event=cancelled)
        time.sleep(0.04)
        cancelled.set()
        release = waiter.result(timeout=1)

    try:
        assert callable(release)
    finally:
        held()
        release()


def test_redis_limiter_fails_open_for_disabled_inputs_and_backend_errors():
    limiter, _client = _limiter()
    assert callable(limiter.acquire("", 2))
    assert callable(limiter.acquire("model", 0))
    assert callable(RedisModelLimiter(None).acquire("model", 1))

    class BrokenClient:
        def eval(self, *_args):
            raise ConnectionError("redis unavailable")

    assert callable(RedisModelLimiter(BrokenClient()).acquire("model", 1))


def test_redis_limiter_fails_open_for_invalid_acquire_response():
    class MalformedClient:
        def eval(self, *_args):
            return "not-an-integer"

    release = RedisModelLimiter(MalformedClient()).acquire("model", 1)
    assert callable(release)
    release()


def test_redis_limiter_heartbeat_renews_member_and_key_ttl():
    limiter, client = _limiter(ttl=0.24, poll=0.01)
    release = limiter.acquire("live", 1)
    key = limiter.redis_key("live")
    initial_score = client.zscore(key, client.zrange(key, 0, -1)[0])

    time.sleep(0.15)

    renewed_score = client.zscore(key, client.zrange(key, 0, -1)[0])
    assert renewed_score > initial_score
    assert client.pttl(key) > 240
    release()


def test_late_heartbeat_cannot_restore_released_lease():
    limiter, client = _limiter(ttl=0.18)
    key = limiter.redis_key("racing-release")
    heartbeat_started = Event()
    resume_heartbeat = Event()
    original_zadd = client.zadd

    def pause_heartbeat(name, mapping, **kwargs):
        if kwargs.get("xx") and not heartbeat_started.is_set():
            heartbeat_started.set()
            assert resume_heartbeat.wait(timeout=1)
        return original_zadd(name, mapping, **kwargs)

    client.zadd = pause_heartbeat
    release = limiter.acquire("racing-release", 1)
    assert heartbeat_started.wait(timeout=1)
    release()
    resume_heartbeat.set()
    time.sleep(0.03)
    assert client.zcard(key) == 0


def test_redis_limiter_reports_sorted_cluster_holders_and_local_waiters():
    limiter, _client = _limiter()
    limiter.set_model_name("model-b", "Bravo")
    limiter.set_model_name("model-a", "Alpha")
    release_b = limiter.acquire("model-b", 3)
    release_a = limiter.acquire("model-a", 2)
    try:
        assert limiter.runtime_stats() == [
            EmbeddingRuntimeStat("model-a", "Alpha", 1, 0, 2),
            EmbeddingRuntimeStat("model-b", "Bravo", 1, 0, 3),
        ]
    finally:
        release_b()
        release_a()


def test_redis_limiter_stats_keeps_successful_rows_when_one_model_fails():
    limiter, client = _limiter()
    limiter.set_model_name("model-a", "Alpha")
    limiter.set_model_name("model-b", "Bravo")
    release_a = limiter.acquire("model-a", 1)
    release_b = limiter.acquire("model-b", 1)
    original_zcount = client.zcount

    def partial_failure(key, minimum, maximum):
        if key.endswith("model-a"):
            raise ConnectionError("model A stats unavailable")
        return original_zcount(key, minimum, maximum)

    client.zcount = partial_failure
    try:
        with pytest.raises(RedisRuntimeStatsError) as error:
            limiter.runtime_stats()
        assert error.value.stats == [EmbeddingRuntimeStat("model-b", "Bravo", 1, 0, 1)]
        configure_governor(limiter, 1)
        stats, supported, runtime_error = runtime_stats()
        assert supported is True
        assert stats == error.value.stats
        assert isinstance(runtime_error, RedisRuntimeStatsError)
    finally:
        configure_governor(None, 0)
        release_a()
        release_b()


@pytest.mark.parametrize("key,limit", [("", 1), ("model", 0), ("model", -1)])
def test_redis_limiter_invalid_acquire_is_noop(key, limit):
    limiter, _client = _limiter()
    release = limiter.acquire(key, limit)
    assert callable(release)
    release()
