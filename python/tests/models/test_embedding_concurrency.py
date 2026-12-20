from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event, Lock
import time

import pytest

from rag_agentic.models.batch_embedding import BatchEmbedder
from rag_agentic.models.embedding_concurrency import (
    ConcurrencyEmbedder,
    EmbeddingRuntimeStat,
    LocalModelLimiter,
    apply_model_max_concurrency,
    background_task,
    configure_governor,
    initialize_model_governor,
    runtime_stats,
    set_global_limit,
)


class CountingEmbedder:
    def __init__(self, name="embed", model_id="model-1", *, hold=None):
        self.name = name
        self.model_id = model_id
        self.hold = hold
        self.entered = Event()
        self.release = Event()
        self.lock = Lock()
        self.active = 0
        self.max_active = 0

    def embed(self, text, *, cancellation_event=None):
        return self.batch_embed([text], cancellation_event=cancellation_event)[0]

    def batch_embed(self, texts, *, cancellation_event=None):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            if self.hold is not None:
                while not self.release.wait(0.005):
                    if cancellation_event is not None and cancellation_event.is_set():
                        raise RuntimeError("provider request canceled")
            else:
                time.sleep(0.005)
            return [[float(len(text))] for text in texts]
        finally:
            with self.lock:
                self.active -= 1

    def get_model_name(self):
        return self.name

    def get_model_id(self):
        return self.model_id

    def get_dimensions(self):
        return 1


@pytest.fixture(autouse=True)
def reset_governor():
    configure_governor(None, 0)
    yield
    configure_governor(None, 0)


def _in_background(pool, callback, *args, **kwargs):
    context = copy_context()
    return pool.submit(context.run, callback, *args, **kwargs)


def test_gate_only_limits_background_calls_and_release_is_idempotent():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    model = CountingEmbedder(hold=True)
    wrapped = ConcurrencyEmbedder(model)
    duplicate_release = limiter.acquire("release-check", 1)
    duplicate_release()
    duplicate_release()

    with ThreadPoolExecutor(max_workers=2) as callers:
        with background_task():
            first = _in_background(callers, wrapped.embed, "first")
            assert model.entered.wait(timeout=2)
            second = _in_background(callers, wrapped.embed, "second")
        time.sleep(0.03)
        assert model.max_active == 1
        model.release.set()
        assert first.result(timeout=2) == [5.0]
        assert second.result(timeout=2) == [6.0]

    assert model.max_active == 1
    stats, supported, error = runtime_stats()
    assert supported and error is None
    assert stats == [
        EmbeddingRuntimeStat("model-1", "embed", 0, 0, 1),
        EmbeddingRuntimeStat("release-check", "", 0, 0, 1),
    ]


def test_local_limiter_keeps_model_keys_independent():
    limiter = LocalModelLimiter()
    first = limiter.acquire("model-a", 1)
    second = limiter.acquire("model-b", 1)
    try:
        stats = limiter.runtime_stats()
        assert [(stat.model_id, stat.active) for stat in stats] == [
            ("model-a", 1),
            ("model-b", 1),
        ]
    finally:
        first()
        second()


def test_interactive_calls_bypass_the_governor():
    configure_governor(LocalModelLimiter(), 1)
    model = CountingEmbedder(hold=True)
    wrapped = ConcurrencyEmbedder(model)

    with ThreadPoolExecutor(max_workers=2) as callers:
        first = callers.submit(wrapped.embed, "one")
        second = callers.submit(wrapped.embed, "two")
        assert model.entered.wait(timeout=2)
        deadline = time.monotonic() + 2
        while model.max_active < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert model.max_active == 2
        model.release.set()
        first.result(timeout=2)
        second.result(timeout=2)


def test_per_model_limit_overrides_global_default_and_global_limit_is_dynamic():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 4)
    model = CountingEmbedder(hold=True)
    wrapped = ConcurrencyEmbedder(model, max_concurrency=2)

    with ThreadPoolExecutor(max_workers=3) as callers:
        with background_task():
            tasks = [
                _in_background(callers, wrapped.embed, str(index)) for index in range(3)
            ]
        deadline = time.monotonic() + 2
        while model.max_active < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert model.max_active == 2
        time.sleep(0.03)
        assert model.max_active == 2
        model.release.set()
        for task in tasks:
            task.result(timeout=2)

    set_global_limit(0)
    unrestricted = CountingEmbedder(hold=True, model_id="unrestricted")
    unrestricted_wrapper = ConcurrencyEmbedder(unrestricted)
    with ThreadPoolExecutor(max_workers=2) as callers:
        with background_task():
            tasks = [
                _in_background(callers, unrestricted_wrapper.embed, str(index))
                for index in range(2)
            ]
        deadline = time.monotonic() + 2
        while unrestricted.max_active < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert unrestricted.max_active == 2
        unrestricted.release.set()
        for task in tasks:
            task.result(timeout=2)


def test_cancelled_gate_fails_open_and_inner_model_observes_cancellation():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    model = CountingEmbedder(hold=True)
    wrapped = ConcurrencyEmbedder(model)
    cancel_waiter = Event()

    with ThreadPoolExecutor(max_workers=2) as callers:
        with background_task():
            first = _in_background(callers, wrapped.embed, "first")
            assert model.entered.wait(timeout=2)
            second = _in_background(
                callers,
                wrapped.embed,
                "second",
                cancellation_event=cancel_waiter,
            )
        time.sleep(0.03)
        cancel_waiter.set()
        deadline = time.monotonic() + 2
        while model.max_active < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert model.max_active == 2
        with pytest.raises(RuntimeError, match="provider request canceled"):
            second.result(timeout=2)
        model.release.set()
        first.result(timeout=2)


def test_pool_fanout_keeps_background_context_and_gates_each_provider_call(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")
    limiter = LocalModelLimiter()
    configure_governor(limiter, 2)
    model = CountingEmbedder(hold=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        wrapped = ConcurrencyEmbedder(model, pooler=BatchEmbedder(pool))
        with background_task():
            context = copy_context()
            pending = pool.submit(
                context.run,
                wrapped.batch_embed_with_pool,
                ["a", "bb", "ccc", "dddd"],
            )
            deadline = time.monotonic() + 2
            while model.max_active < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert model.max_active == 2
            time.sleep(0.03)
            assert model.max_active == 2
            model.release.set()
            assert pending.result(timeout=2) == [[1.0], [2.0], [3.0], [4.0]]


def test_pool_fanout_ignores_outer_model_override_to_keep_gate(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")
    configure_governor(LocalModelLimiter(), 1)
    model = CountingEmbedder(hold=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        wrapped = ConcurrencyEmbedder(model, pooler=BatchEmbedder(pool))
        with background_task():
            context = copy_context()
            pending = pool.submit(
                context.run,
                wrapped.batch_embed_with_pool,
                ["a", "bb"],
                model=model,
            )
            assert model.entered.wait(timeout=2)
            try:
                time.sleep(0.03)
                assert model.max_active == 1
            finally:
                model.release.set()
            assert pending.result(timeout=2) == [[1.0], [2.0]]


def test_gate_fails_open_when_limiter_raises():
    class BrokenLimiter:
        def acquire(self, _key, _limit, *, cancellation_event=None):
            raise ConnectionError("limiter unavailable")

    model = CountingEmbedder()
    wrapped = ConcurrencyEmbedder(model)
    configure_governor(BrokenLimiter(), 1)

    with background_task():
        assert wrapped.embed("text") == [4.0]


def test_runtime_stats_reports_unsupported_and_backend_errors():
    assert runtime_stats() == ([], False, None)

    class BrokenStatsLimiter(LocalModelLimiter):
        def runtime_stats(self):
            raise ConnectionError("stats unavailable")

    configure_governor(BrokenStatsLimiter(), 1)
    stats, supported, error = runtime_stats()
    assert stats == []
    assert supported is True
    assert isinstance(error, ConnectionError)


def test_model_concurrency_runtime_bridge_resolves_and_applies_live_setting():
    calls = []
    setting = {"value": 7}

    def get_int(key, env_name, default):
        calls.append((key, env_name, default))
        return setting["value"]

    limiter = initialize_model_governor(settings_get_int=get_int, single_process=True)
    assert isinstance(limiter, LocalModelLimiter)
    assert calls == [("model.max_concurrency", "WEKNORA_MODEL_MAX_CONCURRENCY", 32)]

    setting["value"] = 3
    assert apply_model_max_concurrency(get_int) == 3
    model = CountingEmbedder()
    wrapped = ConcurrencyEmbedder(model)
    with background_task():
        wrapped.embed("runtime")
    stats = limiter.runtime_stats()
    assert stats[0].limit == 3


def test_model_concurrency_runtime_bridge_selects_distributed_limiter():
    import fakeredis

    from rag_agentic.models.redis_limiter import RedisModelLimiter

    limiter = initialize_model_governor(
        redis_client=fakeredis.FakeRedis(decode_responses=True),
        settings_get_int=lambda *_args: 5,
    )
    assert isinstance(limiter, RedisModelLimiter)


def test_distributed_governor_without_redis_fails_open_instead_of_becoming_local():
    from rag_agentic.models.redis_limiter import RedisModelLimiter

    limiter = initialize_model_governor(settings_get_int=lambda *_args: 4)
    assert isinstance(limiter, RedisModelLimiter)
    with background_task():
        ConcurrencyEmbedder(CountingEmbedder()).embed("fails-open")
    assert limiter.runtime_stats() == []


@pytest.mark.parametrize(
    ("env_value", "expected_limit"),
    [("9", 9), ("0", None), ("invalid", 32), (None, 32)],
)
def test_model_concurrency_startup_resolves_env_and_default(env_value, expected_limit):
    env = {} if env_value is None else {"WEKNORA_MODEL_MAX_CONCURRENCY": env_value}
    limiter = initialize_model_governor(environ=env, single_process=True)
    wrapped = ConcurrencyEmbedder(CountingEmbedder())

    with background_task():
        wrapped.embed("startup")

    stats = limiter.runtime_stats()
    if expected_limit is None:
        assert stats == []
    else:
        assert stats[0].limit == expected_limit


def test_image_embedding_methods_are_gated_and_forwarded():
    class ImageModel(CountingEmbedder):
        def accepts_images(self):
            return True

        def image_limits(self):
            return {"max_bytes": 1024}

        def batch_embed_images(self, images, *, cancellation_event=None):
            self.entered.set()
            return [[float(len(images))]]

    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    model = ImageModel()
    wrapped = ConcurrencyEmbedder(model)

    with background_task():
        assert wrapped.accepts_images() is True
        assert wrapped.image_limits() == {"max_bytes": 1024}
        assert wrapped.batch_embed_images([b"image"]) == [[1.0]]

    stats = limiter.runtime_stats()
    assert stats[0].active == 0


def test_local_limiter_tracks_waiters_and_updates_limit_for_existing_state():
    limiter = LocalModelLimiter()
    held = limiter.acquire("model", 1)
    started = Event()

    def wait_at_lower_limit():
        started.set()
        return limiter.acquire("model", 1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(wait_at_lower_limit)
        assert started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            stats = limiter.runtime_stats()
            if stats and stats[0].waiting == 1:
                break
            time.sleep(0.005)
        assert stats[0].waiting == 1
        raised = limiter.acquire("model", 2)
        waiting_release = None
        try:
            raised()
            waiting_release = waiter.result(timeout=2)
            stats = limiter.runtime_stats()
            assert stats[0].active == 2
            assert stats[0].limit == 2
        finally:
            held()
            if waiting_release is not None:
                waiting_release()


def test_local_limiter_lowering_limit_waits_for_existing_holders():
    limiter = LocalModelLimiter()
    first = limiter.acquire("model", 2)
    second = limiter.acquire("model", 2)
    started = Event()

    def acquire_at_lower_limit():
        started.set()
        return limiter.acquire("model", 1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(acquire_at_lower_limit)
        assert started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            stats = limiter.runtime_stats()
            if stats and stats[0].waiting == 1 and stats[0].limit == 1:
                break
            time.sleep(0.005)
        assert stats[0].waiting == 1
        assert stats[0].limit == 1

        waiting_release = None
        try:
            first()
            assert not waiter.done()
            second()
            waiting_release = waiter.result(timeout=2)
            assert limiter.runtime_stats()[0].active == 1
        finally:
            if waiting_release is not None:
                waiting_release()


def test_local_limiter_limit_change_keeps_an_existing_waiter():
    limiter = LocalModelLimiter()
    held = limiter.acquire("model", 1)
    started = Event()

    def acquire_at_original_limit():
        started.set()
        return limiter.acquire("model", 1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(acquire_at_original_limit)
        assert started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            stats = limiter.runtime_stats()
            if stats and stats[0].waiting == 1:
                break
            time.sleep(0.005)
        assert stats[0].waiting == 1

        waiting_release = None
        try:
            raised = limiter.acquire("model", 2)
            raised()
            waiting_release = waiter.result(timeout=2)
            stats = limiter.runtime_stats()[0]
            assert stats.active == 2
            assert stats.limit == 2
        finally:
            held()
            if waiting_release is not None:
                waiting_release()


@pytest.mark.parametrize("key,limit", [("", 1), ("model", 0), ("model", -1)])
def test_local_limiter_invalid_key_or_limit_fails_open(key, limit):
    limiter = LocalModelLimiter()
    release = limiter.acquire(key, limit)
    assert callable(release)
    release()
