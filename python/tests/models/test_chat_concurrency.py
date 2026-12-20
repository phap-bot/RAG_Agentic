from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from queue import Queue
from threading import Event, Lock
import time

import pytest

from rag_agentic.models.api import ChatResponse
from rag_agentic.models.embedding_concurrency import (
    LocalModelLimiter,
    background_task,
    configure_governor,
)
from rag_agentic.models.stream import StreamResponse
from rag_agentic.models.chat_concurrency import ConcurrencyChatClient


class CountingChat:
    def __init__(self, *, model_id="chat-1", hold=False):
        self.model_id = model_id
        self.hold = hold
        self.entered = Event()
        self.release = Event()
        self.lock = Lock()
        self.active = 0
        self.max_active = 0
        self.seen_cancellation = None

    def get_model_name(self):
        return "chat-model"

    def get_model_id(self):
        return self.model_id

    def chat(self, messages, options=None, *, cancellation_event=None):
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("provider request canceled")
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            if self.hold:
                assert self.release.wait(timeout=3)
            return ChatResponse(content="ok")
        finally:
            with self.lock:
                self.active -= 1

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.seen_cancellation = cancellation_event
        return iter((StreamResponse(content="done"),))


@pytest.fixture(autouse=True)
def reset_governor():
    configure_governor(None, 0)
    yield
    configure_governor(None, 0)


def _submit_background(pool, fn, *args, **kwargs):
    context = copy_context()
    return pool.submit(context.run, fn, *args, **kwargs)


def test_chat_gate_limits_background_calls_but_bypasses_interactive_calls():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    inner = CountingChat(hold=True)
    wrapped = ConcurrencyChatClient(inner)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with background_task():
            first = _submit_background(pool, wrapped.chat, [])
            assert inner.entered.wait(timeout=2)
            second = _submit_background(pool, wrapped.chat, [])
        time.sleep(0.03)
        assert inner.max_active == 1
        inner.release.set()
        assert first.result(timeout=2).content == "ok"
        assert second.result(timeout=2).content == "ok"

    interactive = CountingChat(hold=True, model_id="interactive")
    wrapped_interactive = ConcurrencyChatClient(interactive)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(wrapped_interactive.chat, [])
        second = pool.submit(wrapped_interactive.chat, [])
        assert interactive.entered.wait(timeout=2)
        deadline = time.monotonic() + 2
        while interactive.max_active < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert interactive.max_active == 2
        interactive.release.set()
        first.result(timeout=2)
        second.result(timeout=2)


def test_acquire_for_call_holds_the_slot_without_acquiring_twice():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    inner = CountingChat()
    wrapped = ConcurrencyChatClient(inner)

    with background_task():
        prepared, release = wrapped.acquire_for_call()
    assert limiter.runtime_stats()[0].active == 1
    assert prepared.chat([]).content == "ok"
    assert limiter.runtime_stats()[0].active == 1

    release()
    assert limiter.runtime_stats()[0].active == 0


def test_preacquired_chat_stream_releases_slot_when_stream_is_drained():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    wrapped = ConcurrencyChatClient(CountingChat())

    with background_task():
        prepared, release = wrapped.acquire_for_call()
        stream = prepared.chat_stream([])
    assert limiter.runtime_stats()[0].active == 1
    assert [item.content for item in stream] == ["done"]
    assert limiter.runtime_stats()[0].active == 0

    release()
    assert limiter.runtime_stats()[0].active == 0


def test_chat_stream_holds_slot_until_exhausted():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    wrapped = ConcurrencyChatClient(CountingChat())

    with background_task():
        stream = wrapped.chat_stream([])
    assert limiter.runtime_stats()[0].active == 1
    assert [item.content for item in stream] == ["done"]
    assert limiter.runtime_stats()[0].active == 0


def test_cancelled_chat_waiter_fails_open_to_cancelled_provider_request():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    inner = CountingChat(hold=True)
    wrapped = ConcurrencyChatClient(inner)
    cancellation = Event()

    with ThreadPoolExecutor(max_workers=2) as pool:
        with background_task():
            first = _submit_background(pool, wrapped.chat, [])
            assert inner.entered.wait(timeout=2)
            second = _submit_background(
                pool, wrapped.chat, [], cancellation_event=cancellation
            )
        time.sleep(0.03)
        cancellation.set()
        with pytest.raises(RuntimeError, match="provider request canceled"):
            second.result(timeout=2)
        inner.release.set()
        assert first.result(timeout=2).content == "ok"


def test_chat_stream_close_before_first_item_releases_slot():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    wrapped = ConcurrencyChatClient(CountingChat())

    with background_task():
        stream = wrapped.chat_stream([])
    assert limiter.runtime_stats()[0].active == 1
    provider_cancellation = wrapped._inner.seen_cancellation
    assert isinstance(provider_cancellation, Event)
    stream.close()
    assert provider_cancellation.is_set()
    assert limiter.runtime_stats()[0].active == 0


def test_chat_stream_provider_error_releases_slot():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)

    class BrokenChat(CountingChat):
        def chat_stream(self, messages, options=None, *, cancellation_event=None):
            def stream():
                raise RuntimeError("provider stream failed")
                yield

            return stream()

    wrapped = ConcurrencyChatClient(BrokenChat())
    with background_task():
        stream = wrapped.chat_stream([])
    with pytest.raises(RuntimeError, match="provider stream failed"):
        list(stream)
    assert limiter.runtime_stats()[0].active == 0


def test_chat_stream_cancellation_releases_slot_and_drains_idle_upstream():
    limiter = LocalModelLimiter()
    configure_governor(limiter, 1)
    upstream = Queue()
    consumed_late_item = Event()

    class IdleChat(CountingChat):
        def chat_stream(self, messages, options=None, *, cancellation_event=None):
            self.seen_cancellation = cancellation_event
            while True:
                item = upstream.get()
                if item is None:
                    return
                if item == "late":
                    consumed_late_item.set()
                yield StreamResponse(content=item)

    cancel = Event()
    inner = IdleChat()
    wrapped = ConcurrencyChatClient(inner)
    with background_task():
        stream = wrapped.chat_stream([], cancellation_event=cancel)

    provider_cancellation = inner.seen_cancellation
    assert isinstance(provider_cancellation, Event)
    assert limiter.runtime_stats()[0].active == 1
    cancel.set()
    assert provider_cancellation.wait(timeout=2)
    deadline = time.monotonic() + 2
    while limiter.runtime_stats()[0].active and time.monotonic() < deadline:
        time.sleep(0.005)
    assert limiter.runtime_stats()[0].active == 0
    assert list(stream) == []

    upstream.put("late")
    assert consumed_late_item.wait(timeout=2)
    upstream.put(None)
