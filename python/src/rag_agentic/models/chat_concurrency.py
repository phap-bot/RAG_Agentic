"""Per-model background concurrency gate for chat provider calls.

The decorator follows ``internal/models/chat/concurrency_wrapper.go``. The
shared governor and background-task context are reused from the embedding
model layer so chat and embeddings consume the same per-model budget.
Tencent/WeKnora source attribution is covered by the repository LICENSE.
"""

from __future__ import annotations

from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Iterator

from rag_agentic.models.embedding_concurrency import gate_named


_END = object()


class _StreamError:
    def __init__(self, error: BaseException):
        self.error = error


class _ReleaseOnce:
    def __init__(self, release):
        self._release = release
        self._lock = Lock()
        self._released = False

    def __call__(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._release()


class _ChatStreamRelay:
    """Relay with backpressure; drain the provider iterator after cancellation."""

    def __init__(
        self, source, release, cancellation_event: Event | None,
        provider_cancellation_event: Event,
    ):
        self._source = source
        self._release = release
        self._cancellation_event = cancellation_event
        self._provider_cancellation_event = provider_cancellation_event
        self._events: Queue = Queue(maxsize=1)
        self._stop_forwarding = Event()
        self._monitor_done = Event()
        self._closed = False
        self._close_lock = Lock()
        Thread(target=self._pump, name="chat-stream-relay", daemon=True).start()
        if cancellation_event is not None:
            Thread(
                target=self._watch_cancellation,
                name="chat-stream-cancellation",
                daemon=True,
            ).start()

    def __iter__(self):
        return self

    def __next__(self):
        with self._close_lock:
            if self._closed:
                raise StopIteration
        while True:
            if (
                self._cancellation_event is not None
                and self._cancellation_event.is_set()
            ):
                self.close()
                raise StopIteration
            try:
                item = self._events.get(timeout=0.05)
            except Empty:
                continue
            if item is _END:
                self.close()
                raise StopIteration
            if isinstance(item, _StreamError):
                self.close()
                raise item.error
            return item

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._stop_forwarding.set()
        self._monitor_done.set()
        self._provider_cancellation_event.set()
        self._release()

    def _send(self, item) -> bool:
        while not self._stop_forwarding.is_set():
            if (
                self._cancellation_event is not None
                and self._cancellation_event.is_set()
            ):
                self._stop_forwarding.set()
                return False
            try:
                self._events.put(item, timeout=0.05)
                return True
            except Full:
                continue
        return False

    def _pump(self) -> None:
        try:
            for item in self._source:
                self._send(item)
        except BaseException as exc:
            self._send(_StreamError(exc))
        finally:
            self._send(_END)

    def _watch_cancellation(self) -> None:
        while not self._monitor_done.is_set():
            if self._cancellation_event.wait(0.05):
                self._stop_forwarding.set()
                self._provider_cancellation_event.set()
                self.close()
                return


class ConcurrencyChatClient:
    """Gate background chat calls and retain stream slots through completion."""

    def __init__(self, inner, max_concurrency: int = 0):
        self._inner = inner
        self._limit = max_concurrency
        self._acquired = False
        self._acquired_release = None

    @property
    def inner(self):
        return self._inner

    @property
    def max_concurrency(self) -> int:
        return self._limit

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def acquire_for_call(self, *, cancellation_event: Event | None = None):
        """Acquire before governance admission and return a no-double-gate view."""
        release = _ReleaseOnce(self._acquire(cancellation_event))
        ready = object.__new__(type(self))
        ready.__dict__.update(self.__dict__)
        ready._acquired = True
        ready._acquired_release = release
        return ready, release

    def output_limit(self, options=None) -> int:
        resolve = getattr(self._inner, "output_limit", None)
        if callable(resolve):
            return resolve(options)
        return options.completion_budget() if options is not None else 0

    def chat(self, messages, options=None, *, cancellation_event: Event | None = None):
        release = (
            _ReleaseOnce(self._acquire(cancellation_event))
            if not self._acquired
            else _ReleaseOnce(lambda: None)
        )
        try:
            if cancellation_event is None:
                return self._inner.chat(messages, options)
            return self._inner.chat(
                messages, options, cancellation_event=cancellation_event
            )
        finally:
            release()

    def chat_stream(
        self, messages, options=None, *, cancellation_event: Event | None = None
    ) -> Iterator:
        release = (
            self._acquired_release
            if self._acquired
            else _ReleaseOnce(self._acquire(cancellation_event))
        )
        provider_cancellation_event = Event()
        if cancellation_event is not None and cancellation_event.is_set():
            provider_cancellation_event.set()
        try:
            stream = self._inner.chat_stream(
                messages, options,
                cancellation_event=provider_cancellation_event,
            )
            if stream is None:
                release()
                return None
            source = iter(stream)
        except BaseException:
            release()
            raise
        return _ChatStreamRelay(
            source, release, cancellation_event, provider_cancellation_event
        )

    def _acquire(self, cancellation_event: Event | None):
        return gate_named(
            self.get_model_id(),
            self.get_model_name(),
            self._limit,
            cancellation_event=cancellation_event,
        )

    def __getattr__(self, name: str):
        return getattr(self._inner, name)
