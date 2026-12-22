from concurrent.futures import ThreadPoolExecutor
from threading import Event

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import ERR_MODEL_CALL, EventManager
from rag_agentic.application.chat_stream_plugin import ChatCompletionStreamPlugin


def test_plugin_starts_stream_then_emits_events_on_worker():
    manager = EventManager()
    completed = Event()
    bus = object()
    emitted = []
    events = [
        ChatCompletionStreamEvent("a", "answer", "s1", content="hello"),
        ChatCompletionStreamEvent("a", "answer", "s1", done=True),
    ]
    plugin = ChatCompletionStreamPlugin(
        manager,
        lambda chat: iter(events),
        lambda event_bus, event: (emitted.append((event_bus, event)), completed.set() if event.done else None),
    )
    chat = ChatManage(event_bus=bus, session_id="s1")
    assert manager.trigger(None, "chat_completion_stream", chat) is None
    assert completed.wait(1)
    assert [item[1] for item in emitted] == events
    assert all(item[0] is bus for item in emitted)
    plugin.close()


def test_missing_event_bus_and_stream_start_errors_return_model_error():
    plugin = ChatCompletionStreamPlugin(None, lambda chat: iter(()), lambda *args: None)
    error = plugin.on_event(None, "chat_completion_stream", ChatManage(), lambda: None)
    assert error.error_type == ERR_MODEL_CALL.error_type

    plugin = ChatCompletionStreamPlugin(
        None, lambda chat: (_ for _ in ()).throw(OSError("provider offline")), lambda *args: None
    )
    error = plugin.on_event(
        None, "chat_completion_stream", ChatManage(event_bus=object()), lambda: None
    )
    assert error.error_type == ERR_MODEL_CALL.error_type
    assert str(error.err) == "provider offline"


def test_consumer_failure_emits_terminal_error_event():
    emitted = []
    completed = Event()
    executor = ThreadPoolExecutor(max_workers=1)

    def bad_stream(chat):
        yield ChatCompletionStreamEvent("a", "answer", "s1", content="partial")
        raise OSError("stream dropped")

    plugin = ChatCompletionStreamPlugin(
        None,
        bad_stream,
        lambda bus, event: (emitted.append(event), completed.set() if event.type == "error" else None),
        executor=executor,
    )
    assert plugin.on_event(
        None, "chat_completion_stream", ChatManage(event_bus=object(), session_id="s1"), lambda: None
    ) is None
    assert completed.wait(1)
    assert emitted[-1].type == "error"
    assert emitted[-1].done is True
    plugin.close()
    executor.shutdown()
