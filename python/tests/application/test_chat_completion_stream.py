from dataclasses import dataclass
from threading import Event

import pytest

from rag_agentic.application.chat_completion import ChatCompletionConfig
from rag_agentic.application.chat_completion_stream import (
    EMPTY_TRUNCATED_ANSWER_FALLBACK,
    STREAM_ENDED_EARLY_ERROR,
    start_knowledge_chat_stream,
)
from rag_agentic.models import chat_langfuse
from rag_agentic.models.chat_langfuse import current_llm_usage_attribution
from rag_agentic.models.api import Message, TokenUsage
from rag_agentic.models.usage_log import log_usage
from rag_agentic.models.stream import ResponseType, StreamResponse
from rag_agentic.models.model_context_registry import ModelContextRegistry


@dataclass
class RecordingStreamChat:
    chunks: list[StreamResponse]
    close_stream: bool = True

    def chat_stream(self, messages, options, *, cancellation_event=None):
        self.messages = messages
        self.options = options
        self.metadata = chat_langfuse._llm_call_metadata.get()

        def source():
            yield from self.chunks
            if not self.close_stream:
                while cancellation_event is None or not cancellation_event.is_set():
                    yield StreamResponse(response_type=ResponseType.ANSWER, content="ignored")

        return source()


class ModelService:
    def __init__(self, model):
        self.model = model

    def get_chat_model(self, tenant_id, model_id):
        assert (tenant_id, model_id) == (17, "knowledge-chat")
        return self.model


def _events(chunks, *, session_id="session-stream", registry=None, cancel=None):
    model = RecordingStreamChat(chunks)
    events = list(
        start_knowledge_chat_stream(
            ModelService(model),
            17,
            "knowledge-chat",
            session_id,
            ChatCompletionConfig(max_completion_tokens=900),
            [Message(role="system", content="Answer carefully."), Message(role="user", content="hi")],
            model_context=registry,
            cancellation_event=cancel,
        )
    )
    return model, events


def test_stream_keeps_stable_event_ids_and_model_context_setup():
    model, events = _events(
        [
            StreamResponse(response_type=ResponseType.THINKING, content="plan"),
            StreamResponse(response_type=ResponseType.THINKING, done=True),
            StreamResponse(response_type=ResponseType.ANSWER, content="hello"),
            StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
        ]
    )

    assert [event.type for event in events] == [
        "thought", "thought", "final_answer", "final_answer",
    ]
    assert events[0].content == "plan" and not events[0].done
    assert events[1].done
    assert events[2].content == "hello" and not events[2].done
    assert events[3].done and events[3].content == ""
    assert len({event.id for event in events if event.type == "thought"}) == 1
    assert len({event.id for event in events if event.type == "final_answer"}) == 1
    assert "Resource handle protocol" in model.messages[0].content
    assert model.options.max_completion_tokens == 900
    assert model.options.prompt_cache_key == "session-stream"
    assert model.metadata[0] == "knowledge_qa"
    assert len(model.metadata[1]) == 16


def test_stream_waits_for_usage_trailer_and_suppresses_duplicate_terminal_chunks():
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=5, total_tokens=1005)
    _model, events = _events(
        [
            StreamResponse(response_type=ResponseType.ANSWER, content="hel"),
            StreamResponse(response_type=ResponseType.ANSWER, content="lo", done=True),
            StreamResponse(response_type=ResponseType.ANSWER, done=True, usage=usage),
            StreamResponse(response_type=ResponseType.ANSWER, done=True),
        ]
    )

    assert [(event.content, event.done, event.usage) for event in events] == [
        ("hel", False, None),
        ("lo", True, usage),
    ]


def test_stream_keeps_call_metadata_during_lazy_provider_iteration(caplog):
    caplog.set_level("INFO", logger="rag_agentic.models.api")

    class LoggingStreamChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            def source():
                log_usage("stream-model", TokenUsage(prompt_tokens=8))
                yield StreamResponse(response_type=ResponseType.ANSWER, done=True)

            return source()

    stream = start_knowledge_chat_stream(
        ModelService(LoggingStreamChat()),
        17,
        "knowledge-chat",
        "session-stream",
        ChatCompletionConfig(),
        [Message(role="system", content="Answer carefully.")],
    )
    next(stream)

    assert "model=stream-model, purpose=knowledge_qa, prompt_prefix=" in caplog.text
    assert "session_id=session-stream" in caplog.text
    assert chat_langfuse.current_llm_call_metadata() == ("", "")
    assert current_llm_usage_attribution() == ("", "", "")
    stream.close()


@pytest.mark.parametrize("reason", ["length", "max_tokens", "max_output_tokens"])
def test_stream_marks_partial_length_answer_as_truncated(reason):
    _model, events = _events(
        [
            StreamResponse(response_type=ResponseType.ANSWER, content="partial"),
            StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason=reason),
        ]
    )

    assert [event.content for event in events] == ["partial", ""]
    assert not events[0].truncated
    assert events[1].done and events[1].truncated


def test_empty_length_stop_uses_fallback_but_empty_natural_stop_stays_empty():
    _model, truncated = _events(
        [StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="length")]
    )
    _model, natural = _events(
        [StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop")]
    )

    assert len(truncated) == 1
    assert truncated[0].content == EMPTY_TRUNCATED_ANSWER_FALLBACK
    assert truncated[0].truncated
    assert len(natural) == 1
    assert natural[0].content == "" and natural[0].done and not natural[0].truncated


def test_incomplete_finish_becomes_error_without_closing_partial_answer():
    _model, events = _events(
        [
            StreamResponse(response_type=ResponseType.ANSWER, content="partial"),
            StreamResponse(
                response_type=ResponseType.ANSWER,
                content="discard this terminal content",
                done=True,
                finish_reason="incomplete",
            ),
        ]
    )

    assert [(event.type, event.content, event.done) for event in events] == [
        ("final_answer", "partial", False),
        ("error", "", False),
    ]
    assert events[-1].data["error"] == STREAM_ENDED_EARLY_ERROR
    assert events[-1].data["stage"] == "chat_completion_stream"


def test_stream_eof_before_terminal_answer_reports_early_eof():
    _model, events = _events(
        [StreamResponse(response_type=ResponseType.ANSWER, content="partial")]
    )

    assert [(event.type, event.content) for event in events] == [
        ("final_answer", "partial"),
        ("error", ""),
    ]
    assert events[-1].data["error"] == STREAM_ENDED_EARLY_ERROR


def test_provider_exception_is_reported_once_without_early_eof_duplicate():
    class RaisingStreamChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            def source():
                raise TimeoutError("provider timed out")
                yield  # pragma: no cover - makes this a generator

            return source()

    events = list(
        start_knowledge_chat_stream(
            ModelService(RaisingStreamChat()),
            17,
            "knowledge-chat",
            "session-timeout",
            ChatCompletionConfig(),
            [Message(role="user", content="hi")],
        )
    )

    assert len(events) == 1
    assert events[0].type == "error"
    assert events[0].data["error"] == "provider timed out"


def test_incomplete_terminal_frame_stops_consuming_provider_stream():
    class RecordingChunks(RecordingStreamChat):
        consumed = 0

        def chat_stream(self, messages, options, *, cancellation_event=None):
            self.messages = messages
            self.options = options

            def source():
                for chunk in self.chunks:
                    self.consumed += 1
                    yield chunk

            return source()

    model = RecordingChunks(
        [
            StreamResponse(
                response_type=ResponseType.ANSWER,
                done=True,
                finish_reason="incomplete",
            ),
            StreamResponse(
                response_type=ResponseType.ANSWER,
                content="must not be consumed",
                done=True,
                finish_reason="stop",
            ),
        ]
    )
    events = list(
        start_knowledge_chat_stream(
            ModelService(model),
            17,
            "knowledge-chat",
            "session-incomplete",
            ChatCompletionConfig(),
            [Message(role="user", content="hi")],
        )
    )

    assert len(events) == 1 and events[0].type == "error"
    assert model.consumed == 1


def test_cancel_flushes_safe_text_and_drops_partial_private_handle():
    cancel = Event()
    registry = ModelContextRegistry()
    registry.resources.encode_text("resource://AbCdEfGhIjKlMnOpQrStUv")
    model = RecordingStreamChat(
        [StreamResponse(response_type=ResponseType.ANSWER, content="hello res://0")],
        close_stream=False,
    )
    stream = start_knowledge_chat_stream(
        ModelService(model),
        17,
        "knowledge-chat",
        "session-cancel",
        ChatCompletionConfig(),
        [Message(role="system", content="policy")],
        model_context=registry,
        cancellation_event=cancel,
    )

    first = next(stream)
    cancel.set()
    remainder = list(stream)

    assert first.content == "hello "
    assert remainder == []


def test_stream_error_chunk_is_forwarded_and_nil_stream_fails_at_start():
    _model, events = _events(
        [StreamResponse(response_type=ResponseType.ERROR, content="provider failed")]
    )
    assert len(events) == 1
    assert events[0].type == "error"
    assert events[0].data["error"] == "provider failed"

    class NilStreamChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            return None

    with pytest.raises(RuntimeError, match="chat stream returned nil channel"):
        start_knowledge_chat_stream(
            ModelService(NilStreamChat()),
            17,
            "knowledge-chat",
            "session-nil",
            ChatCompletionConfig(),
            [Message(role="system", content="policy")],
        )
