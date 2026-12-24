from dataclasses import dataclass
from threading import Event

import pytest

from rag_agentic.application.chat_completion import ChatCompletionConfig
from rag_agentic.application.model_governance import (
    ModelGovernancePolicy,
    Route,
)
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
from rag_agentic.models.endpoint import HTTPError, TransportError
from rag_agentic.models.usage_observer import before_model_retry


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


def test_incomplete_terminal_frame_reports_error_and_drains_provider_stream():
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
                content="provider continued after terminal error",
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

    assert [(event.type, event.content, event.done) for event in events] == [
        ("error", "", False),
        ("final_answer", "provider continued after terminal error", True),
    ]
    assert model.consumed == 2


def test_provider_error_frame_reports_error_and_drains_provider_stream():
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
            StreamResponse(response_type=ResponseType.ERROR, content="provider warning"),
            StreamResponse(
                response_type=ResponseType.ANSWER,
                content="recovered answer",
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
            "session-provider-error",
            ChatCompletionConfig(),
            [Message(role="user", content="hi")],
        )
    )

    assert [(event.type, event.content, event.done) for event in events] == [
        ("error", "", False),
        ("final_answer", "recovered answer", True),
    ]
    assert events[0].data["error"] == "provider warning"
    assert model.consumed == 2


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


@pytest.mark.parametrize("startup_error", [False, True])
def test_governed_stream_retries_transient_failure_before_first_frame_and_settles(
    startup_error,
):
    timeline = []

    class AttemptsRepository:
        def __init__(self):
            self.reservations = []
            self.settlements = []

        def get_policy(self, tenant_id):
            assert tenant_id == 17
            return ModelGovernancePolicy(
                tenant_id=tenant_id,
                revision=4,
                routes=(Route("primary", ("backup",), 2, 30, 0),),
            )

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations.append(kwargs)
            timeline.append(("reserve", kwargs["event"]["model_id"]))
            return {}, None

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return True

    class RaisingChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            if startup_error:
                raise TimeoutError("upstream timed out during startup")
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ERROR,
                        content="upstream timed out",
                        done=True,
                        stream_cause=TimeoutError("upstream timed out"),
                    )
                ]
            )

    class SuccessfulChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="backup answer",
                    ),
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        done=True,
                        finish_reason="stop",
                        usage=TokenUsage(
                            prompt_tokens=11,
                            completion_tokens=3,
                            total_tokens=14,
                        ),
                    ),
                ]
            )

    class TrackedChat:
        def __init__(self, model_id, inner, release=None):
            self.model_id = model_id
            self.inner = inner
            self.release = release

        def acquire_for_call(self, *, cancellation_event=None):
            timeline.append(("acquire", self.model_id))

            def release():
                timeline.append(("release", self.model_id))

            return TrackedChat(self.model_id, self.inner, release), release

        def chat_stream(self, messages, options, *, cancellation_event=None):
            timeline.append(("call", self.model_id))
            source = self.inner.chat_stream(
                messages, options, cancellation_event=cancellation_event
            )
            if self.release is None:
                return source

            def relay():
                try:
                    yield from source
                finally:
                    self.release()

            return relay()

    class RoutedModelService:
        records = {
            model_id: {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }
            for model_id in ("primary", "backup")
        }

        def __init__(self):
            self.models = {
                "primary": TrackedChat("primary", RaisingChat()),
                "backup": TrackedChat("backup", SuccessfulChat()),
            }

        def get_model_by_id(self, _tenant_id, model_id):
            return self.records[model_id]

        def get_chat_model(self, _tenant_id, model_id):
            return self.models[model_id]

    repository = AttemptsRepository()
    events = list(
        start_knowledge_chat_stream(
            RoutedModelService(),
            17,
            "primary",
            "session-governed",
            ChatCompletionConfig(max_completion_tokens=128),
            [Message(role="user", content="question")],
            governance_repository=repository,
        )
    )

    assert "".join(
        event.content for event in events if event.type == "final_answer"
    ) == "backup answer"
    assert len(repository.reservations) == 2
    assert [item["updates"]["reason"] for item in repository.settlements] == [
        "timeout",
        "",
    ]
    assert repository.reservations[1]["event"]["trigger_reason"] == "timeout"
    assert repository.settlements[1]["updates"]["quality"] == "reported"
    assert repository.settlements[1]["updates"]["total_tokens"] == 14
    assert all(event.data.get("no_replay") is True for event in events)
    assert timeline == [
        ("acquire", "primary"),
        ("reserve", "primary"),
        ("call", "primary"),
        ("release", "primary"),
        ("acquire", "backup"),
        ("reserve", "backup"),
        ("call", "backup"),
        ("release", "backup"),
    ]


def test_governed_stream_never_retries_after_first_provider_frame():
    class AttemptsRepository:
        def __init__(self):
            self.reservations = []
            self.settlements = []

        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(
                tenant_id=tenant_id,
                routes=(Route("primary", ("backup",), 2, 30, 0),),
            )

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations.append(kwargs)
            return {}, None

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return True

    class PartialChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            def source():
                yield StreamResponse(response_type=ResponseType.ANSWER, content="partial")
                raise TimeoutError("timed out after commit")

            return source()

    class RoutedModelService:
        records = {
            model_id: {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }
            for model_id in ("primary", "backup")
        }

        def __init__(self):
            self.models = {"primary": PartialChat(), "backup": RecordingStreamChat([])}

        def get_model_by_id(self, _tenant_id, model_id):
            return self.records[model_id]

        def get_chat_model(self, _tenant_id, model_id):
            return self.models[model_id]

    repository = AttemptsRepository()
    events = list(
        start_knowledge_chat_stream(
            RoutedModelService(),
            17,
            "primary",
            "session-committed",
            ChatCompletionConfig(max_completion_tokens=128),
            [Message(role="user", content="question")],
            governance_repository=repository,
        )
    )

    assert [event.content for event in events if event.type == "final_answer"] == [
        "partial",
    ]
    assert [event.type for event in events] == ["final_answer", "error"]
    assert len(repository.reservations) == 1
    assert len(repository.settlements) == 1
    assert repository.settlements[0]["updates"]["status"] == "failed"
    assert events[-1].data["no_replay"] is True


def test_closing_governed_stream_settles_interrupted_attempt():
    class AttemptsRepository:
        def __init__(self):
            self.settlements = []

        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(tenant_id=tenant_id)

        def reserve_attempt_atomic(self, **kwargs):
            return {}, None

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return True

    class LongStreamChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            def source():
                yield StreamResponse(response_type=ResponseType.ANSWER, content="partial")
                while cancellation_event is None or not cancellation_event.is_set():
                    yield StreamResponse(response_type=ResponseType.ANSWER, content="more")

            return source()

    class RoutedModelService:
        def get_model_by_id(self, _tenant_id, model_id):
            return {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }

        def get_chat_model(self, _tenant_id, _model_id):
            return LongStreamChat()

    repository = AttemptsRepository()
    stream = start_knowledge_chat_stream(
        RoutedModelService(),
        17,
        "primary",
        "session-close",
        ChatCompletionConfig(max_completion_tokens=128),
        [Message(role="user", content="question")],
        governance_repository=repository,
    )
    assert next(stream).content
    stream.close()

    assert len(repository.settlements) == 1
    assert repository.settlements[0]["updates"]["status"] == "failed"
    assert repository.settlements[0]["updates"]["reason"] == "cancelled"


def test_governed_stream_timeout_before_first_frame_advances_route():
    class AttemptsRepository:
        def __init__(self):
            self.settlements = []

        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(
                tenant_id=tenant_id,
                routes=(Route("primary", ("backup",), 2, 30, 1),),
            )

        def reserve_attempt_atomic(self, **kwargs):
            return {}, None

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return True

    class WaitingChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            def source():
                cancellation_event.wait(2)
                if not cancellation_event.is_set():
                    yield StreamResponse(response_type=ResponseType.ANSWER, done=True)

            return source()

    class SuccessfulChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="backup",
                        done=True,
                    )
                ]
            )

    class RoutedModelService:
        records = {
            model_id: {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }
            for model_id in ("primary", "backup")
        }

        def get_model_by_id(self, _tenant_id, model_id):
            return self.records[model_id]

        def get_chat_model(self, _tenant_id, model_id):
            return WaitingChat() if model_id == "primary" else SuccessfulChat()

    repository = AttemptsRepository()
    events = list(
        start_knowledge_chat_stream(
            RoutedModelService(),
            17,
            "primary",
            "session-timeout",
            ChatCompletionConfig(max_completion_tokens=128),
            [Message(role="user", content="question")],
            governance_repository=repository,
        )
    )

    assert "".join(event.content for event in events if event.type == "final_answer") == "backup"
    assert [attempt["updates"]["reason"] for attempt in repository.settlements] == [
        "timeout",
        "",
    ]


def test_governed_stream_skips_backup_with_unavailable_metadata():
    class AttemptsRepository:
        def __init__(self):
            self.reservations = []

        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(
                tenant_id=tenant_id,
                routes=(Route("primary", ("missing", "backup"), 2, 30, 1),),
            )

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations.append(kwargs)
            return {}, None

        def settle_attempt_atomic(self, **kwargs):
            return True

    class FailingPrimary:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            def source():
                raise TimeoutError("primary timed out before first frame")
                yield  # pragma: no cover - makes this a generator

            return source()

    class SuccessfulBackup:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="available backup",
                        done=True,
                        finish_reason="stop",
                    )
                ]
            )

    class RoutedModelService:
        records = {
            model_id: {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }
            for model_id in ("primary", "backup")
        }

        def get_model_by_id(self, _tenant_id, model_id):
            if model_id == "missing":
                raise LookupError("backup metadata is unavailable")
            return self.records[model_id]

        def get_chat_model(self, _tenant_id, model_id):
            return FailingPrimary() if model_id == "primary" else SuccessfulBackup()

    repository = AttemptsRepository()
    events = list(
        start_knowledge_chat_stream(
            RoutedModelService(),
            17,
            "primary",
            "session-missing-backup",
            ChatCompletionConfig(max_completion_tokens=128),
            [Message(role="user", content="question")],
            governance_repository=repository,
        )
    )

    assert "".join(event.content for event in events if event.type == "final_answer") == (
        "available backup"
    )
    assert [attempt["event"]["model_id"] for attempt in repository.reservations] == [
        "primary",
        "backup",
    ]


def test_governed_stream_reserves_internal_retry_and_observes_lazy_usage():
    class AttemptsRepository:
        def __init__(self):
            self.reservations = []
            self.settlements = []

        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(tenant_id=tenant_id)

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations.append(kwargs)
            return {}, None

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return True

    class RetryingStreamChat:
        sends = 0

        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            self.sends += 1
            usage = TokenUsage(prompt_tokens=9, completion_tokens=4, total_tokens=13)

            def source():
                before_model_retry(
                    TransportError("send request", OSError("reset"))
                )
                self.sends += 1
                log_usage("retry-stream", usage)
                yield StreamResponse(
                    response_type=ResponseType.ANSWER,
                    content="retried stream",
                    done=True,
                    finish_reason="stop",
                )

            return source()

    class RoutedModelService:
        def __init__(self):
            self.model = RetryingStreamChat()

        def get_model_by_id(self, _tenant_id, model_id):
            return {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }

        def get_chat_model(self, _tenant_id, _model_id):
            return self.model

    repository = AttemptsRepository()
    service = RoutedModelService()
    events = list(
        start_knowledge_chat_stream(
            service,
            17,
            "primary",
            "session-inner-retry",
            ChatCompletionConfig(max_completion_tokens=128),
            [Message(role="user", content="question")],
            governance_repository=repository,
        )
    )

    assert service.model.sends == 2
    assert len(repository.reservations) == 2
    assert repository.reservations[1]["event"]["trigger_reason"] == "transport"
    assert [attempt["updates"]["reason"] for attempt in repository.settlements] == [
        "transport",
        "",
    ]
    assert repository.settlements[1]["updates"]["quality"] == "reported"
    assert repository.settlements[1]["updates"]["total_tokens"] == 13
    assert "".join(event.content for event in events if event.type == "final_answer") == "retried stream"


def test_governed_stream_budget_rejects_internal_retry_before_provider_resend():
    class AttemptsRepository:
        def __init__(self):
            self.reservations = 0
            self.settlements = []

        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(tenant_id=tenant_id)

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations += 1
            return ({}, "budget") if self.reservations == 2 else ({}, None)

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return True

    class RetryRejectedChat:
        sends = 0

        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            self.sends += 1

            def source():
                before_model_retry(
                    TransportError("send request", OSError("reset"))
                )
                self.sends += 1
                yield StreamResponse(response_type=ResponseType.ANSWER, done=True)

            return source()

    class ModelService:
        model = RetryRejectedChat()

        def get_model_by_id(self, _tenant_id, model_id):
            return {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 64},
            }

        def get_chat_model(self, _tenant_id, _model_id):
            return self.model

    repository = AttemptsRepository()
    service = ModelService()
    events = list(
        start_knowledge_chat_stream(
            service,
            17,
            "primary",
            "session-inner-budget",
            ChatCompletionConfig(max_completion_tokens=64),
            [Message(role="user", content="question")],
            governance_repository=repository,
        )
    )

    assert service.model.sends == 1
    assert repository.reservations == 2
    assert len(repository.settlements) == 1
    assert repository.settlements[0]["updates"]["reason"] == "transport"
    assert len(events) == 1 and events[0].type == "error"
    assert events[0].data["error"] == "model budget exceeded"


def test_governed_stream_pins_opaque_continuation_to_issuing_backup():
    class AttemptsRepository:
        def get_policy(self, tenant_id):
            return ModelGovernancePolicy(
                tenant_id=tenant_id,
                routes=(Route("primary", ("backup",), 2, 30, 0),),
            )

        def reserve_attempt_atomic(self, **_kwargs):
            return {}, None

        def settle_attempt_atomic(self, **_kwargs):
            return True

    class BackupChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="backup stream",
                        done=True,
                        finish_reason="stop",
                        data={"reasoning_signature": "signed-by-backup"},
                    )
                ]
            )

    class PrimaryChat:
        def chat_stream(self, _messages, _options, *, cancellation_event=None):
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ERROR,
                        content="rate limited",
                        done=True,
                        stream_cause=HTTPError(429, "busy", {}),
                    )
                ]
            )

    class RoutedModelService:
        records = {
            model_id: {
                "id": model_id,
                "name": model_id,
                "source": "local",
                "type": "KnowledgeQA",
                "status": "active",
                "parameters": {"provider": "local", "max_output_tokens": 128},
            }
            for model_id in ("primary", "backup")
        }

        def __init__(self):
            self.calls = []

        def get_model_by_id(self, _tenant_id, model_id):
            return self.records[model_id]

        def get_chat_model(self, _tenant_id, model_id):
            self.calls.append(model_id)
            return PrimaryChat() if model_id == "primary" else BackupChat()

    service = RoutedModelService()
    repository = AttemptsRepository()
    first = list(
        start_knowledge_chat_stream(
            service,
            17,
            "primary",
            "session-replay",
            ChatCompletionConfig(max_completion_tokens=128),
            [Message(role="user", content="start")],
            governance_repository=repository,
        )
    )
    replay_key = next(event.replay_model_key for event in first if event.replay_model_key)
    assert replay_key.endswith(":backup")

    before = len(service.calls)
    second = list(
        start_knowledge_chat_stream(
            service,
            17,
            "primary",
            "session-replay",
            ChatCompletionConfig(max_completion_tokens=128),
            [
                Message(
                    role="assistant",
                    reasoning_signature="signed-by-backup",
                    replay_model_key=replay_key,
                ),
                Message(role="tool", content="tool result"),
            ],
            governance_repository=repository,
        )
    )

    assert service.calls[before:] == ["backup"]
    assert any(event.replay_model_key == replay_key for event in second)
