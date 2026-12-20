import base64
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    FunctionDef,
    ImageURL,
    LLMToolCall,
    Message,
    MessageContentPart,
    Options,
    Tool,
    TokenUsage,
)
from rag_agentic.models.chat_langfuse import LangfuseChatClient, wrap_chat_langfuse
from rag_agentic.models.stream import ResponseType, StreamResponse
from rag_agentic.tracing.langfuse import LangfuseConfig, init
from rag_agentic.models.chat_langfuse import llm_call_metadata


class FakeChat:
    def __init__(self, response=None, stream=None, error=None, stream_error=None):
        self.response = response
        self.stream = stream
        self.error = error
        self.stream_error = stream_error
        self.received = None

    def get_model_name(self):
        return "test-model"

    def get_model_id(self):
        return "model-17"

    def chat(self, messages, options=None, *, cancellation_event=None):
        self.received = (messages, options, cancellation_event)
        if self.error:
            raise self.error
        return self.response

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.received = (messages, options, cancellation_event)
        if self.stream_error:
            raise self.stream_error
        return iter(self.stream) if self.stream is not None else None


def manager_and_exporter():
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    return manager, exporter


def test_chat_records_prompt_options_response_usage_and_redacts_data_image():
    manager, exporter = manager_and_exporter()
    data_image = (
        "data:image/png;base64," + base64.b64encode(b"private-image-payload").decode()
    )
    messages = [
        Message(
            role="user",
            content="what is this",
            multi_content=[
                MessageContentPart(type="text", text="look"),
                MessageContentPart(
                    type="image_url", image_url=ImageURL(url=data_image)
                ),
            ],
            images=[data_image],
            name="caller",
        )
    ]
    options = Options(
        temperature=0.7,
        top_p=0.9,
        max_tokens=40,
        frequency_penalty=0.2,
        presence_penalty=0.3,
        seed=17,
        tool_choice="required",
        tools=[Tool(function=FunctionDef(name="search", description="find documents"))],
    )
    call = LLMToolCall(
        id="call-1",
        type="function",
        function=FunctionCall(name="search", arguments='{"q":"x"}'),
    )
    response = ChatResponse(
        content="answer",
        reasoning_content="reasoning",
        finish_reason="tool_calls",
        tool_calls=[call],
        usage=TokenUsage(
            prompt_tokens=11,
            completion_tokens=5,
            total_tokens=16,
            cache_read_tokens=4,
            cache_write_tokens=2,
            cache_miss_tokens=5,
        ),
    )
    client = LangfuseChatClient(FakeChat(response=response), manager)
    actual = client.chat(messages, options)
    span = next(s for s in exporter.get_finished_spans() if s.name == "chat.completion")
    prompt = json.loads(span.attributes["langfuse.observation.input"])
    assert prompt[0]["role"] == "user"
    assert prompt[0]["images"] == [
        f"data:image/png ({(len(data_image.encode()) + 1023) // 1024} KB)"
    ]
    assert data_image not in json.dumps(prompt[0]["images"])
    assert data_image in json.dumps(prompt[0]["content"])
    assert span.attributes["langfuse.observation.model.parameters"] == json.dumps(
        {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_completion_tokens": 40,
            "frequency_penalty": 0.2,
            "presence_penalty": 0.3,
            "seed": 17,
            "tool_choice": "required",
        },
        separators=(",", ":"),
    )
    assert json.loads(span.attributes["langfuse.observation.metadata"]) == {
        "model_id": "model-17",
        "streaming": False,
        "has_tools": True,
        "call_purpose": "",
        "prompt_prefix_fingerprint": "",
        "tool_names": ["search"],
    }
    output = json.loads(span.attributes["langfuse.observation.output"])
    assert output["content"] == actual.content == "answer"
    assert output["reasoning_content"] == "reasoning"
    assert output["finish_reason"] == "tool_calls"
    assert output["tool_calls"][0]["function"]["arguments"] == '{"q":"x"}'
    assert json.loads(span.attributes["langfuse.observation.usage_details"]) == {
        "input": 11,
        "output": 5,
        "total": 16,
        "cache_read_input_tokens": 4,
        "cache_creation_input_tokens": 2,
        "cache_miss_input_tokens": 5,
        "unit": "TOKENS",
    }
    manager.shutdown()


def test_chat_failure_is_recorded_and_original_exception_is_raised():
    manager, exporter = manager_and_exporter()
    client = LangfuseChatClient(
        FakeChat(error=RuntimeError("provider unavailable")), manager
    )
    with pytest.raises(RuntimeError, match="provider unavailable"):
        client.chat([Message(role="user", content="hi")])
    span = next(s for s in exporter.get_finished_spans() if s.name == "chat.completion")
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "provider unavailable"
    manager.shutdown()


def test_stream_records_aggregated_reasoning_tools_usage_and_ttft():
    manager, exporter = manager_and_exporter()
    tool_call = LLMToolCall(
        id="c1",
        type="function",
        function=FunctionCall(name="lookup", arguments='{"id":1}'),
    )
    events = [
        StreamResponse(response_type=ResponseType.THINKING, content="think "),
        StreamResponse(response_type=ResponseType.ANSWER, content="hello"),
        StreamResponse(
            response_type=ResponseType.ANSWER,
            content=" world",
            finish_reason="stop",
            tool_calls=[tool_call],
            usage=TokenUsage(prompt_tokens=4, completion_tokens=3, total_tokens=7),
        ),
    ]
    client = LangfuseChatClient(FakeChat(stream=events), manager)
    assert list(client.chat_stream([Message(role="user", content="hi")])) == events
    span = next(
        s for s in exporter.get_finished_spans() if s.name == "chat.completion.stream"
    )
    output = json.loads(span.attributes["langfuse.observation.output"])
    assert output == {
        "content": "hello world",
        "reasoning_content": "think ",
        "finish_reason": "stop",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"id":1}'},
            }
        ],
    }
    assert json.loads(span.attributes["langfuse.observation.usage_details"]) == {
        "input": 4,
        "output": 3,
        "total": 7,
        "unit": "TOKENS",
    }
    timestamp = datetime.fromisoformat(
        span.attributes["langfuse.observation.completion_start_time"].replace(
            "Z", "+00:00"
        )
    )
    assert timestamp.tzinfo == timezone.utc
    manager.shutdown()


def test_stream_startup_and_iteration_failures_are_recorded():
    manager, exporter = manager_and_exporter()
    client = LangfuseChatClient(
        FakeChat(stream_error=RuntimeError("connect failed")), manager
    )
    with pytest.raises(RuntimeError, match="connect failed"):
        client.chat_stream([])
    start_error = next(
        s for s in exporter.get_finished_spans() if s.name == "chat.completion.stream"
    )
    assert start_error.status.status_code.name == "ERROR"

    def broken_stream():
        yield StreamResponse(response_type=ResponseType.ANSWER, content="partial")
        raise RuntimeError("stream interrupted")

    client = LangfuseChatClient(FakeChat(stream=broken_stream()), manager)
    with pytest.raises(RuntimeError, match="stream interrupted"):
        list(client.chat_stream([]))
    failed = [
        s
        for s in exporter.get_finished_spans()
        if s.name == "chat.completion.stream"
        and s.attributes.get("langfuse.observation.type") == "generation"
    ][-1]
    assert (
        json.loads(failed.attributes["langfuse.observation.output"])["content"]
        == "partial"
    )
    assert failed.status.status_code.name == "ERROR"
    manager.shutdown()


def test_disabled_wrapper_returns_original_client():
    inner = FakeChat()
    manager, error = init(LangfuseConfig(enabled=False))
    assert error is None
    assert wrap_chat_langfuse(inner, manager) is inner


def test_llm_call_context_metadata_is_written_to_generation():
    manager, exporter = manager_and_exporter()
    client = LangfuseChatClient(FakeChat(response=ChatResponse()), manager)
    with llm_call_metadata("agent", "sha256:prompt-prefix"):
        client.chat([])
    span = next(
        s
        for s in exporter.get_finished_spans()
        if s.attributes.get("langfuse.observation.type") == "generation"
    )
    metadata = json.loads(span.attributes["langfuse.observation.metadata"])
    assert metadata["call_purpose"] == "agent"
    assert metadata["prompt_prefix_fingerprint"] == "sha256:prompt-prefix"
    manager.shutdown()


def test_stream_error_event_marks_generation_as_failed():
    manager, exporter = manager_and_exporter()
    events = [
        StreamResponse(
            response_type=ResponseType.ERROR, content="provider rejected request"
        )
    ]
    client = LangfuseChatClient(FakeChat(stream=events), manager)
    assert list(client.chat_stream([])) == events
    span = next(
        s
        for s in exporter.get_finished_spans()
        if s.name == "chat.completion.stream"
        and s.attributes.get("langfuse.observation.type") == "generation"
    )
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "provider rejected request"
    manager.shutdown()


def test_abandoned_stream_finishes_generation_with_partial_output():
    manager, exporter = manager_and_exporter()

    def long_stream():
        yield StreamResponse(response_type=ResponseType.ANSWER, content="partial")
        yield StreamResponse(response_type=ResponseType.ANSWER, content="later")

    client = LangfuseChatClient(FakeChat(stream=long_stream()), manager)
    stream = client.chat_stream([])
    assert next(stream).content == "partial"
    stream.close()
    span = next(
        s
        for s in exporter.get_finished_spans()
        if s.name == "chat.completion.stream"
        and s.attributes.get("langfuse.observation.type") == "generation"
    )
    assert span.status.status_code.name == "ERROR"
    assert (
        json.loads(span.attributes["langfuse.observation.output"])["content"]
        == "partial"
    )
    manager.shutdown()


def test_runtime_decorator_order_is_debug_then_langfuse_then_concurrency(monkeypatch):
    import rag_agentic.models.chat_debug as debug_module
    from rag_agentic.models.chat_concurrency import ConcurrencyChatClient
    from rag_agentic.models.chat_debug import ChatDebugClient
    from rag_agentic.models.chat_langfuse import LangfuseChatClient
    from rag_agentic.models.runtime import ModelRef, ModelRuntime

    manager, _ = manager_and_exporter()
    monkeypatch.setattr(
        debug_module,
        "get_default_llm_debug_logger",
        lambda: SimpleNamespace(enabled=True),
    )
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="generic",
            model="chat-model",
            base_url="http://localhost/v1",
            model_id="chat-42",
        )
    )
    client = resolved.create_client()
    assert isinstance(client, ConcurrencyChatClient)
    assert isinstance(client.inner, LangfuseChatClient)
    assert isinstance(client.inner.inner, ChatDebugClient)
    assert client.inner.inner.inner.get_model_id() == "chat-42"
    manager.shutdown()


def test_output_limit_passes_through_chat_decorators():
    from rag_agentic.models.chat_concurrency import ConcurrencyChatClient
    from rag_agentic.models.chat_debug import ChatDebugClient

    class OutputLimitedChat(FakeChat):
        def output_limit(self, options=None):
            return 777

    wrapped = ConcurrencyChatClient(
        LangfuseChatClient(ChatDebugClient(OutputLimitedChat()), manager=None)
    )
    assert wrapped.output_limit(Options(max_tokens=12)) == 777
