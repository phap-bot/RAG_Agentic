from datetime import datetime
import os
import time

import pytest

from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    FunctionDef,
    ImageURL,
    LLMToolCall,
    Message,
    MessageContentPart,
    Options,
    TokenUsage,
    Tool,
    ToolCall,
)
from rag_agentic.models.chat_debug import (
    ChatDebugClient,
    build_llm_messages,
)
from rag_agentic.models.llm_debug import (
    LLMCallRecord,
    LLMDebugLogger,
    RecordSection,
    build_debug_filename,
    format_record,
    request_id_context,
)
from rag_agentic.models.stream import ResponseType, StreamResponse


class FakeChat:
    def __init__(self, *, response=None, stream=None, error=None):
        self.response = response
        self.stream = stream
        self.error = error

    def get_model_name(self):
        return "chat-model"

    def get_model_id(self):
        return "chat-row"

    def chat(self, messages, options=None, *, cancellation_event=None):
        if self.error:
            raise self.error
        return self.response

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        if self.error:
            raise self.error
        return iter(self.stream)


def test_chat_debug_records_messages_options_response_usage_and_request_grouping(tmp_path):
    logger = LLMDebugLogger(tmp_path / "debug")
    response_call = LLMToolCall(
        id="call-1",
        function=FunctionCall(name="lookup", arguments='{"q":"x"}'),
    )
    response = ChatResponse(
        content="answer",
        tool_calls=[response_call],
        usage=TokenUsage(
            prompt_tokens=12,
            completion_tokens=4,
            total_tokens=16,
            cache_read_tokens=2,
            cache_write_tokens=1,
            cache_miss_tokens=9,
            cache_status="hit",
        ),
    )
    wrapped = ChatDebugClient(FakeChat(response=response), logger)
    messages = [
        Message(
            role="user",
            multi_content=[
                MessageContentPart(type="text", text="find it"),
                MessageContentPart(
                    type="image_url", image_url=ImageURL(url="https://img.example/a")
                ),
            ],
        ),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="prior-call",
                    function=FunctionCall(name="prior", arguments="{}"),
                )
            ],
        ),
    ]
    options = Options(
        temperature=0.7,
        top_p=0.9,
        max_tokens=40,
        frequency_penalty=0.2,
        presence_penalty=0.3,
        tools=[Tool(type="function", function=FunctionDef(name="lookup", description="search"))],
        tool_choice="required",
        format={"type": "json_object"},
    )

    with request_id_context("../request:42"):
        assert wrapped.chat(messages, options) is response
        wrapped.chat(messages, options)

    files = list((tmp_path / "debug").glob("*.log"))
    assert [path.name for path in files] == ["___request_42.log"]
    text = files[0].read_text(encoding="utf-8")
    assert text.count("================ Chat ================") == 2
    assert "[user]\nfind it\n[image_url: https://img.example/a]\n" in text
    assert "tool_call: id=prior-call, func=prior, args={}" in text
    assert "Temperature=0.70, TopP=0.90, CompletionBudget=40" in text
    assert "FrequencyPenalty=0.20, PresencePenalty=0.30, ToolChoice=required" in text
    assert "- lookup: search" in text
    assert "[assistant]\nanswer\n" in text
    assert "func=lookup" in text
    assert "Prompt: 12, Completion: 4, Total: 16, CacheRead: 2" in text
    if os.name != "nt":
        assert (files[0].stat().st_mode & 0o777) == 0o600
        assert ((tmp_path / "debug").stat().st_mode & 0o777) == 0o700


def test_chat_debug_records_call_errors_and_reraises(tmp_path):
    wrapped = ChatDebugClient(
        FakeChat(error=RuntimeError("provider failed")), LLMDebugLogger(tmp_path)
    )

    with pytest.raises(RuntimeError, match="provider failed"):
        wrapped.chat([Message(role="user", content="prompt")])

    record = next(tmp_path.glob("*.log")).read_text(encoding="utf-8")
    assert "---------- Error ----------\nprovider failed" in record
    assert "---------- Messages ----------" in record


def test_debug_message_summarizes_long_multicontent_image_urls():
    url = "https://img.example/" + "漢" * 130
    messages = build_llm_messages(
        [
            Message(
                role="user",
                multi_content=[
                    MessageContentPart(
                        type="image_url", image_url=ImageURL(url=url)
                    )
                ],
            )
        ]
    )

    assert messages[0].content == f"[image_url: {url[:120]}...({len(url)} chars)]"


def test_chat_debug_stream_forwards_events_and_logs_only_after_completion(tmp_path):
    usage = TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    call = LLMToolCall(id="stream-call", function=FunctionCall(name="run", arguments="{}"))
    stream = [
        StreamResponse(response_type=ResponseType.THINKING, content="reason"),
        StreamResponse(response_type=ResponseType.ANSWER, content="first "),
        StreamResponse(response_type=ResponseType.ANSWER, content="second"),
        StreamResponse(response_type=ResponseType.TOOL_CALL, tool_calls=[call]),
        StreamResponse(response_type=ResponseType.ANSWER, done=True, usage=usage),
    ]
    logger = LLMDebugLogger(tmp_path)
    wrapped = ChatDebugClient(FakeChat(stream=stream), logger)
    output = wrapped.chat_stream([Message(role="user", content="prompt")])

    assert not list(tmp_path.glob("*.log"))
    assert list(output) == stream
    record = next(tmp_path.glob("*.log")).read_text(encoding="utf-8")
    assert "================ Chat Stream ================" in record
    assert "[assistant]\nfirst second\n" in record
    assert "reason" not in record
    assert "func=run" in record
    assert "Prompt: 3, Completion: 2, Total: 5" in record


def test_chat_debug_stream_records_provider_errors_and_preserves_stream_error_events(tmp_path):
    logger = LLMDebugLogger(tmp_path)
    error_stream = [StreamResponse(response_type=ResponseType.ERROR, content="bad chunk")]
    wrapped = ChatDebugClient(FakeChat(stream=error_stream), logger)

    assert list(wrapped.chat_stream([])) == error_stream
    record = next(tmp_path.glob("*.log")).read_text(encoding="utf-8")
    assert "---------- Error ----------\nbad chunk" in record

    (tmp_path / next(tmp_path.glob("*.log")).name).unlink()
    wrapped = ChatDebugClient(
        FakeChat(stream=iter(()), error=RuntimeError("stream broke")), logger
    )
    with pytest.raises(RuntimeError, match="stream broke"):
        wrapped.chat_stream([])
    record = next(tmp_path.glob("*.log")).read_text(encoding="utf-8")
    assert "---------- Error ----------\nstream broke" in record


def test_llm_debug_logger_environment_filename_and_retention(tmp_path):
    disabled = LLMDebugLogger.from_environment({"LLM_DEBUG_LOG": "false"})
    assert not disabled.enabled
    logger = LLMDebugLogger.from_environment(
        {"LLM_DEBUG_LOG": "true", "LOG_PATH": str(tmp_path / "service.log")}
    )
    assert logger.directory == tmp_path / "llm_debug"

    assert build_debug_filename("a/b:c") == "a_b_c.log"
    assert build_debug_filename("../", now=datetime(2025, 1, 2, 3, 4, 5, 678000)) == (
        "20250102_030405.678.log"
    )
    old_file = logger.directory / "old.log"
    old_file.write_text("old", encoding="utf-8")
    old_time = time.time() - (8 * 24 * 60 * 60)
    os.utime(old_file, (old_time, old_time))
    logger.cleanup_old_files()
    assert not old_file.exists()


def test_debug_record_format_has_go_style_sections_and_duration():
    rendered = format_record(
        LLMCallRecord(
            "Chat",
            "model-x",
            duration_seconds=0.0124,
            sections=[RecordSection("Messages", "[user]\nhello\n")],
            error="failed",
        ),
        now=datetime(2025, 1, 2, 3, 4, 5, 678000),
    )

    assert "Time:     2025-01-02 03:04:05.678" in rendered
    assert "Duration: 12ms" in rendered
    assert "---------- Messages ----------\n[user]\nhello\n" in rendered
    assert "---------- Error ----------\nfailed\n" in rendered
