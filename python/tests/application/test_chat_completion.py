from dataclasses import dataclass
import logging
import re

import pytest

from rag_agentic.application.chat_completion import (
    ChatCompletionConfig,
    build_chat_options,
    complete_chat,
    complete_knowledge_chat,
    prompt_prefix_fingerprint,
    profile_chat_route_request,
)
from rag_agentic.models import chat_langfuse
from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    Tool,
    ToolCall,
)
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.models.usage_log import log_usage


@dataclass
class RecordingChat:
    response: ChatResponse

    def chat(self, messages, options):
        self.messages = messages
        self.options = options
        self.metadata = chat_langfuse._llm_call_metadata.get()
        log_usage("chat-model", self.response.usage)
        return self.response


def test_build_chat_options_maps_summary_configuration_and_sanitizes_effort(caplog):
    options = build_chat_options(
        ChatCompletionConfig(
            temperature=0.4,
            top_p=0.8,
            seed=17,
            max_tokens=100,
            max_completion_tokens=80,
            frequency_penalty=0.2,
            presence_penalty=0.3,
            thinking=False,
            reasoning_effort="not-a-real-level",
        ),
        "session-1",
    )

    assert options == Options(
        temperature=0.4,
        top_p=0.8,
        seed=17,
        max_tokens=100,
        max_completion_tokens=80,
        frequency_penalty=0.2,
        presence_penalty=0.3,
        thinking=False,
        prompt_cache_key="session-1",
    )
    assert "ignoring invalid reasoning_effort" in caplog.text


def test_completion_encodes_protocol_decodes_response_and_sets_call_metadata():
    registry = ModelContextRegistry()
    response = ChatResponse(content="Answer with <res://0001>")
    model = RecordingChat(response)
    request_messages = [
        Message(role="system", content="Use evidence."),
        Message(role="user", content="Question"),
    ]
    options = Options(prompt_cache_key="session-a")

    result = complete_chat(
        model,
        request_messages,
        options,
        model_context=registry,
        purpose="knowledge_qa",
    )

    assert result is response
    assert "Resource handle protocol" in model.messages[0].content
    assert model.messages[0].content.startswith("Use evidence.")
    assert model.messages[1].content == "Question"
    assert request_messages[0].content == "Use evidence."
    purpose, fingerprint = model.metadata
    assert purpose == "knowledge_qa"
    assert re.fullmatch(r"[0-9a-f]{16}", fingerprint)
    assert result.content == "Answer with <>"


def test_prefix_fingerprint_ignores_dynamic_turn_content_but_tracks_system_prompt():
    options = Options()
    first = [Message(role="system", content="Stable"), Message(role="user", content="A")]
    changed_turn = [
        Message(role="system", content="Stable"),
        Message(role="user", content="B"),
    ]
    changed_system = [
        Message(role="system", content="Different"),
        Message(role="user", content="A"),
    ]

    assert prompt_prefix_fingerprint(first, options) == prompt_prefix_fingerprint(
        changed_turn, options
    )
    assert prompt_prefix_fingerprint(first, options) != prompt_prefix_fingerprint(
        changed_system, options
    )


def test_route_request_profile_matches_go_token_image_and_provider_state_scan():
    messages = [
        Message(
            role="user",
            content="你好",
            images=["inline-image"],
            multi_content=[
                MessageContentPart(type="text", text="hi"),
                MessageContentPart(type="image_url", image_url=ImageURL("https://img")),
            ],
            tool_calls=[
                ToolCall(
                    function=FunctionCall(name="lookup", arguments="{}"),
                    provider_metadata={"signed": True},
                )
            ],
        )
    ]
    options = Options(
        runtime_notice="notice",
        format={"type": "json_object"},
        tools=[Tool(function=FunctionDef(name="search", description="query", parameters={"q": "string"}))],
    )

    profile = profile_chat_route_request(messages, options)

    expected = 2075
    assert profile.estimated_input_tokens == expected
    assert profile.has_images is True
    assert profile.opaque_provider_state is True


def test_route_request_profile_uses_utf8_runes_and_allows_empty_options():
    profile = profile_chat_route_request([Message(role="user", content="你好")], None)
    assert profile.estimated_input_tokens == 6
    assert profile.has_images is False
    assert profile.opaque_provider_state is False


def test_provider_failure_propagates_and_call_metadata_is_reset():
    class FailedChat:
        def chat(self, _messages, _options):
            raise RuntimeError("provider rejected request")

    with pytest.raises(RuntimeError, match="provider rejected request"):
        complete_chat(FailedChat(), [Message(role="system", content="policy")], Options())

    assert chat_langfuse._llm_call_metadata.get() == ("", "")


def test_knowledge_completion_resolves_tenant_model_and_applies_session_settings(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")
    model = RecordingChat(ChatResponse(content="answer"))

    class ModelService:
        def get_chat_model(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (42, "chat-model")
            return model

    result = complete_knowledge_chat(
        ModelService(),
        tenant_id=42,
        model_id="chat-model",
        session_id="session-42",
        config=ChatCompletionConfig(max_completion_tokens=512, reasoning_effort="high"),
        messages=[Message(role="system", content="policy")],
    )

    assert result.content == "answer"
    assert model.options.max_completion_tokens == 512
    assert model.options.reasoning_effort == "high"
    assert model.options.prompt_cache_key == "session-42"
    assert "session_id=session-42" in caplog.text
