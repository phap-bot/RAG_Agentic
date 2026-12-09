import pytest

from rag_agentic.models.api import API
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.anthropic_messages import AnthropicMessagesSettings
from rag_agentic.models.protocols.anthropic_messages_client import (
    AnthropicMessagesClient,
)
from rag_agentic.models.protocols.openai_completions import RequestSettings
from rag_agentic.models.protocols.openai_completions_client import (
    OpenAICompletionsClient,
)
from rag_agentic.models.protocols.openai_responses import OpenAIResponsesSettings
from rag_agentic.models.protocols.openai_responses_client import OpenAIResponsesClient
from rag_agentic.models.protocols.ollama_client import OllamaChatClient
from rag_agentic.models.chat_factory import create_chat_client


def test_factory_routes_anthropic_messages_protocol_and_settings():
    endpoint = Endpoint(base_url="https://api.anthropic.com", model="claude")
    settings = AnthropicMessagesSettings(thinking_mode="adaptive", supports_effort=True)

    client = create_chat_client(API.ANTHROPIC_MESSAGES, endpoint, settings=settings)

    assert isinstance(client, AnthropicMessagesClient)
    assert client.endpoint is endpoint
    assert client.settings is settings


def test_factory_routes_openai_completions_and_client_configuration():
    endpoint = Endpoint(base_url="https://api.example.com/v1", model="model")
    request_settings = RequestSettings(supports_seed=False)

    client = create_chat_client(
        API.OPENAI_COMPLETIONS,
        endpoint,
        request_settings=request_settings,
        session_id="session-1",
    )

    assert isinstance(client, OpenAICompletionsClient)
    assert client.endpoint is endpoint
    assert client.request_settings is request_settings
    assert client.session_id == "session-1"


def test_factory_routes_openai_responses_and_settings():
    endpoint = Endpoint(base_url="https://api.openai.com/v1", model="gpt-5.6")
    settings = OpenAIResponsesSettings(supports_reasoning_summary=False)

    client = create_chat_client(API.OPENAI_RESPONSES, endpoint, settings=settings)

    assert isinstance(client, OpenAIResponsesClient)
    assert client.endpoint is endpoint
    assert client.settings is settings


def test_factory_routes_ollama_protocol():
    endpoint = Endpoint(base_url="http://localhost:11434", model="qwen3")

    client = create_chat_client(API.OLLAMA, endpoint)

    assert isinstance(client, OllamaChatClient)
    assert client.endpoint is endpoint


def test_factory_routes_native_google_generative_ai_with_reasoning_settings():
    from rag_agentic.models.api import ThinkingLevelMap
    from rag_agentic.models.protocols.google_generative_ai import (
        GoogleGenerativeAISettings,
    )

    endpoint = Endpoint(base_url="https://generativelanguage.googleapis.com/v1beta", model="gemini-3.8-flash")
    settings = GoogleGenerativeAISettings(thinking_mode="level")
    levels = ThinkingLevelMap({"high": "high"})

    client = create_chat_client(
        API.GOOGLE_GENERATIVE_AI,
        endpoint,
        settings=settings,
        thinking_levels=levels,
        reasoning=True,
    )

    assert client.__class__.__name__ == "GoogleGenerativeAIClient"
    assert client.endpoint is endpoint
    assert client.settings is settings
    assert client.thinking_levels is levels
    assert client.reasoning


def test_factory_rejects_unknown_protocol_ids():
    with pytest.raises(ValueError, match="unknown chat API"):
        create_chat_client("custom-api", Endpoint(model="m"))


def test_factory_validates_provider_settings_type():
    with pytest.raises(TypeError, match="AnthropicMessagesSettings"):
        create_chat_client(
            API.ANTHROPIC_MESSAGES,
            Endpoint(model="m"),
            settings={"thinking_mode": "adaptive"},
        )
