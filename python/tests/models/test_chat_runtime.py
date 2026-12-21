import pytest

from rag_agentic.models.chat_concurrency import ConcurrencyChatClient
from rag_agentic.models.chat_runtime import (
    ChatConfig,
    config_from_model,
    create_chat_model,
)
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.ollama_client import OllamaChatClient
from rag_agentic.models.protocols.ollama_service import OllamaService


def test_config_from_model_maps_chat_fields_and_validates_config_maps():
    config = config_from_model(
        {
            "id": "chat-1",
            "name": "deployment",
            "source": "remote",
            "type": "VLLM",
            "parameters": {
                "base_url": "https://provider.example/v1",
                "api_key": "secret",
                "provider": "generic",
                "max_concurrency": 3,
                "extra_config": {"remote_model_name": "wire-name"},
                "custom_headers": {"X-Tenant": "tenant-1"},
                "spec": {"api": "openai-completions"},
            },
        },
        "app-1",
        "app-secret",
    )

    assert config == ChatConfig(
        source="remote",
        model_type="VLLM",
        base_url="https://provider.example/v1",
        model_name="deployment",
        api_key="secret",
        model_id="chat-1",
        provider="generic",
        max_concurrency=3,
        extra_config={"remote_model_name": "wire-name"},
        custom_headers={"X-Tenant": "tenant-1"},
        spec={"api": "openai-completions"},
        app_id="app-1",
        app_secret="app-secret",
    )
    assert config_from_model(None) is None

    with pytest.raises(ValueError, match="string keys and values"):
        config_from_model(
            {"parameters": {"extra_config": {"max_tokens": 10}}}
        )


def test_create_remote_chat_resolves_runtime_and_uses_runtime_decorators():
    client = object()
    resolved = type("Resolved", (), {"create_client": lambda self: client})()

    class Runtime:
        def __init__(self):
            self.reference = None

        def resolve(self, reference):
            self.reference = reference
            return resolved

    runtime = Runtime()
    config = ChatConfig(
        source="remote",
        model_type="VLLM",
        base_url="https://provider.example/v1",
        model_name="deployment",
        api_key="secret",
        model_id="chat-1",
        provider="generic",
        max_concurrency=4,
        extra_config={"api": "openai-completions"},
        custom_headers={"X-Tenant": "tenant-1"},
        spec={"api": "openai-completions"},
        app_id="app-1",
        app_secret="app-secret",
    )

    result = create_chat_model(config, runtime=runtime)

    assert result is client
    assert runtime.reference.provider == "generic"
    assert runtime.reference.model == "deployment"
    assert runtime.reference.model_type == "VLLM"
    assert runtime.reference.base_url == "https://provider.example/v1"
    assert runtime.reference.api_key == "secret"
    assert runtime.reference.model_id == "chat-1"
    assert runtime.reference.max_concurrency == 4
    assert runtime.reference.custom_headers == {"X-Tenant": "tenant-1"}
    assert runtime.reference.app_secret == "app-secret"


def test_create_local_chat_uses_ollama_service_and_standard_decorators():
    service = OllamaService(base_url="http://ollama.test:1234")
    client = create_chat_model(
        ChatConfig(
            source="local", model_name="qwen3", model_id="local-1", max_concurrency=2
        ),
        ollama_service=service,
    )

    assert isinstance(client, ConcurrencyChatClient)
    assert client.max_concurrency == 2
    assert isinstance(client.inner, OllamaChatClient)
    assert client.inner.endpoint == Endpoint(
        base_url="http://ollama.test:1234", model="qwen3", model_id="local-1"
    )
    assert client.inner.service is service


def test_create_chat_rejects_unsupported_source():
    with pytest.raises(ValueError, match="unsupported chat model source"):
        create_chat_model(ChatConfig(source="remote-provider"))
