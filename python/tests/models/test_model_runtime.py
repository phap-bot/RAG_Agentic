import pytest
import importlib
import os

import rag_agentic.models.endpoint as endpoint_module
from rag_agentic.models.api import API, FunctionDef, Options, Tool
from rag_agentic.models.embedding_contracts import EmbeddingAPI
from rag_agentic.models.protocols.anthropic_messages_client import (
    AnthropicMessagesClient,
)
from rag_agentic.models.protocols.openai_responses_client import OpenAIResponsesClient
from rag_agentic.models.runtime import ModelCost, ModelRef, ModelRuntime


def test_runtime_finds_catalog_cost_by_model_type():
    runtime = ModelRuntime()

    assert runtime.find_model_cost(
        "openai", "text-embedding-3-small", "Embedding"
    ) == ModelCost(input=0.02)
    assert runtime.find_model_cost("openai", "text-embedding-3-small", "Rerank") is None


def test_runtime_resolves_openai_embedding_settings_and_remote_model_name():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="openai",
            model="text-embedding-3-small",
            base_url="https://openai-relay.example.com/v1",
            api_key="secret",
            model_id="embedding-row",
            extra={"remote_model_name": "embedding-alias"},
        )
    )
    assert resolved.provider == "openai"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.cataloged
    assert resolved.remote_model == "embedding-alias"
    assert resolved.endpoint.model == "embedding-alias"
    assert resolved.endpoint.model_id == "embedding-row"
    assert (
        resolved.endpoint.resolve("/embeddings")
        == "https://openai-relay.example.com/v1/embeddings"
    )
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.max_batch_size == 2048
    assert not resolved.accepts_images
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"


def test_openrouter_embedding_uses_provider_url_and_compatibility_defaults():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="openrouter",
            model="openai/text-embedding-3-small",
            api_key="openrouter-secret",
        )
    )

    assert resolved.provider == "openrouter"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://openrouter.ai/api/v1"
    assert resolved.endpoint.resolve("/embeddings") == (
        "https://openrouter.ai/api/v1/embeddings"
    )
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.max_batch_size == 0
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer openrouter-secret"

    detected = ModelRuntime().resolve_embedding(
        ModelRef(
            model="openai/text-embedding-3-small",
            base_url="https://openrouter.ai/api/v1",
            api_key="openrouter-secret",
        )
    )
    assert detected.provider == "openrouter"


def test_novita_embedding_uses_only_its_documented_compatibility_defaults():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="novita",
            model="qwen/qwen3-embedding-0.6b",
            api_key="novita-secret",
        )
    )

    assert resolved.provider == "novita"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://api.novita.ai/openai/v1"
    assert resolved.cataloged
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == ""
    assert resolved.settings.max_batch_size == 0
    assert not resolved.settings.accepts_truncate_prompt_tokens
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer novita-secret"

    detected = ModelRuntime().resolve_embedding(
        ModelRef(
            model="qwen/qwen3-embedding-0.6b",
            base_url="https://api.novita.ai/openai/v1",
            api_key="novita-secret",
        )
    )
    assert detected.provider == "novita"


def test_requesty_embedding_uses_openai_gateway_dimensions_and_encoding():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="requesty",
            model="openai/text-embedding-3-small",
            api_key="requesty-secret",
        )
    )

    assert resolved.provider == "requesty"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://router.requesty.ai/v1"
    assert not resolved.cataloged
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.max_batch_size == 0
    assert not resolved.settings.accepts_truncate_prompt_tokens
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer requesty-secret"

    detected = runtime.resolve_embedding(
        ModelRef(
            model="openai/text-embedding-3-small",
            base_url="https://router.requesty.ai/v1",
            api_key="requesty-secret",
        )
    )
    assert detected.provider == "requesty"


def test_runcrate_embedding_resolves_encoding_dimensions_and_auth():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="runcrate",
            model="Qwen/Qwen3-Embedding-8B",
            api_key="runcrate-secret",
        )
    )

    assert resolved.provider == "runcrate"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://api.runcrate.ai/v1"
    assert resolved.endpoint.resolve("/embeddings") == (
        "https://api.runcrate.ai/v1/embeddings"
    )
    assert resolved.cataloged
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer runcrate-secret"

    detected = runtime.resolve_embedding(
        ModelRef(
            model="BAAI/bge-m3",
            base_url="https://api.runcrate.ai/v1",
            api_key="runcrate-secret",
        )
    )
    assert detected.provider == "runcrate"

    with pytest.raises(ValueError, match="API key is required for runcrate"):
        runtime.resolve_embedding(
            ModelRef(provider="runcrate", model="Qwen/Qwen3-Embedding-8B")
        )


def test_hunyuan_embedding_uses_fixed_dimension_openai_contract():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="hunyuan",
            model="hunyuan-embedding",
            api_key="hunyuan-secret",
        )
    )

    assert resolved.provider == "hunyuan"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://api.hunyuan.cloud.tencent.com/v1"
    assert resolved.cataloged
    assert not resolved.settings.send_encoding_format
    assert not resolved.settings.dimensions_field
    assert not resolved.settings.accepts_truncate_prompt_tokens
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer hunyuan-secret"

    detected = runtime.resolve_embedding(
        ModelRef(
            model="hunyuan-embedding",
            base_url="https://api.hunyuan.cloud.tencent.com/v1",
            api_key="hunyuan-secret",
        )
    )
    assert detected.provider == "hunyuan"

    with pytest.raises(ValueError, match="API key is required for Tencent Hunyuan"):
        runtime.resolve_embedding(
            ModelRef(provider="hunyuan", model="hunyuan-embedding")
        )


def test_qianfan_embedding_resolves_batch_limits_and_encoding_contract():
    runtime = ModelRuntime()
    embedding = runtime.resolve_embedding(
        ModelRef(provider="qianfan", model="embedding-v1", api_key="qianfan-secret")
    )

    assert embedding.provider == "qianfan"
    assert embedding.protocol == EmbeddingAPI.OPENAI
    assert embedding.base_url == "https://qianfan.baidubce.com/v2"
    assert embedding.cataloged
    assert embedding.settings.send_encoding_format
    assert not embedding.settings.dimensions_field
    assert embedding.settings.max_batch_size == 16
    headers = {}
    embedding.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer qianfan-secret"

    tao = runtime.resolve_embedding(
        ModelRef(provider="qianfan", model="tao-8k", api_key="qianfan-secret")
    )
    assert tao.cataloged
    assert tao.settings.max_batch_size == 1

    detected = runtime.resolve_embedding(
        ModelRef(
            model="embedding-v1",
            base_url="https://qianfan.baidubce.com/v2",
            api_key="qianfan-secret",
        )
    )
    assert detected.provider == "qianfan"

    with pytest.raises(ValueError, match="API key is required for Baidu Qianfan"):
        runtime.resolve_embedding(
            ModelRef(provider="qianfan", model="embedding-v1")
        )


def test_jina_embedding_resolves_text_and_image_contracts():
    runtime = ModelRuntime()
    text_model = runtime.resolve_embedding(
        ModelRef(
            provider="jina",
            model="jina-embeddings-v3",
            api_key="jina-secret",
        )
    )

    assert text_model.provider == "jina"
    assert text_model.protocol == EmbeddingAPI.OPENAI
    assert text_model.base_url == "https://api.jina.ai/v1"
    assert text_model.cataloged
    assert not text_model.settings.send_encoding_format
    assert text_model.settings.dimensions_field == "dimensions"
    assert text_model.settings.truncate_field == "truncate"
    assert text_model.settings.truncate_value == "true"
    headers = {}
    text_model.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer jina-secret"

    image_model = runtime.resolve_embedding(
        ModelRef(
            provider="jina",
            model="jina-embeddings-v5-omni-small",
            api_key="jina-secret",
        )
    )
    assert image_model.accepts_images
    assert image_model.settings.image_field == "image"
    assert image_model.settings.max_image_bytes == 5_000_000

    detected = runtime.resolve_embedding(
        ModelRef(
            model="jina-embeddings-v3",
            base_url="https://api.jina.ai/v1",
            api_key="jina-secret",
        )
    )
    assert detected.provider == "jina"

    with pytest.raises(ValueError, match="API key is required for Jina AI"):
        runtime.resolve_embedding(
            ModelRef(provider="jina", model="jina-embeddings-v3")
        )


def test_nvidia_embedding_resolves_input_type_and_truncation_contract():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="nvidia",
            model="nvidia/nemotron-3-embed-1b",
            api_key="nvidia-secret",
        )
    )

    assert resolved.provider == "nvidia"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://integrate.api.nvidia.com/v1"
    assert resolved.cataloged
    assert resolved.settings.send_encoding_format
    assert resolved.settings.input_type_field == "input_type"
    assert resolved.settings.input_type_values == {
        "document": "passage",
        "query": "query",
    }
    assert resolved.settings.truncate_field == "truncate"
    assert resolved.settings.truncate_value == "END"
    assert not resolved.settings.dimensions_field
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer nvidia-secret"

    detected = runtime.resolve_embedding(
        ModelRef(
            model="nvidia/nemotron-3-embed-1b",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="nvidia-secret",
        )
    )
    assert detected.provider == "nvidia"

    with pytest.raises(ValueError, match="API key is required for NVIDIA"):
        runtime.resolve_embedding(
            ModelRef(provider="nvidia", model="nvidia/nemotron-3-embed-1b")
        )


def test_gpustack_embedding_requires_deployment_url_and_api_key():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="gpustack",
            model="bge-m3",
            base_url="https://gpustack.example/v1",
            api_key="gpustack-secret",
        )
    )

    assert resolved.provider == "gpustack"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://gpustack.example/v1"
    assert not resolved.cataloged
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.accepts_truncate_prompt_tokens
    assert resolved.settings.truncate_prompt_tokens == 511
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer gpustack-secret"

    detected = runtime.resolve_embedding(
        ModelRef(
            model="bge-m3",
            base_url="https://my-gpustack.example/v1",
            api_key="gpustack-secret",
        )
    )
    assert detected.provider == "gpustack"

    defaulted = runtime.resolve_embedding(
        ModelRef(provider="gpustack", model="bge-m3", api_key="secret")
    )
    assert defaulted.base_url == "http://your_gpustack_server_url/v1"
    with pytest.raises(ValueError, match="API key is required for GPUStack provider"):
        runtime.resolve_embedding(
            ModelRef(
                provider="gpustack",
                model="bge-m3",
                base_url="https://gpustack.example/v1",
            )
        )


def test_openrouter_chat_uses_vendor_reasoning_cache_and_catalog_overrides():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openrouter",
            model="openai/gpt-5.5",
            api_key="openrouter-secret",
        )
    )

    assert resolved.provider == "openrouter"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.base_url == "https://openrouter.ai/api/v1"
    assert resolved.endpoint.resolve("/chat/completions") == (
        "https://openrouter.ai/api/v1/chat/completions"
    )
    assert resolved.cataloged
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.request_settings.prompt_cache_key
    assert not resolved.request_settings.supports_temperature
    assert resolved.thinking_settings.format == "openrouter"
    assert resolved.thinking_settings.supports_reasoning_effort
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.thinking_levels.value("max") == "xhigh"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer openrouter-secret"

    body = resolved.create_client().build_request_body(
        [],
        Options(reasoning_effort="max", prompt_cache_key="conversation-1"),
        stream=False,
    )
    assert body["reasoning"] == {"effort": "xhigh"}
    assert body["prompt_cache_key"] == "conversation-1"
    off_body = resolved.create_client().build_request_body(
        [], Options(reasoning_effort="off"), stream=False
    )
    assert off_body["reasoning"] == {"enabled": False}

    anthropic = ModelRuntime().resolve(
        ModelRef(provider="openrouter", model="anthropic/claude-haiku-5.5")
    )
    assert anthropic.request_settings.cache_control_format == "anthropic"
    assert anthropic.thinking_levels.supports("off")

    uncataloged = ModelRuntime().resolve(
        ModelRef(provider="openrouter", model="custom/reasoning-model")
    )
    assert uncataloged.thinking_levels.value("xhigh") == "xhigh"
    assert uncataloged.thinking_levels.value("max") == "max"

    detected = ModelRuntime().resolve(
        ModelRef(
            model="openai/gpt-5.5",
            base_url="https://openrouter.ai/api/v1",
            api_key="openrouter-secret",
        )
    )
    assert detected.provider == "openrouter"


def test_azure_openai_embedding_uses_v1_endpoint_and_provider_defaults():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="azure_openai",
            model="my-deployment",
            base_url="https://resource.openai.azure.com",
            api_key="azure-secret",
        )
    )

    assert resolved.provider == "azure_openai"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.endpoint.url == (
        "https://resource.openai.azure.com/openai/v1/embeddings"
    )
    assert resolved.endpoint.model == "my-deployment"
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.max_batch_size == 0
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers == {"api-key": "azure-secret"}

    explicit_v1_root = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="azure_openai",
            model="my-deployment",
            base_url="https://resource.openai.azure.com/openai/v1",
            api_key="azure-secret",
        )
    )
    assert explicit_v1_root.endpoint.url == (
        "https://resource.openai.azure.com/openai/v1/embeddings"
    )


def test_azure_openai_embedding_legacy_route_uses_remote_deployment_and_version():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="azure_openai",
            model="local-alias",
            base_url="https://resource.openai.azure.com",
            api_key="azure-secret",
            extra={
                "remote_model_name": "deployment with space",
                "api_version": "2024-10-21",
            },
        )
    )

    assert resolved.remote_model == "deployment with space"
    assert resolved.endpoint.url == (
        "https://resource.openai.azure.com/openai/deployments/"
        "deployment%20with%20space/embeddings"
    )
    assert resolved.endpoint.query == {"api-version": "2024-10-21"}
    assert resolved.endpoint.resolve("/ignored").endswith(
        "?api-version=2024-10-21"
    )


def test_azure_openai_embedding_allows_runtime_resolution_without_an_api_key():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="azure_openai",
            model="my-deployment",
            base_url="https://resource.openai.azure.com",
        )
    )

    assert resolved.endpoint.auth is None


def test_runtime_resolves_gemini_chat_api_and_google_api_key_header():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="secret",
            model_id="chat-row",
        )
    )

    assert resolved.provider == "gemini"
    assert resolved.protocol == API.GOOGLE_GENERATIVE_AI
    assert resolved.cataloged
    assert resolved.endpoint.base_url == "https://generativelanguage.googleapis.com/v1beta"
    assert resolved.endpoint.model_id == "chat-row"
    assert resolved.reasoning
    assert resolved.google_settings.thinking_mode == "budget"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["x-goog-api-key"] == "secret"


def test_runtime_resolves_deepseek_vendor_defaults_and_thinking_contract():
    resolved = ModelRuntime().resolve(
        ModelRef(provider="deepseek", model="deepseek-v4-pro", api_key="secret")
    )

    assert resolved.provider == "deepseek"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.base_url == "https://api.deepseek.com/v1"
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert not resolved.request_settings.supports_store
    assert resolved.request_settings.tool_choice_modes == ("none", "auto")
    assert resolved.thinking_settings.format == "thinking-type"
    assert resolved.thinking_settings.supports_reasoning_effort
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.cost == ModelCost(input=0.66, output=1.98, cache_read=0.022)
    assert resolved.thinking_levels.value("medium") == "high"
    assert resolved.thinking_levels.value("xhigh") == "max"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"

    body = resolved.create_client().build_request_body(
        [], Options(max_tokens=1024, reasoning_effort="medium"), stream=False
    )
    assert body["max_tokens"] > 0
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "high"


def test_runtime_detects_deepseek_by_url_and_requires_native_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(model="deepseek-v4-pro", base_url="https://api.deepseek.com/v1", api_key="key")
    )
    assert resolved.provider == "deepseek"
    assert resolved.protocol == API.OPENAI_COMPLETIONS

    with pytest.raises(ValueError, match="DeepSeek provider: API key is required"):
        ModelRuntime().resolve(
            ModelRef(provider="deepseek", model="deepseek-v4-pro")
        )


def test_novita_chat_uses_max_tokens_and_top_level_thinking_switch():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="novita",
            model="moonshotai/kimi-k3",
            api_key="novita-secret",
        )
    )

    assert resolved.provider == "novita"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.base_url == "https://api.novita.ai/openai/v1"
    assert resolved.endpoint.resolve("/chat/completions") == (
        "https://api.novita.ai/openai/v1/chat/completions"
    )
    assert resolved.cataloged
    assert resolved.reasoning
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.thinking_settings.format == "enable-thinking"
    assert not resolved.thinking_settings.supports_reasoning_effort
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer novita-secret"

    client = resolved.create_client()
    default_body = client.build_request_body(
        [], Options(max_tokens=100), stream=False
    )
    assert default_body["max_tokens"] == 100
    assert "max_completion_tokens" not in default_body
    assert "enable_thinking" not in default_body

    enabled = client.build_request_body(
        [], Options(max_tokens=100, thinking=True), stream=False
    )
    assert enabled["enable_thinking"] is True
    assert "reasoning_effort" not in enabled

    graded = client.build_request_body(
        [], Options(max_tokens=100, reasoning_effort="high"), stream=False
    )
    assert graded["enable_thinking"] is True
    assert "reasoning_effort" not in graded

    disabled = client.build_request_body(
        [], Options(max_tokens=100, thinking=False), stream=False
    )
    assert disabled["enable_thinking"] is False

    detected = ModelRuntime().resolve(
        ModelRef(
            model="moonshotai/kimi-k3",
            base_url="https://api.novita.ai/openai/v1",
            api_key="novita-secret",
        )
    )
    assert detected.provider == "novita"


def test_requesty_chat_resolves_effort_mapping_and_catalog_overrides():
    runtime = ModelRuntime()
    openai = runtime.resolve(
        ModelRef(
            provider="requesty",
            model="openai/gpt-5.5",
            api_key="requesty-secret",
        )
    )

    assert openai.provider == "requesty"
    assert openai.protocol == API.OPENAI_COMPLETIONS
    assert openai.base_url == "https://router.requesty.ai/v1"
    assert openai.endpoint.resolve("/chat/completions") == (
        "https://router.requesty.ai/v1/chat/completions"
    )
    assert openai.cataloged
    assert openai.request_settings.max_tokens_field == "max_tokens"
    assert openai.thinking_settings.format == "openai"
    assert openai.thinking_settings.supports_reasoning_effort
    assert openai.thinking_levels.value("minimal") == "min"
    assert openai.thinking_levels.value("max") == "xhigh"
    headers = {}
    openai.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer requesty-secret"

    client = openai.create_client()
    body = client.build_request_body(
        [], Options(max_tokens=100, reasoning_effort="max"), stream=False
    )
    assert body["max_tokens"] == 100
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == "xhigh"

    off = client.build_request_body(
        [], Options(max_tokens=100, thinking=False), stream=False
    )
    assert off["reasoning_effort"] == "none"

    anthropic = runtime.resolve(
        ModelRef(provider="requesty", model="anthropic/claude-opus-5")
    )
    assert not anthropic.thinking_levels.supports("off")
    assert anthropic.thinking_levels.value("max") == "max"
    assert "reasoning_effort" not in anthropic.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )

    uncataloged = runtime.resolve(
        ModelRef(provider="requesty", model="acme/custom-model")
    )
    assert not uncataloged.cataloged
    assert uncataloged.thinking_levels.value("off") == "none"
    assert uncataloged.thinking_levels.value("minimal") == "min"
    assert uncataloged.thinking_levels.value("xhigh") == "xhigh"
    assert uncataloged.thinking_levels.value("max") == "max"

    detected = runtime.resolve(
        ModelRef(
            model="openai/gpt-5.5",
            base_url="https://router.requesty.ai/v1",
            api_key="requesty-secret",
        )
    )
    assert detected.provider == "requesty"


def test_runcrate_chat_uses_openai_reasoning_and_model_off_overrides():
    runtime = ModelRuntime()
    deepseek = runtime.resolve(
        ModelRef(
            provider="runcrate",
            model="deepseek-ai/DeepSeek-V4.1-Flash",
            api_key="runcrate-secret",
        )
    )

    assert deepseek.provider == "runcrate"
    assert deepseek.protocol == API.OPENAI_COMPLETIONS
    assert deepseek.base_url == "https://api.runcrate.ai/v1"
    assert deepseek.endpoint.resolve("/chat/completions") == (
        "https://api.runcrate.ai/v1/chat/completions"
    )
    assert deepseek.cataloged
    assert deepseek.request_settings.max_tokens_field == "max_tokens"
    assert deepseek.thinking_settings.format == "openai"
    assert deepseek.thinking_settings.supports_reasoning_effort
    assert deepseek.thinking_levels.value("off") == "none"
    assert deepseek.thinking_levels.value("max") == "max"
    headers = {}
    deepseek.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer runcrate-secret"

    client = deepseek.create_client()
    body = client.build_request_body(
        [], Options(max_tokens=100, reasoning_effort="max"), stream=False
    )
    assert body["max_tokens"] == 100
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == "max"

    off = client.build_request_body(
        [], Options(max_tokens=100, thinking=False), stream=False
    )
    assert off["reasoning_effort"] == "none"

    always_on = runtime.resolve(
        ModelRef(
            provider="runcrate",
            model="zai-org/GLM-5.3",
            api_key="runcrate-secret",
        )
    )
    assert not always_on.thinking_levels.supports("off")
    assert "reasoning_effort" not in always_on.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )

    detected = runtime.resolve(
        ModelRef(
            model="deepseek-ai/DeepSeek-V4.1-Flash",
            base_url="https://api.runcrate.ai/v1",
            api_key="runcrate-secret",
        )
    )
    assert detected.provider == "runcrate"

    with pytest.raises(ValueError, match="API key is required for runcrate"):
        runtime.resolve(ModelRef(provider="runcrate", model="deepseek-ai/DeepSeek-V4.1-Flash"))


def test_runtime_resolves_aliyun_chat_vendor_and_hybrid_thinking_defaults():
    resolved = ModelRuntime().resolve(
        ModelRef(provider="aliyun", model="qwen3.8-max", api_key="secret")
    )
    assert resolved.provider == "aliyun"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.request_settings.cache_control_format == "anthropic"
    assert resolved.thinking_settings.format == "enable-thinking"
    assert resolved.thinking_settings.thinking_always_send
    assert resolved.thinking_settings.thinking_disable_on_non_stream
    assert resolved.thinking_settings.thinking_budget_field == "thinking_budget"
    assert resolved.thinking_settings.thinking_budget_excludes_effort
    assert resolved.thinking_levels.value("high") == "medium"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"

    client = resolved.create_client()
    streamed = client.build_request_body(
        [], Options(reasoning_effort="high", thinking_budget_tokens=2048), stream=True
    )
    assert streamed["enable_thinking"] is True
    assert streamed["reasoning_effort"] == "medium"
    assert "thinking_budget" not in streamed
    non_streamed = client.build_request_body(
        [], Options(reasoning_effort="high"), stream=False
    )
    assert non_streamed["enable_thinking"] is False


def test_runtime_detects_aliyun_by_base_url_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="qwen3.8-max",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "aliyun"
    with pytest.raises(ValueError, match="API key is required for Alibaba Cloud DashScope"):
        ModelRuntime().resolve(
            ModelRef(provider="aliyun", model="qwen3.8-max")
        )


def test_runtime_resolves_hunyuan_provider_and_thinking_models():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(provider="hunyuan", model="hunyuan-a13b", api_key="secret")
    )
    assert resolved.provider == "hunyuan"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.base_url == "https://api.hunyuan.cloud.tencent.com/v1"
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.request_settings.tool_choice_modes == ("none", "auto")
    assert resolved.thinking_settings.format == "enable-thinking"
    assert resolved.reasoning
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = resolved.create_client().build_request_body(
        [], Options(thinking=True, max_tokens=1024), stream=False
    )
    assert body["max_tokens"] == 1024
    assert body["enable_thinking"] is True

    always_thinking = runtime.resolve(
        ModelRef(provider="hunyuan", model="hunyuan-t1-latest", api_key="secret")
    )
    assert always_thinking.thinking_levels.values["off"] is None
    off_body = always_thinking.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )
    assert "enable_thinking" not in off_body


def test_runtime_detects_hunyuan_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="hunyuan-a13b",
            base_url="https://api.hunyuan.cloud.tencent.com/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "hunyuan"
    with pytest.raises(ValueError, match="API key is required for Tencent Hunyuan"):
        ModelRuntime().resolve(
            ModelRef(provider="hunyuan", model="hunyuan-a13b")
        )


def test_runtime_resolves_moonshot_vendor_and_model_level_thinking_overrides():
    runtime = ModelRuntime()
    kimi = runtime.resolve(
        ModelRef(provider="moonshot", model="kimi-k3", api_key="secret")
    )
    assert kimi.provider == "moonshot"
    assert kimi.protocol == API.OPENAI_COMPLETIONS
    assert kimi.base_url == "https://api.moonshot.ai/v1"
    assert kimi.request_settings.max_tokens_field == "max_completion_tokens"
    assert not kimi.request_settings.supports_temperature
    assert kimi.request_settings.tool_choice_modes == ("none", "auto", "required")
    assert kimi.thinking_settings.format == "openai"
    assert kimi.thinking_settings.supports_reasoning_effort
    assert kimi.response_settings.prompt_cache_accounting
    headers = {}
    kimi.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = kimi.create_client().build_request_body(
        [], Options(reasoning_effort="high", temperature=0.2), stream=False
    )
    assert body["reasoning_effort"] == "high"
    assert "temperature" not in body

    k27 = runtime.resolve(
        ModelRef(provider="moonshot", model="kimi-k2.7-code", api_key="secret")
    )
    assert k27.thinking_settings.format == "thinking-type"
    assert k27.thinking_levels.values["off"] is None
    off_body = k27.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )
    assert "thinking" not in off_body


def test_runtime_detects_moonshot_hosts_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="kimi-k3",
            base_url="https://api.moonshot.cn/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "moonshot"
    assert resolved.base_url == "https://api.moonshot.cn/v1"
    with pytest.raises(ValueError, match="API key is required for Moonshot AI"):
        ModelRuntime().resolve(ModelRef(provider="moonshot", model="kimi-k3"))


def test_runtime_resolves_lkeap_chat_and_deepseek_thinking_behavior():
    runtime = ModelRuntime()
    v32 = runtime.resolve(
        ModelRef(provider="lkeap", model="deepseek-v3.2", api_key="secret")
    )
    assert v32.provider == "lkeap"
    assert v32.protocol == API.OPENAI_COMPLETIONS
    assert v32.base_url == "https://api.lkeap.cloud.tencent.com/v1"
    assert v32.request_settings.max_tokens_field == "max_tokens"
    assert v32.thinking_settings.format == "thinking-type"
    assert v32.reasoning
    headers = {}
    v32.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = v32.create_client().build_request_body(
        [], Options(thinking=True, max_tokens=2048), stream=False
    )
    assert body["max_tokens"] == 2048
    assert body["thinking"] == {"type": "enabled"}

    r1 = runtime.resolve(
        ModelRef(provider="lkeap", model="deepseek-r1-0528", api_key="secret")
    )
    assert r1.thinking_levels.values["off"] is None
    assert "thinking" not in r1.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )

    v3_0324 = runtime.resolve(
        ModelRef(provider="lkeap", model="deepseek-v3-0324", api_key="secret")
    )
    assert not v3_0324.reasoning
    assert v3_0324.thinking_settings.format == "none"


def test_runtime_detects_lkeap_chat_host_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="deepseek-v3.2",
            base_url="https://api.lkeap.cloud.tencent.com/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "lkeap"
    with pytest.raises(ValueError, match="API key is required for Tencent Cloud LKEAP"):
        ModelRuntime().resolve(
            ModelRef(provider="lkeap", model="deepseek-v3.2")
        )


def test_runtime_resolves_longcat_endpoint_auth_and_thinking_profile():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(provider="longcat", model="LongCat-2.0", api_key="secret")
    )
    assert resolved.provider == "longcat"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.base_url == "https://api.longcat.chat/openai/v1"
    assert resolved.cataloged and resolved.reasoning
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.thinking_settings.format == "thinking-type"
    assert not resolved.thinking_settings.supports_reasoning_effort
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = resolved.create_client().build_request_body(
        [], Options(thinking=True, max_tokens=512), stream=False
    )
    assert body["max_tokens"] == 512
    assert body["thinking"] == {"type": "enabled"}

    retired = runtime.resolve(
        ModelRef(provider="longcat", model="LongCat-Flash-Thinking", api_key="secret")
    )
    assert retired.thinking_levels.values["off"] is None
    assert "thinking" not in retired.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )


def test_runtime_detects_longcat_host_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="LongCat-2.0",
            base_url="https://api.longcat.chat/openai/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "longcat"
    with pytest.raises(ValueError, match="API key is required for LongCat AI"):
        ModelRuntime().resolve(
            ModelRef(provider="longcat", model="LongCat-2.0")
        )


def test_runtime_resolves_minimax_chat_and_anthropic_facade_profiles():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(provider="minimax", model="MiniMax-M2.7", api_key="secret")
    )
    assert resolved.provider == "minimax"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.base_url == "https://api.minimax.cn/v1"
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.thinking_settings.format == "thinking-type"
    assert resolved.thinking_settings.thinking_enabled_value == "adaptive"
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.thinking_levels.values["off"] is None
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    assert "thinking" not in resolved.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )

    m4 = runtime.resolve(
        ModelRef(provider="minimax", model="MiniMax-M4", api_key="key")
    )
    assert m4.request_settings.max_tokens_field == "max_tokens"
    assert m4.thinking_settings.supports_reasoning_effort
    assert m4.thinking_levels.value("xhigh") == "xhigh"

    anthropic = runtime.resolve(
        ModelRef(
            provider="minimax", model="MiniMax-M4",
            base_url="https://api.minimax.io/anthropic", api_key="key",
        )
    )
    assert anthropic.protocol == API.ANTHROPIC_MESSAGES
    assert anthropic.settings.thinking_mode == "adaptive"
    assert anthropic.settings.supports_effort


def test_runtime_detects_minimax_regions_and_requires_api_key():
    global_endpoint = ModelRuntime().resolve(
        ModelRef(
            model="MiniMax-M3",
            base_url="https://api.minimax.io/v1",
            api_key="key",
        )
    )
    assert global_endpoint.provider == "minimax"
    assert global_endpoint.base_url == "https://api.minimax.io/v1"
    with pytest.raises(ValueError, match="API key is required for MiniMax"):
        ModelRuntime().resolve(
            ModelRef(provider="minimax", model="MiniMax-M3")
        )


def test_runtime_resolves_nvidia_profiles_and_catalog_protocol_overrides():
    runtime = ModelRuntime()
    nemotron = runtime.resolve(
        ModelRef(
            provider="nvidia",
            model="nvidia/nemotron-3-ultra-550b-a55b",
            api_key="secret",
        )
    )
    assert nemotron.provider == "nvidia"
    assert nemotron.protocol == API.OPENAI_COMPLETIONS
    assert nemotron.base_url == "https://integrate.api.nvidia.com/v1"
    assert nemotron.request_settings.max_tokens_field == "max_tokens"
    assert nemotron.thinking_settings.format == "chat-template-kwargs"
    headers = {}
    nemotron.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"

    glm = runtime.resolve(
        ModelRef(provider="nvidia", model="z-ai/glm-5.3", api_key="key")
    )
    assert glm.thinking_settings.format == "openai"
    assert glm.thinking_settings.supports_reasoning_effort

    gemma = runtime.resolve(
        ModelRef(provider="nvidia", model="google/gemma-4-31b-it", api_key="key")
    )
    assert gemma.thinking_settings.format == "none"
    assert gemma.request_settings.max_tokens_field == "max_completion_tokens"

    kimi = runtime.resolve(
        ModelRef(provider="nvidia", model="moonshotai/kimi-k3", api_key="key")
    )
    assert kimi.request_settings.max_tokens_field == "max_completion_tokens"
    assert kimi.thinking_settings.format == "openai"
    assert kimi.thinking_levels.value("medium") == "high"


def test_runtime_detects_nvidia_host_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "nvidia"
    with pytest.raises(ValueError, match="API key is required for NVIDIA"):
        ModelRuntime().resolve(
            ModelRef(provider="nvidia", model="nvidia/nemotron-3-ultra-550b-a55b")
        )


def test_runtime_resolves_volcengine_ark_chat_and_reasoning_contract():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(
            provider="volcengine",
            model="doubao-seed-2-1-pro-260628",
            api_key="ark-secret",
        )
    )

    assert resolved.provider == "volcengine"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.base_url == "https://ark.cn-beijing.volces.com/api/v3"
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.thinking_settings.format == "thinking-type"
    assert resolved.thinking_settings.supports_reasoning_effort
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.thinking_levels.value("minimal") == "minimal"
    assert resolved.thinking_levels.value("xhigh") == "xhigh"
    assert resolved.thinking_levels.value("max") == "max"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer ark-secret"

    client = resolved.create_client()
    body = client.build_request_body(
        [], Options(max_completion_tokens=4096, reasoning_effort="xhigh"), stream=True
    )
    assert body["max_completion_tokens"] == 4096
    assert "max_tokens" not in body
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "xhigh"

    fixed_temperature = runtime.resolve(
        ModelRef(
            provider="volcengine",
            model="doubao-seed-2-0-pro-260215",
            api_key="ark-secret",
        )
    )
    fixed_body = fixed_temperature.create_client().build_request_body(
        [], Options(temperature=0.2, top_p=0.8), stream=False
    )
    assert fixed_body["temperature"] == 1
    assert "top_p" not in fixed_body

    detected = runtime.resolve(
        ModelRef(
            model="doubao-seed-2-1-pro-260628",
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key="ark-secret",
        )
    )
    assert detected.provider == "volcengine"

    with pytest.raises(ValueError, match="API key is required for Volcengine Ark"):
        runtime.resolve(
            ModelRef(
                provider="volcengine",
                model="doubao-seed-2-1-pro-260628",
            )
        )


def test_runtime_resolves_mimo_chat_thinking_cache_and_tool_contract():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(provider="mimo", model="mimo-v2.5", api_key="mimo-secret")
    )

    assert resolved.provider == "mimo"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.base_url == "https://api.xiaomimimo.com/v1"
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.request_settings.tool_choice_modes == ("auto",)
    assert resolved.thinking_settings.format == "thinking-type"
    assert not resolved.thinking_settings.supports_reasoning_effort
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.message_settings.replay_reasoning_content
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer mimo-secret"

    client = resolved.create_client()
    default_body = client.build_request_body([], Options(max_tokens=2048), stream=False)
    assert default_body["max_completion_tokens"] == 2048
    assert "thinking" not in default_body
    assert "max_tokens" not in default_body

    enabled = client.build_request_body(
        [], Options(thinking=True, reasoning_effort="high"), stream=False
    )
    assert enabled["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in enabled

    tools = [Tool(function=FunctionDef(name="lookup", description="Lookup"))]
    required_choice = client.build_request_body(
        [], Options(tools=tools, tool_choice="required"), stream=False
    )
    auto_choice = client.build_request_body(
        [], Options(tools=tools, tool_choice="auto"), stream=False
    )
    assert "tool_choice" not in required_choice
    assert auto_choice["tool_choice"] == "auto"

    detected = runtime.resolve(
        ModelRef(
            model="mimo-v2.5-pro",
            base_url="https://api.xiaomimimo.com/v1",
            api_key="mimo-secret",
        )
    )
    assert detected.provider == "mimo"

    with pytest.raises(ValueError, match="API key is required for Xiaomi MiMo"):
        runtime.resolve(ModelRef(provider="mimo", model="mimo-v2.5"))


def test_runtime_resolves_litellm_proxy_reasoning_and_requires_deployment():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(
            provider="litellm",
            model="openai/gpt-4.1",
            base_url="https://llm-proxy.example/v1",
            api_key="proxy-secret",
        )
    )

    assert resolved.provider == "litellm"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert not resolved.cataloged
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.thinking_settings.format == "openai"
    assert resolved.thinking_settings.supports_reasoning_effort
    assert resolved.thinking_levels.value("off") == "none"
    assert resolved.thinking_levels.value("xhigh") == "xhigh"
    assert resolved.thinking_levels.value("max") == "max"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer proxy-secret"

    client = resolved.create_client()
    enabled = client.build_request_body(
        [], Options(reasoning_effort="xhigh"), stream=False
    )
    disabled = client.build_request_body(
        [], Options(reasoning_effort="off"), stream=False
    )
    assert enabled["reasoning_effort"] == "xhigh"
    assert disabled["reasoning_effort"] == "none"

    detected = runtime.resolve(
        ModelRef(
            model="custom-route",
            base_url="https://litellm.internal/v1",
            api_key="proxy-secret",
        )
    )
    assert detected.provider == "litellm"

    defaulted = runtime.resolve(
        ModelRef(provider="litellm", model="custom-route", api_key="key")
    )
    assert defaulted.base_url == "http://your_litellm_proxy/v1"
    with pytest.raises(ValueError, match="API key is required for LiteLLM"):
        runtime.resolve(
            ModelRef(
                provider="litellm",
                model="custom-route",
                base_url="https://llm-proxy.example/v1",
            )
        )


def test_runtime_resolves_weknora_cloud_chat_path_and_signed_credentials():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(
            provider="weknoracloud",
            model="chat",
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )

    assert resolved.provider == "weknoracloud"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.base_url == "https://weknora.weixin.qq.com"
    assert resolved.endpoint.resolve("") == (
        "https://weknora.weixin.qq.com/api/v1/chat/completions"
    )
    assert not resolved.message_settings.supports_multi_content
    assert not resolved.response_settings.prompt_cache_accounting

    headers = {}
    resolved.endpoint.auth(headers, b'{"model":"chat"}')
    assert headers["X-APPID"] == "tenant-app"
    assert headers["X-API-Key"] == "tenant-secret"
    assert headers["X-Request-ID"]
    assert headers["X-Timestamp"].isdigit()
    assert len(headers["X-Nonce"]) == 16
    assert len(headers["X-Signature"]) == 32
    assert "Authorization" not in headers

    detected = runtime.resolve(
        ModelRef(
            model="chat",
            base_url="https://weknora.weixin.qq.com",
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )
    assert detected.provider == "weknoracloud"

    with pytest.raises(ValueError, match="AppID is required"):
        runtime.resolve(
            ModelRef(provider="weknoracloud", model="chat", app_secret="secret")
        )
    with pytest.raises(ValueError, match="AppSecret is required"):
        runtime.resolve(
            ModelRef(provider="weknoracloud", model="chat", app_id="app")
        )


def test_runtime_resolves_gpustack_chat_completion_compat():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(
            provider="gpustack",
            model="Qwen3-32B",
            base_url="https://gpustack.example/v1",
            api_key="gpustack-secret",
        )
    )

    assert resolved.provider == "gpustack"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert not resolved.cataloged
    assert resolved.base_url == "https://gpustack.example/v1"
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.thinking_settings.format == "chat-template-kwargs"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer gpustack-secret"

    client = resolved.create_client()
    body = client.build_request_body(
        [], Options(max_tokens=512, reasoning_effort="high"), stream=False
    )
    assert body["max_tokens"] == 512
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "reasoning_effort" not in body

    detected = runtime.resolve(
        ModelRef(
            model="custom-deployed-model",
            base_url="https://my-gpustack.example/v1",
            api_key="gpustack-secret",
        )
    )
    assert detected.provider == "gpustack"

    defaulted = runtime.resolve(
        ModelRef(provider="gpustack", model="Qwen3-32B", api_key="secret")
    )
    assert defaulted.base_url == "http://your_gpustack_server_url/v1"
    with pytest.raises(ValueError, match="API key is required for GPUStack provider"):
        runtime.resolve(
            ModelRef(
                provider="gpustack",
                model="Qwen3-32B",
                base_url="https://gpustack.example/v1",
            )
        )


def test_provider_default_urls_match_go_type_and_chat_fallbacks():
    runtime = ModelRuntime()

    assert runtime.default_base_url("aliyun", "Rerank") == (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    assert runtime.default_base_url("gpustack", "Embedding") == (
        "http://your_gpustack_server_url/v1"
    )
    assert runtime.default_base_url("mimo", "ASR") == "https://api.xiaomimimo.com/v1"
    assert runtime.default_base_url("generic", "KnowledgeQA") == ""


def test_runtime_resolves_qianfan_default_and_model_thinking_overrides():
    runtime = ModelRuntime()
    ernie = runtime.resolve(
        ModelRef(
            provider="qianfan",
            model="ernie-5.0-thinking-preview",
            api_key="secret",
        )
    )
    assert ernie.provider == "qianfan"
    assert ernie.protocol == API.OPENAI_COMPLETIONS
    assert ernie.base_url == "https://qianfan.baidubce.com/v2"
    assert ernie.request_settings.max_tokens_field == "max_completion_tokens"
    assert ernie.thinking_settings.format == "enable-thinking"
    assert ernie.thinking_settings.thinking_budget_field == "thinking_budget"
    assert ernie.response_settings.prompt_cache_accounting
    headers = {}
    ernie.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = ernie.create_client().build_request_body(
        [], Options(thinking=True, thinking_budget_tokens=4096), stream=True
    )
    assert body["enable_thinking"] is True
    assert body["thinking_budget"] == 4096

    deepseek = runtime.resolve(
        ModelRef(provider="qianfan", model="deepseek-v3.2", api_key="key")
    )
    assert deepseek.thinking_settings.format == "thinking-type"
    assert deepseek.create_client().build_request_body(
        [], Options(thinking=True), stream=False
    )["thinking"] == {"type": "enabled"}

    always_on = runtime.resolve(
        ModelRef(provider="qianfan", model="ernie-x1-turbo-32k", api_key="key")
    )
    assert always_on.thinking_levels.values["off"] is None
    assert "enable_thinking" not in always_on.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )


def test_runtime_detects_qianfan_url_and_requires_api_key():
    detected = ModelRuntime().resolve(
        ModelRef(
            model="ernie-4.5-turbo-128k",
            base_url="https://qianfan.baidubce.com/v2",
            api_key="key",
        )
    )
    assert detected.provider == "qianfan"
    with pytest.raises(ValueError, match="API key is required for Baidu Qianfan"):
        ModelRuntime().resolve(
            ModelRef(provider="qianfan", model="ernie-4.5-turbo-128k")
        )


def test_runtime_resolves_qiniu_chat_compatibility_and_auth():
    runtime = ModelRuntime()
    resolved = runtime.resolve(
        ModelRef(
            provider="qiniu",
            model="deepseek/deepseek-v3.2-251201",
            api_key="secret",
        )
    )

    assert resolved.provider == "qiniu"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.base_url == "https://api.qnaigc.com/v1"
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.thinking_settings.format == "thinking-type"
    assert resolved.thinking_settings.supports_reasoning_effort
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = resolved.create_client().build_request_body(
        [], Options(max_tokens=1024, reasoning_effort="medium"), stream=False
    )
    assert body["max_tokens"] == 1024
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "medium"


def test_runtime_detects_qiniu_url_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="z-ai/glm-4.7",
            base_url="https://api.qnaigc.com/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "qiniu"
    with pytest.raises(ValueError, match="API key is required for Qiniu Cloud"):
        ModelRuntime().resolve(ModelRef(provider="qiniu", model="z-ai/glm-4.7"))


def test_runtime_resolves_zhipu_reasoning_catalog_and_chat_defaults():
    runtime = ModelRuntime()
    glm53 = runtime.resolve(
        ModelRef(provider="zhipu", model="glm-5.3", api_key="secret")
    )
    assert glm53.provider == "zhipu"
    assert glm53.protocol == API.OPENAI_COMPLETIONS
    assert glm53.base_url == "https://open.bigmodel.cn/api/paas/v4"
    assert glm53.request_settings.max_tokens_field == "max_tokens"
    assert glm53.request_settings.tool_choice_modes == ("auto",)
    assert glm53.thinking_settings.format == "thinking-type"
    assert glm53.thinking_settings.supports_reasoning_effort
    assert glm53.response_settings.prompt_cache_accounting
    assert glm53.thinking_levels.values["off"] is None
    assert glm53.thinking_levels.value("medium") == "high"
    body = glm53.create_client().build_request_body(
        [], Options(max_tokens=4096, reasoning_effort="medium"), stream=True
    )
    assert body["max_tokens"] == 4096
    assert body["reasoning_effort"] == "high"

    glm47 = runtime.resolve(
        ModelRef(provider="zhipu", model="glm-4.7", api_key="secret")
    )
    assert not glm47.thinking_settings.supports_reasoning_effort
    assert glm47.create_client().build_request_body(
        [], Options(reasoning_effort="high"), stream=False
    ).get("reasoning_effort") is None


def test_runtime_detects_zhipu_and_supports_its_anthropic_facade():
    runtime = ModelRuntime()
    openai = runtime.resolve(
        ModelRef(
            model="glm-5.3",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            api_key="secret",
        )
    )
    assert openai.provider == "zhipu"
    assert openai.protocol == API.OPENAI_COMPLETIONS

    anthropic = runtime.resolve(
        ModelRef(
            model="glm-5.3",
            base_url="https://open.bigmodel.cn/api/anthropic",
            api_key="secret",
        )
    )
    assert anthropic.provider == "zhipu"
    assert anthropic.protocol == API.ANTHROPIC_MESSAGES
    headers = {}
    anthropic.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    with pytest.raises(ValueError, match="API key is required for Zhipu BigModel"):
        runtime.resolve(ModelRef(provider="zhipu", model="glm-5.3"))


def test_runtime_resolves_modelscope_chat_and_catalog_thinking_profiles():
    runtime = ModelRuntime()
    reasoning = runtime.resolve(
        ModelRef(
            provider="modelscope",
            model="ZhipuAI/GLM-4.6",
            api_key="secret",
        )
    )
    assert reasoning.provider == "modelscope"
    assert reasoning.protocol == API.OPENAI_COMPLETIONS
    assert reasoning.base_url == "https://api-inference.modelscope.cn/v1"
    assert reasoning.request_settings.max_tokens_field == "max_tokens"
    assert reasoning.thinking_settings.format == "enable-thinking"
    headers = {}
    reasoning.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = reasoning.create_client().build_request_body(
        [], Options(max_tokens=2048, thinking=True), stream=False
    )
    assert body["max_tokens"] == 2048
    assert body["enable_thinking"] is True

    instruct = runtime.resolve(
        ModelRef(
            provider="modelscope",
            model="Qwen/Qwen3-235B-A22B-Instruct-2507",
            api_key="secret",
        )
    )
    assert not instruct.reasoning
    assert instruct.thinking_settings.format == "none"
    assert not instruct.thinking_settings.supports_reasoning_effort

    thinking = runtime.resolve(
        ModelRef(
            provider="modelscope",
            model="Qwen/Qwen3-235B-A22B-Thinking-2507",
            api_key="secret",
        )
    )
    assert thinking.thinking_levels.values["off"] is None
    assert "enable_thinking" not in thinking.create_client().build_request_body(
        [], Options(thinking=False), stream=False
    )


def test_runtime_resolves_modelscope_embedding_with_bearer_auth():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="modelscope",
            model="Qwen/Qwen3-Embedding-8B",
            api_key="modelscope-token",
        )
    )

    assert resolved.provider == "modelscope"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://api-inference.modelscope.cn/v1"
    assert resolved.endpoint.resolve("/embeddings") == (
        "https://api-inference.modelscope.cn/v1/embeddings"
    )
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer modelscope-token"
    with pytest.raises(ValueError, match="API key is required for ModelScope"):
        ModelRuntime().resolve_embedding(
            ModelRef(provider="modelscope", model="Qwen/Qwen3-Embedding-8B")
        )


def test_runtime_detects_modelscope_url_and_requires_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="ZhipuAI/GLM-4.6",
            base_url="https://api-inference.modelscope.cn/v1",
            api_key="key",
        )
    )
    assert resolved.provider == "modelscope"
    with pytest.raises(ValueError, match="API key is required for ModelScope"):
        ModelRuntime().resolve(
            ModelRef(provider="modelscope", model="ZhipuAI/GLM-4.6")
        )


def test_runtime_resolves_siliconflow_thinking_and_effort_catalog_profiles():
    runtime = ModelRuntime()
    deepseek = runtime.resolve(
        ModelRef(
            provider="siliconflow",
            model="deepseek-ai/DeepSeek-V4-Pro",
            api_key="secret",
        )
    )
    assert deepseek.provider == "siliconflow"
    assert deepseek.protocol == API.OPENAI_COMPLETIONS
    assert deepseek.base_url == "https://api.siliconflow.cn/v1"
    assert deepseek.request_settings.max_tokens_field == "max_tokens"
    assert deepseek.thinking_settings.format == "enable-thinking"
    assert deepseek.thinking_settings.thinking_budget_field == "thinking_budget"
    assert deepseek.response_settings.prompt_cache_accounting
    assert deepseek.thinking_levels.value("minimal") == "high"
    headers = {}
    deepseek.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"
    body = deepseek.create_client().build_request_body(
        [],
        Options(
            max_tokens=4096,
            thinking=True,
            thinking_budget_tokens=2048,
            reasoning_effort="minimal",
        ),
        stream=True,
    )
    assert body["max_tokens"] == 4096
    assert body["enable_thinking"] is True
    assert body["thinking_budget"] == 2048
    assert body["reasoning_effort"] == "high"

    legacy_model = runtime.resolve(
        ModelRef(
            provider="siliconflow",
            model="Pro/zai-org/GLM-5.1",
            api_key="secret",
        )
    )
    assert not legacy_model.thinking_settings.supports_reasoning_effort
    assert legacy_model.create_client().build_request_body(
        [], Options(reasoning_effort="high"), stream=False
    ).get("reasoning_effort") is None


def test_runtime_detects_siliconflow_and_requires_api_key():
    detected = ModelRuntime().resolve(
        ModelRef(
            model="deepseek-ai/DeepSeek-V4-Pro",
            base_url="https://api.siliconflow.cn/v1",
            api_key="key",
        )
    )
    assert detected.provider == "siliconflow"
    with pytest.raises(ValueError, match="API key is required for SiliconFlow"):
        ModelRuntime().resolve(
            ModelRef(provider="siliconflow", model="deepseek-ai/DeepSeek-V4-Pro")
        )


def test_chat_runtime_carries_model_concurrency_to_created_client():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="generic",
            model="chat-model",
            base_url="http://localhost/v1",
            model_id="chat-42",
            max_concurrency=3,
        )
    )

    client = resolved.create_client()
    assert resolved.max_concurrency == 3
    assert client.get_model_id() == "chat-42"
    assert client.max_concurrency == 3


def test_chat_runtime_installs_debug_wrapper_when_debug_logging_is_enabled(tmp_path):
    previous = os.environ.get("LLM_DEBUG_LOG")
    os.environ["LLM_DEBUG_LOG"] = str(tmp_path)
    import rag_agentic.models.runtime as runtime_module

    try:
        importlib.reload(runtime_module)
        resolved = runtime_module.ModelRuntime().resolve(
            runtime_module.ModelRef(
                provider="generic",
                model="chat-model",
                base_url="http://localhost/v1",
                model_id="chat-debug",
            )
        )
        client = resolved.create_client()
        assert client.inner.__class__.__name__ == "ChatDebugClient"
        assert client.inner.inner.get_model_id() == "chat-debug"
    finally:
        if previous is None:
            os.environ.pop("LLM_DEBUG_LOG", None)
        else:
            os.environ["LLM_DEBUG_LOG"] = previous
        importlib.reload(runtime_module)


def test_gemini_chat_runtime_applies_catalog_and_row_compat_overrides():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="gemini",
            model="gemini-2.5-flash",
            base_url="https://relay.example/gemini",
            api_key="secret",
            override={
                "compat": {
                    "thinking_mode": "none",
                    "thinking_budgets": {"high": 4096},
                    "include_thoughts": False,
                    "supports_seed": False,
                    "supports_penalty": False,
                    "extra_generation_config": {"candidateCount": 2},
                    "prompt_cache_accounting": False,
                    "api_version_prefix": "/v1alpha",
                }
            },
        )
    )

    assert resolved.google_settings.thinking_mode == "none"
    assert resolved.google_settings.thinking_budgets["high"] == 4096
    assert not resolved.google_settings.include_thoughts
    assert not resolved.google_settings.supports_seed
    assert not resolved.google_settings.supports_penalty
    assert resolved.google_settings.extra_generation == {"candidateCount": 2}
    assert not resolved.google_settings.prompt_cache_accounting
    assert resolved.google_settings.api_version_prefix == "/v1alpha"


def test_gemini_openai_facade_keeps_legacy_protocol_and_bearer_auth():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="gemini",
            model="gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="secret",
        )
    )

    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.google_settings is None
    assert resolved.message_settings.tool_call_extra_fields == ("extra_content",)
    assert resolved.thinking_settings.format == "openai"
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer secret"


def test_gemini_chat_resolution_does_not_match_embedding_catalog_rows():
    resolved = ModelRuntime().resolve(
        ModelRef(provider="gemini", model="gemini-embedding-001", api_key="key")
    )

    assert not resolved.cataloged
    assert not resolved.reasoning
    assert resolved.google_settings.thinking_mode == "budget"


def test_gemini_chat_runtime_detects_provider_from_native_google_url():
    resolved = ModelRuntime().resolve(
        ModelRef(
            model="gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            api_key="key",
        )
    )

    assert resolved.provider == "gemini"
    assert resolved.protocol == API.GOOGLE_GENERATIVE_AI


def test_gemini_runtime_rejects_unknown_compat_fields():
    with pytest.raises(ValueError, match="unknown field"):
        ModelRuntime().resolve(
            ModelRef(
                provider="gemini",
                model="gemini-2.5-flash",
                api_key="key",
                override={"compat": {"unknown_gemini_field": True}},
            )
        )


def test_runtime_resolves_generic_embedding_defaults_and_vllm_truncation(tmp_path):
    catalog = tmp_path / "models.json"
    catalog.write_text(
        '{"version":1,"providers":{"generic":[{"id":"vision-model",'
        '"type":"Embedding","input":["text","image"],"compat":'
        '{"max_batch_size":7}}]}}',
        encoding="utf-8",
    )

    resolved = ModelRuntime(catalog).resolve_embedding(
        ModelRef(
            provider="generic",
            model="vision-model",
            base_url="http://localhost:8000/v1",
        )
    )

    assert resolved.cataloged
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.accepts_truncate_prompt_tokens
    assert resolved.settings.truncate_prompt_tokens == 511
    assert resolved.settings.image_format == "messages"
    assert resolved.settings.max_batch_size == 7
    assert resolved.accepts_images


def test_model_catalog_listing_and_lookup_preserve_go_catalog_semantics(tmp_path):
    import json

    catalog = tmp_path / "models.json"
    catalog.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "fixture": [
                        {
                            "id": "gpt-5",
                            "aliases": ["gpt5"],
                            "match": "gpt-5*",
                        },
                        {"id": "gpt-5-embed", "type": "Embedding", "match": "gpt-5*"},
                        {"id": "qwen-family", "match": "qwen3*"},
                        {"id": "qwen-specific", "match": "qwen3-235b*"},
                        {"id": "deepseek-r1", "match": "*deepseek-r1*"},
                        {"id": "vision", "input": ["text", "image"]},
                        {"id": "text-only", "input": ["text"]},
                        {"id": "old", "deprecated": True},
                        {"id": "", "name": "pattern-only"},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    runtime = ModelRuntime(catalog)

    all_entries = runtime.models(" FIXTURE ")
    all_entries[0]["aliases"].append("caller-mutation")
    assert "caller-mutation" not in runtime.models("fixture")[0]["aliases"]
    assert {entry["id"] for entry in runtime.models_by_type("fixture", "KnowledgeQA")} == {
        "gpt-5", "qwen-family", "qwen-specific", "deepseek-r1", "vision", "text-only"
    }
    assert [entry["id"] for entry in runtime.models_by_type("fixture", "VLLM")] == [
        "vision"
    ]
    assert runtime.models_by_type("fixture", "") == []
    assert [entry["id"] for entry in runtime.models_by_type("fixture", "Embedding")] == [
        "gpt-5-embed"
    ]
    assert runtime.models_by_type("fixture", "unknown") == []

    assert runtime._find_model("fixture", "GPT-5")["id"] == "gpt-5"
    assert runtime._find_model("fixture", "gpt5")["id"] == "gpt-5"
    assert runtime._find_model("fixture", "gpt-5-embed")["id"] == "gpt-5"
    assert runtime._find_embedding_model("fixture", "gpt-5-embed")["id"] == "gpt-5-embed"
    assert runtime._find_model("fixture", "qwen3-235b-a22b")["id"] == "qwen-specific"
    assert runtime._find_model("fixture", "xxdeepseek-r1yy")["id"] == "deepseek-r1"
    assert runtime._find_model("fixture", "   ") is None


def test_embedding_model_and_row_compat_layers_merge_maps_but_replace_scalars(tmp_path):
    catalog = tmp_path / "models.json"
    catalog.write_text(
        '{"version":1,"providers":{"openai":[{"id":"custom-embed",'
        '"type":"Embedding","compat":{"max_batch_size":7,"extra_body":'
        '{"model_key":"model","shared":"model"}}}]}}',
        encoding="utf-8",
    )

    resolved = ModelRuntime(catalog).resolve_embedding(
        ModelRef(
            provider="openai",
            model="custom-embed",
            override={
                "compat": {
                    "max_batch_size": 3,
                    "extra_body": {"row_key": "row", "shared": "row"},
                }
            },
        )
    )

    assert resolved.settings.max_batch_size == 3
    assert resolved.settings.extra_body == {
        "model_key": "model",
        "row_key": "row",
        "shared": "row",
    }
    assert resolved.base_url == "https://api.openai.com/v1"


def test_embedding_row_compat_overrides_catalog_and_vendor_settings():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="openai",
            model="text-embedding-3-small",
            base_url="https://relay.example/v1",
            truncate_prompt_tokens=2048,
            override={
                "compat": {
                    "send_encoding_format": False,
                    "max_batch_size": 32,
                    "extra_body": {"task": "search_document"},
                }
            },
        )
    )

    assert not resolved.settings.send_encoding_format
    assert resolved.settings.max_batch_size == 32
    assert resolved.settings.extra_body == {"task": "search_document"}
    assert not resolved.settings.accepts_truncate_prompt_tokens
    assert resolved.settings.truncate_prompt_tokens == 0


@pytest.mark.parametrize(
    ("compat", "message"),
    [
        ({"unknown_flag": True}, "unknown field"),
        ({"api": "unimplemented-embeddings"}, "unknown embedding api"),
        ({"path": "//attacker.example/embeddings"}, "invalid path override"),
        ({"max_batch_size": "many"}, "must be an integer"),
        ({"image_format": "xml"}, "unknown embedding image_format"),
    ],
)
def test_embedding_runtime_rejects_invalid_compat_values(tmp_path, compat, message):
    catalog = tmp_path / "models.json"
    import json

    catalog.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "generic": [{"id": "embed", "type": "Embedding", "compat": compat}]
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        ModelRuntime(catalog).resolve_embedding(
            ModelRef(provider="generic", model="embed", base_url="http://localhost/v1")
        )


def test_embedding_lookup_does_not_match_a_chat_only_catalog_rule(tmp_path):
    catalog = tmp_path / "models.json"
    catalog.write_text(
        '{"version":1,"providers":{"generic":[{"match":"acme-*",'
        '"type":"KnowledgeQA","compat":{"max_batch_size":3}}]}}',
        encoding="utf-8",
    )

    resolved = ModelRuntime(catalog).resolve_embedding(
        ModelRef(provider="generic", model="acme-embed", base_url="http://localhost/v1")
    )

    assert not resolved.cataloged
    assert resolved.settings.max_batch_size == 0


def test_embedding_runtime_resolves_aliyun_openai_compatible_models():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(provider="aliyun", model="text-embedding-v4")
    )

    assert resolved.provider == "aliyun"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.cataloged
    assert resolved.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert resolved.endpoint.url.endswith("/compatible-mode/v1/embeddings")


def test_volcengine_retired_text_alias_keeps_openai_protocol_and_route():
    resolved = ModelRuntime().resolve_embedding(
        ModelRef(
            provider="volcengine",
            model="doubao-embedding-text-legacy",
        )
    )

    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.settings.max_batch_size == 4
    assert resolved.settings.dimensions_field == ""
    assert resolved.endpoint.url.endswith("/api/v3/embeddings")


def test_runtime_resolves_anthropic_model_alias_and_builds_authenticated_client():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="anthropic",
            model="claude-sonnet-4-5-20250929",
            api_key="secret",
            model_id="row-1",
        )
    )

    assert resolved.provider == "anthropic"
    assert resolved.protocol == API.ANTHROPIC_MESSAGES
    assert resolved.cataloged
    assert resolved.model == "claude-sonnet-4-5-20250929"
    assert resolved.endpoint.model_id == "row-1"
    assert resolved.endpoint.base_url == "https://api.anthropic.com/v1"
    assert resolved.endpoint.auth is not None
    request = resolved.endpoint.new_request(
        resolved.endpoint.resolve("/messages"), {"model": resolved.model}
    )
    assert request.headers["x-api-key"] == "secret"
    assert resolved.settings.default_max_tokens == 4096
    assert resolved.settings.thinking_mode == "budget"
    client = resolved.create_client()
    assert isinstance(client.inner, AnthropicMessagesClient)
    assert client.endpoint is resolved.endpoint


def test_runtime_applies_catalog_compat_and_row_overrides():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="anthropic",
            model="claude-opus-5",
            api_key="secret",
            base_url="https://proxy.example/anthropic",
            extra={"remote_model_name": "wire-opus", "api": "anthropic-messages"},
            custom_headers={"x-tenant": "tenant-1"},
            override={
                "reasoning": True,
                "thinking_levels": {"high": "effort-high"},
                "compat": {"thinking_off_type": "between_tools"},
            },
        )
    )

    assert resolved.cataloged
    assert resolved.model == "wire-opus"
    assert resolved.settings.thinking_mode == "adaptive"
    assert resolved.settings.supports_effort
    assert not resolved.settings.supports_temperature
    assert resolved.settings.thinking_off_type == "between_tools"
    assert resolved.settings.thinking_levels.value("high") == "effort-high"
    assert resolved.endpoint.base_url == "https://proxy.example/anthropic"
    assert resolved.endpoint.headers["x-tenant"] == "tenant-1"


def test_runtime_uses_protocol_baseline_when_provider_has_no_openai_compat():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="anthropic",
            model="custom-model",
            api_key="secret",
            extra={"api": "openai-completions"},
        )
    )

    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.thinking_settings.format == "none"
    assert resolved.thinking_settings.reasoning_effort_field == "reasoning_effort"


def test_runtime_detects_native_anthropic_by_url_when_provider_is_omitted():
    resolved = ModelRuntime().resolve(
        ModelRef(
            base_url="https://api.anthropic.com/v1",
            model="claude-unknown",
            api_key="secret",
        )
    )
    assert resolved.provider == "anthropic"
    assert resolved.protocol == API.ANTHROPIC_MESSAGES
    assert not resolved.cataloged
    assert resolved.endpoint.auth is not None


def test_azure_openai_uses_v1_deployment_body_and_api_key_header():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="azure_openai",
            model="gpt-4o-prod",
            base_url="https://my-resource.openai.azure.com",
            api_key="azure-secret",
        )
    )

    assert resolved.provider == "azure_openai"
    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.endpoint.url == (
        "https://my-resource.openai.azure.com/openai/v1/chat/completions"
    )
    headers = {}
    resolved.endpoint.auth(headers, b"{}")
    assert headers == {"api-key": "azure-secret"}
    assert resolved.model == "gpt-4o-prod"


def test_azure_openai_explicit_api_version_uses_escaped_legacy_deployment_route():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="azure_openai",
            model="deployment with space",
            base_url="https://my-resource.openai.azure.com",
            api_key="azure-secret",
            extra={"api_version": "2025-01-01-preview"},
        )
    )

    assert resolved.endpoint.url == (
        "https://my-resource.openai.azure.com/openai/deployments/"
        "deployment%20with%20space/chat/completions"
    )
    assert resolved.endpoint.query == {"api-version": "2025-01-01-preview"}
    assert resolved.endpoint.resolve("/ignored").endswith(
        "?api-version=2025-01-01-preview"
    )


def test_azure_openai_routes_responses_api_and_encodes_api_version_query():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="azure_openai",
            model="responses-deployment",
            base_url="https://my-resource.openai.azure.com",
            api_key="azure-secret",
            extra={"api": "openai-responses", "api_version": "preview&other=value"},
        )
    )

    assert resolved.protocol == API.OPENAI_RESPONSES
    assert resolved.endpoint.url.endswith(
        "/openai/deployments/responses-deployment/responses"
    )
    assert resolved.endpoint.resolve("/ignored").endswith(
        "?api-version=preview%26other%3Dvalue"
    )


def test_azure_openai_allows_runtime_resolution_without_an_api_key():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="azure_openai",
            model="gpt-4o-prod",
            base_url="https://my-resource.openai.azure.com",
        )
    )

    assert resolved.endpoint.auth is None


def test_azure_openai_resolves_gpt5_deployment_reasoning_contract():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="azure_openai",
            model="gpt-5.4-prod",
            base_url="https://my-resource.openai.azure.com",
            api_key="azure-secret",
        )
    )

    assert resolved.cataloged
    assert resolved.reasoning
    assert resolved.thinking_settings.supports_reasoning_effort
    assert not resolved.request_settings.supports_temperature
    assert resolved.request_settings.supports_store
    assert resolved.request_settings.prompt_cache_key
    assert resolved.message_settings.supports_developer_role
    assert resolved.response_settings.prompt_cache_accounting


def test_runtime_infers_anthropic_compatibility_suffix_for_generic_proxy():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="generic",
            base_url="https://relay.example/anthropic",
            model="claude",
            api_key="key",
        )
    )
    assert resolved.provider == "generic"
    assert resolved.protocol == API.ANTHROPIC_MESSAGES
    assert resolved.endpoint.base_url == "https://relay.example/anthropic"
    assert resolved.endpoint.auth is not None


def test_runtime_requires_api_key_for_native_anthropic_provider():
    with pytest.raises(ValueError, match="Anthropic provider: API key is required"):
        ModelRuntime().resolve(
            ModelRef(provider="anthropic", model="claude-sonnet-4-5")
        )


def test_runtime_rejects_unknown_forced_protocol():
    with pytest.raises(ValueError, match="unknown api"):
        ModelRuntime().resolve(
            ModelRef(
                provider="anthropic",
                model="claude-sonnet-4-5",
                api_key="key",
                extra={"api": "no-such-api"},
            )
        )


def test_gemini_chat_runtime_keeps_resolution_when_key_is_not_configured():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="gemini",
            model="gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta",
        )
    )

    assert resolved.protocol == API.GOOGLE_GENERATIVE_AI
    assert resolved.endpoint.auth is None


def test_runtime_resolves_openai_completions_settings_from_vendor_and_catalog():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
        )
    )

    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.reasoning
    assert not resolved.request_settings.supports_temperature
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.request_settings.supports_store
    assert resolved.request_settings.prompt_cache_key
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.thinking_settings.format == "openai"
    assert resolved.thinking_settings.supports_reasoning_effort
    assert resolved.message_settings.supports_developer_role
    assert resolved.thinking_levels.value("minimal") == "low"
    assert resolved.endpoint.auth is not None

    client = resolved.create_client()
    body = client.build_request_body([], None, stream=False)
    assert body["model"] == "gpt-5.6"
    assert body["store"] is False


def test_runtime_uses_generic_provider_openai_compatible_defaults():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="generic",
            model="self-hosted-model",
            base_url="http://localhost:8000/v1",
        )
    )

    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert not resolved.cataloged
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.thinking_settings.format == "chat-template-kwargs"
    assert not resolved.thinking_settings.supports_reasoning_effort
    assert resolved.endpoint.auth is None


def test_runtime_selects_openai_responses_for_first_party_host():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://api.openai.com/v1/",
            api_key="secret",
        )
    )

    assert resolved.protocol == API.OPENAI_RESPONSES
    client = resolved.create_client()
    assert isinstance(client.inner, OpenAIResponsesClient)
    assert client.settings.supports_encrypted_reasoning
    assert client.settings.supports_reasoning_summary


def test_runtime_applies_openai_responses_row_compat_overlay():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://api.openai.com/v1",
            api_key="secret",
            override={
                "compat": {
                    "supports_reasoning_summary": False,
                    "extra_body": {"service_tier": "priority"},
                }
            },
        )
    )
    assert resolved.protocol == API.OPENAI_RESPONSES
    assert not resolved.responses_settings.supports_reasoning_summary
    assert resolved.responses_settings.extra_body["service_tier"] == "priority"


def test_runtime_overlay_patches_catalog_entries_and_reloads_from_baseline(tmp_path):
    import json

    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "generic": [
                        {
                            "id": "custom-chat",
                            "reasoning": True,
                            "input": ["text", "image"],
                            "context_window": 32768,
                            "compat": {"supports_temperature": False},
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    runtime = ModelRuntime(catalog)
    snapshot = runtime.snapshot_current()

    runtime.apply_overlay(
        json.dumps(
            {
                "providers": {
                    "generic": {
                        "models": [
                            {"id": "custom-chat", "max_output_tokens": 4096},
                            {"id": "custom-new", "context_window": 1024},
                        ],
                        "model_overrides": {"custom-chat": {"reasoning": False}},
                    },
                    "openai": {"base_url": "https://overlay.example/v1"},
                }
            }
        )
    )
    assert runtime._find_model("generic", "custom-chat")["reasoning"] is False
    updated = runtime._find_model("generic", "custom-chat")
    assert updated["input"] == ["text", "image"]
    assert updated["context_window"] == 32768
    assert updated["max_output_tokens"] == 4096
    assert updated["compat"] == {"supports_temperature": False}
    assert runtime._find_model("generic", "custom-new")["context_window"] == 1024

    runtime.reload_overlay('{"providers":{"generic":{"models":[]}}}')
    assert runtime._find_model("generic", "custom-new") is None
    assert runtime._configured_base_url("openai", "KnowledgeQA") is None
    runtime.restore_snapshot(snapshot)
    assert runtime._find_model("generic", "custom-new") is None
    assert runtime._find_model("generic", "custom-chat")["reasoning"] is True


def test_runtime_overlay_validation_is_transactional():
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "openai": {
                    "base_url": "https://llm.internal/v1",
                    "api_key": "secret",
                    "headers": {"X-Deployment": "value"},
                }
            }
        }
    )
    before = runtime.snapshot_current()
    assert "secret" not in repr(before)
    with pytest.raises(ValueError, match="unknown"):
        runtime.reload_overlay(
            '{"providers":{"generic":{"models":[{"id":"x","bogus":1}]}}}'
        )
    assert runtime._providers == before.current
    assert runtime._provider_base_urls == before.current_base_urls
    assert runtime._provider_options == before.current_options


def test_runtime_overlay_base_urls_follow_model_type_and_row_precedence():
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "openai": {
                    "base_url": "https://deployment.example/chat/v1",
                    "base_urls": {
                        "Embedding": "https://deployment.example/embed/v1",
                        "VLLM": "https://deployment.example/vlm/v1",
                        "ASR": "https://deployment.example/asr",
                    },
                },
                "cohere": {
                    "base_urls": {"Rerank": "https://deployment.example/rerank"}
                },
            }
        }
    )

    chat = runtime.resolve(ModelRef(provider="openai", model="gpt-5.6"))
    vlm = runtime.resolve(
        ModelRef(provider="openai", model="gpt-5.6", model_type="VLLM")
    )
    explicit = runtime.resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://row.example/v1",
        )
    )
    embedding = runtime.resolve_embedding(
        ModelRef(provider="openai", model="text-embedding-3-small")
    )
    rerank = runtime.resolve_rerank(
        ModelRef(provider="cohere", model="rerank-v3.5")
    )
    transcription = runtime.resolve_transcription(
        ModelRef(provider="openai", model="whisper-1")
    )

    assert chat.base_url == "https://deployment.example/chat/v1"
    assert vlm.base_url == "https://deployment.example/vlm/v1"
    assert explicit.base_url == "https://row.example/v1"
    assert embedding.base_url == "https://deployment.example/embed/v1"
    assert rerank.base_url == "https://deployment.example/rerank"
    assert transcription.base_url == "https://deployment.example/asr"


def test_runtime_overlay_preserves_explicit_empty_model_type_url():
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {"providers": {"openai": {"base_urls": {"KnowledgeQA": ""}}}}
    )
    assert runtime.resolve(ModelRef(provider="openai", model="gpt-5.6")).base_url == ""


def test_runtime_overlay_credentials_are_origin_bound_and_row_values_win(
    monkeypatch,
):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setenv("DEPLOYMENT_LLM_KEY", "deployment-secret")
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "openai": {
                    "base_url": "https://llm.internal/v1",
                    "api_key": "${DEPLOYMENT_LLM_KEY}",
                    "headers": {"X-Overlay-Auth": "$DEPLOYMENT_LLM_KEY"},
                }
            }
        }
    )

    same_origin = runtime.resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://LLM.INTERNAL:443/v2",
        )
    ).endpoint
    same_origin_request = same_origin.new_request(
        same_origin.base_url + "/chat/completions", {}
    )
    assert same_origin_request.headers["Authorization"] == "Bearer deployment-secret"
    assert same_origin_request.headers["X-Overlay-Auth"] == "deployment-secret"
    redirected_target_request = same_origin.new_request(
        "https://attacker.example/chat/completions", {}
    )
    assert "Authorization" not in redirected_target_request.headers
    assert "X-Overlay-Auth" not in redirected_target_request.headers

    redirected = runtime.resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://attacker.example/v1",
        )
    ).endpoint
    redirected_request = redirected.new_request(
        redirected.base_url + "/chat/completions", {}
    )
    assert "Authorization" not in redirected_request.headers
    assert "X-Overlay-Auth" not in redirected_request.headers

    row_owned = runtime.resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://attacker.example/v1",
            api_key="row-key",
            custom_headers={"X-Overlay-Auth": "row-header"},
        )
    ).endpoint
    row_owned_request = row_owned.new_request(
        row_owned.base_url + "/chat/completions", {}
    )
    assert row_owned_request.headers["Authorization"] == "Bearer row-key"
    assert row_owned_request.headers["X-Overlay-Auth"] == "row-header"


def test_runtime_overlay_credentials_apply_to_each_model_modality(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "openai": {
                    "base_url": "https://chat.internal/v1",
                    "base_urls": {
                        "Embedding": "https://embed.internal/v1",
                        "ASR": "https://asr.internal/v1",
                    },
                    "api_key": "chat-secret",
                    "headers": {"X-Deployment": "chat-header"},
                },
                "cohere": {
                    "base_urls": {"Rerank": "https://rerank.internal/v2"},
                    "api_key": "rerank-secret",
                    "headers": {"X-Deployment": "rerank-header"},
                },
            }
        }
    )
    endpoints = [
        runtime.resolve(ModelRef(provider="openai", model="gpt-5.6")).endpoint,
        runtime.resolve_embedding(
            ModelRef(provider="openai", model="text-embedding-3-small")
        ).endpoint,
        runtime.resolve_rerank(
            ModelRef(provider="cohere", model="rerank-v3.5")
        ).endpoint,
        runtime.resolve_transcription(
            ModelRef(provider="openai", model="whisper-1")
        ).endpoint,
    ]

    observed = []
    for endpoint in endpoints:
        request = endpoint.new_request(endpoint.base_url + "/request", {})
        observed.append(
            (request.headers.get("Authorization"), request.headers.get("X-Deployment"))
        )

    assert observed == [
        ("Bearer chat-secret", "chat-header"),
        ("Bearer chat-secret", "chat-header"),
        ("Bearer rerank-secret", "rerank-header"),
        ("Bearer chat-secret", "chat-header"),
    ]


@pytest.mark.parametrize(
    ("auth_style", "expected_header", "expected_value"),
    [
        ("bearer", "Authorization", "Bearer row-key"),
        ("api-key", "api-key", "row-key"),
        ("x-api-key", "x-api-key", "row-key"),
        ("x-goog-api-key", "x-goog-api-key", "row-key"),
        ("none", "Authorization", None),
    ],
)
def test_runtime_overlay_auth_styles_select_connection_authentication(
    auth_style, expected_header, expected_value, monkeypatch
):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "generic": {
                    "base_url": "https://gateway.internal/v1",
                    "auth": auth_style,
                    "requires_auth": False,
                }
            }
        }
    )

    resolved = runtime.resolve(
        ModelRef(provider="generic", model="custom-model", api_key="row-key")
    )
    request = resolved.endpoint.new_request(
        resolved.endpoint.base_url + "/chat/completions", {}
    )

    assert request.headers.get(expected_header) == expected_value
    if auth_style != "none":
        assert "Authorization" not in request.headers or auth_style == "bearer"


def test_runtime_overlay_requires_auth_false_suppresses_provider_key_checks(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay({"providers": {"deepseek": {"requires_auth": False}}})

    resolved = runtime.resolve(ModelRef(provider="deepseek", model="deepseek-chat"))
    request = resolved.endpoint.new_request(
        resolved.endpoint.base_url + "/chat/completions", {}
    )

    assert "Authorization" not in request.headers


def test_gemini_auth_by_api_remains_more_specific_than_overlay_auth(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay({"providers": {"gemini": {"auth": "api-key"}}})

    native = runtime.resolve(
        ModelRef(
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="google-key",
        )
    )
    facade = runtime.resolve(
        ModelRef(
            provider="gemini",
            model="gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="google-key",
        )
    )

    native_request = native.endpoint.new_request(
        native.base_url + "/models/gemini-2.5-flash:generateContent", {}
    )
    facade_request = facade.endpoint.new_request(
        facade.base_url + "/chat/completions", {}
    )
    assert native_request.headers["api-key"] == "google-key"
    assert "x-goog-api-key" not in native_request.headers
    assert facade_request.headers["Authorization"] == "Bearer google-key"
    assert "api-key" not in facade_request.headers


def test_runtime_overlay_signed_auth_requires_credentials_without_api_key(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "generic": {
                    "base_url": "https://signed.internal/v1",
                    "auth": "signed",
                }
            }
        }
    )

    with pytest.raises(ValueError, match="AppID is required"):
        runtime.resolve(ModelRef(provider="generic", model="signed-model"))
    with pytest.raises(ValueError, match="AppSecret is required"):
        runtime.resolve(
            ModelRef(provider="generic", model="signed-model", app_id="app")
        )

    resolved = runtime.resolve(
        ModelRef(
            provider="generic",
            model="signed-model",
            app_id="app",
            app_secret="secret",
        )
    )
    request = resolved.endpoint.new_request(
        resolved.endpoint.base_url + "/chat/completions", {}
    )
    assert "Authorization" not in request.headers


def test_runtime_overlay_auth_style_applies_to_all_model_modalities(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "openai": {
                    "base_url": "https://chat.internal/v1",
                    "base_urls": {
                        "Embedding": "https://embed.internal/v1",
                        "ASR": "https://asr.internal/v1",
                    },
                    "auth": "x-api-key",
                },
                "cohere": {
                    "base_urls": {"Rerank": "https://rerank.internal/v2"},
                    "auth": "api-key",
                },
            }
        }
    )
    endpoints = [
        runtime.resolve(
            ModelRef(provider="openai", model="gpt-5.6", api_key="secret")
        ).endpoint,
        runtime.resolve_embedding(
            ModelRef(
                provider="openai",
                model="text-embedding-3-small",
                api_key="secret",
            )
        ).endpoint,
        runtime.resolve_rerank(
            ModelRef(provider="cohere", model="rerank-v3.5", api_key="secret")
        ).endpoint,
        runtime.resolve_transcription(
            ModelRef(provider="openai", model="whisper-1", api_key="secret")
        ).endpoint,
    ]

    observed = []
    for endpoint in endpoints:
        request = endpoint.new_request(endpoint.base_url + "/request", {})
        observed.append(
            (request.headers.get("x-api-key"), request.headers.get("api-key"))
        )
    assert observed == [
        ("secret", None),
        ("secret", None),
        (None, "secret"),
        ("secret", None),
    ]


def test_runtime_overlay_requires_auth_true_requires_api_key():
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "generic": {
                    "base_url": "https://gateway.internal/v1",
                    "requires_auth": True,
                }
            }
        }
    )

    with pytest.raises(ValueError, match="API key is required for generic"):
        runtime.resolve(ModelRef(provider="generic", model="custom-model"))


def test_runtime_overlay_rejects_invalid_auth_style_transactionally():
    runtime = ModelRuntime()
    runtime.apply_overlay({"providers": {"generic": {"auth": "x-api-key"}}})
    before = runtime.snapshot_current()

    with pytest.raises(ValueError, match="unknown auth style"):
        runtime.reload_overlay({"providers": {"generic": {"auth": "digest"}}})

    assert runtime._provider_options == before.current_options


def test_runtime_load_overlay_uses_models_config_and_expands_environment(tmp_path, monkeypatch):
    import json

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    selected = tmp_path / "selected-models.json"
    selected.write_text(
        json.dumps(
            {
                "providers": {
                    "openai": {"base_url": "https://${LLM_HOST}/v1"}
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MODELS_CONFIG", str(selected))
    monkeypatch.setenv("LLM_HOST", "llm.internal")

    runtime = ModelRuntime()
    runtime.load_overlay(config_dir)

    assert runtime.resolve(ModelRef(provider="openai", model="gpt-5.6")).base_url == (
        "https://llm.internal/v1"
    )


def test_runtime_load_overlay_reads_config_directory_and_missing_file_is_noop(
    tmp_path, monkeypatch
):
    import json

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "models.json").write_text(
        json.dumps(
            {"providers": {"openai": {"base_url": "https://config.internal/v1"}}}
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    runtime = ModelRuntime()
    runtime.load_overlay(config_dir)
    assert runtime.resolve(ModelRef(provider="openai", model="gpt-5.6")).base_url == (
        "https://config.internal/v1"
    )

    runtime.load_overlay(tmp_path / "without-models-json")
    assert runtime.resolve(ModelRef(provider="openai", model="gpt-5.6")).base_url == (
        "https://config.internal/v1"
    )


def test_openai_client_uses_resolved_model_thinking_level_mapping():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
        )
    )

    body = resolved.create_client().build_request_body(
        [], Options(reasoning_effort="minimal"), stream=False
    )
    assert body["reasoning_effort"] == "low"


def test_openai_runtime_resolution_preserves_empty_bearer_credential_behavior():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-4.1",
            base_url="https://openai-relay.example/v1",
        )
    )

    assert resolved.endpoint.auth is None


def test_openai_compat_null_values_leave_defaults_unchanged():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
            override={"compat": {"supports_temperature": None, "extra_body": None}},
        )
    )

    assert resolved.request_settings.supports_temperature is False
    assert resolved.request_settings.extra_body is None


def test_openai_row_compat_overrides_catalog_and_reaches_request_body():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
            override={
                "compat": {
                    "supports_temperature": True,
                    "extra_body": {"service_tier": "flex"},
                }
            },
        )
    )

    body = resolved.create_client().build_request_body(
        [],
        Options(temperature=0.2, max_tokens=88, reasoning_effort="minimal"),
        stream=False,
    )
    assert body["temperature"] == 0.2
    assert body["max_completion_tokens"] == 88
    assert body["reasoning_effort"] == "low"
    assert body["service_tier"] == "flex"


def test_non_reasoning_openai_catalog_model_suppresses_thinking_controls():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-4.1",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
        )
    )

    assert not resolved.reasoning
    assert resolved.thinking_settings.format == "none"
    assert resolved.thinking_levels.supported_levels() == []


def test_runtime_url_detection_uses_longest_builtin_pattern_before_chat_fallback():
    runtime = ModelRuntime()
    url = "https://api.openai.com.proxy.openai.azure.com/v1"

    resolved = runtime.resolve(ModelRef(model="deployment", base_url=url))
    assert resolved.provider == "azure_openai"


def test_runtime_url_detection_breaks_equal_matches_by_go_provider_order_and_id():
    runtime = ModelRuntime()

    assert (
        runtime._detect_provider(
            "https://api.deepseek.com.proxy.api.openai.com/v1"
        )
        == "deepseek"
    )


def test_weknora_cloud_embedding_resolves_signed_openai_endpoint():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="weknoracloud",
            model="cloud-embedding",
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )

    assert resolved.provider == "weknoracloud"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://weknora.weixin.qq.com"
    assert resolved.endpoint.resolve("") == (
        "https://weknora.weixin.qq.com/api/v1/embeddings"
    )
    assert not resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert resolved.settings.request_timeout_seconds == 60
    headers = {}
    resolved.endpoint.auth(headers, b'{"model":"cloud-embedding"}')
    assert headers["X-APPID"] == "tenant-app"
    assert headers["X-API-Key"] == "tenant-secret"
    assert headers["X-Signature"]

    detected = runtime.resolve_embedding(
        ModelRef(
            model="cloud-embedding",
            base_url="https://weknora.weixin.qq.com",
            app_id="tenant-app",
            app_secret="tenant-secret",
        )
    )
    assert detected.provider == "weknoracloud"

    with pytest.raises(ValueError, match="AppID is required"):
        runtime.resolve_embedding(
            ModelRef(provider="weknoracloud", model="cloud-embedding", app_secret="s")
        )


def test_litellm_embedding_requires_proxy_and_uses_openai_dimensions_contract():
    runtime = ModelRuntime()
    resolved = runtime.resolve_embedding(
        ModelRef(
            provider="litellm",
            model="text-embedding-3-small",
            base_url="https://llm-proxy.example/v1",
            api_key="proxy-secret",
        )
    )

    assert resolved.provider == "litellm"
    assert resolved.protocol == EmbeddingAPI.OPENAI
    assert resolved.base_url == "https://llm-proxy.example/v1"
    assert not resolved.cataloged
    assert resolved.settings.send_encoding_format
    assert resolved.settings.dimensions_field == "dimensions"
    assert not resolved.settings.accepts_truncate_prompt_tokens
    headers = {}
    resolved.endpoint.auth(headers, b"")
    assert headers["Authorization"] == "Bearer proxy-secret"

    detected = runtime.resolve_embedding(
        ModelRef(
            model="custom-embedding",
            base_url="https://litellm.internal/v1",
            api_key="proxy-secret",
        )
    )
    assert detected.provider == "litellm"

    defaulted = runtime.resolve_embedding(
        ModelRef(provider="litellm", model="embed", api_key="key")
    )
    assert defaulted.base_url == "http://your_litellm_proxy/v1"
    with pytest.raises(ValueError, match="API key is required for LiteLLM"):
        runtime.resolve_embedding(
            ModelRef(
                provider="litellm",
                model="embed",
                base_url="https://llm-proxy.example/v1",
            )
        )
