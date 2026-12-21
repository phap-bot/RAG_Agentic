import pytest

from rag_agentic.models.provider_presentation import (
    BUILTIN_PROVIDER_PRESENTATION,
    get_provider_icon_data_uri,
    get_provider_presentation,
)
from rag_agentic.models.provider_registry import (
    BUILTIN_PROVIDERS,
    EndpointRequest,
    ProviderConfig,
    detect_provider,
    get_provider,
    list_providers,
)


def test_provider_presentation_covers_every_builtin_go_provider():
    assert set(BUILTIN_PROVIDER_PRESENTATION) == {
        "aliyun",
        "anthropic",
        "azure_openai",
        "cohere",
        "deepseek",
        "gemini",
        "generic",
        "gpustack",
        "huggingface_tei",
        "hunyuan",
        "jina",
        "litellm",
        "lkeap",
        "longcat",
        "mimo",
        "minimax",
        "modelscope",
        "moonshot",
        "novita",
        "nvidia",
        "openai",
        "openrouter",
        "pinecone",
        "qianfan",
        "qiniu",
        "requesty",
        "runcrate",
        "siliconflow",
        "volcengine",
        "weknoracloud",
        "zhipu",
    }
    assert len(BUILTIN_PROVIDER_PRESENTATION) == 31


def test_provider_presentation_resolves_localized_fallbacks_and_lookup_case():
    descriptor = get_provider_presentation("  GENERIC ")

    assert descriptor is not None
    assert descriptor.name == "Custom (OpenAI-compatible)"
    assert descriptor.names["zh-CN"] == "自定义 (OpenAI兼容接口)"
    assert descriptor.descriptions["zh-CN"].startswith("任意 OpenAI 兼容接口")
    assert descriptor.website == ""
    assert get_provider_presentation("not-registered") is None


def test_provider_icon_data_uri_uses_bundled_svg_and_safe_generic_fallback():
    icon = get_provider_icon_data_uri("OPENAI")
    assert icon.startswith("data:image/svg+xml;base64,")
    assert get_provider_icon_data_uri("../openai") == get_provider_icon_data_uri(
        "generic"
    )


def test_provider_presentation_preserves_provider_specific_facade_details():
    gemini = get_provider_presentation("gemini")
    minimax = get_provider_presentation("minimax")
    zhipu = get_provider_presentation("zhipu")

    assert gemini is not None and "/openai" in gemini.description
    assert minimax is not None and "api.minimax.io/v1" in minimax.description
    assert zhipu is not None and "api/anthropic" in zhipu.descriptions["zh-CN"]


def test_provider_registry_covers_go_builtins_and_runtime_defaults():
    assert set(BUILTIN_PROVIDERS) == set(BUILTIN_PROVIDER_PRESENTATION)
    assert len(list_providers()) == 31
    assert [item.id for item in list_providers()[:3]] == [
        "generic",
        "weknoracloud",
        "aliyun",
    ]

    anthropic = get_provider(" ANTHROPIC ")
    gemini = get_provider("gemini")
    pinecone = get_provider("pinecone")
    generic = get_provider("generic")
    assert anthropic is not None and anthropic.api == "anthropic-messages"
    assert anthropic.auth == "x-api-key" and anthropic.requires_auth
    assert gemini is not None and gemini.api == "google-generative-ai"
    assert gemini.auth_by_api["openai-completions"] == "bearer"
    assert pinecone is not None and pinecone.auth == "api-key"
    assert generic is not None and not generic.requires_auth
    assert "Rerank" in BUILTIN_PROVIDERS["cohere"].model_types
    assert "ASR" in BUILTIN_PROVIDERS["mimo"].model_types


def test_provider_registry_detection_uses_longest_pattern_then_order():
    assert detect_provider("https://my-resource.openai.azure.com/v1") == "azure_openai"
    assert detect_provider("https://api.openai.com/v1") == "openai"
    assert detect_provider("http://localhost:8000/v1") == "generic"


def test_provider_registry_normalizes_default_protocols_and_urls():
    for provider in BUILTIN_PROVIDERS.values():
        assert provider.model_types
        if "Embedding" in provider.model_types:
            assert provider.embedding_api
        if "Rerank" in provider.model_types:
            assert provider.rerank_api
        if "ASR" in provider.model_types:
            assert provider.transcription_api
        if provider.id not in {"generic", "huggingface_tei"}:
            for model_type in provider.model_types:
                assert provider.get_default_url(model_type).startswith(
                    ("http://", "https://")
                ), f"{provider.id}/{model_type} has no default URL"

    assert BUILTIN_PROVIDERS["gemini"].embedding_api == "google-embeddings"
    assert BUILTIN_PROVIDERS["volcengine"].embedding_api == "ark-embeddings"
    assert BUILTIN_PROVIDERS["mimo"].transcription_api == "openai-chat-audio"


def test_provider_registry_preserves_go_extra_fields_and_credential_labels():
    azure = BUILTIN_PROVIDERS["azure_openai"].extra_fields[0]
    assert azure.key == "api_version"
    assert azure.localized_placeholder("zh-CN").startswith("留空走 /openai/v1")
    assert azure.applies_to("Embedding")

    generic = BUILTIN_PROVIDERS["generic"].extra_fields_for("Rerank")
    assert [item.key for item in generic] == ["score_scale", "truncate_prompt_tokens"]
    assert [option.value for option in generic[0].options] == ["logit", "probability"]
    assert generic[0].options[0].localized_label("zh-CN").startswith("未归一化")
    assert BUILTIN_PROVIDERS["generic"].extra_fields_for("Embedding") == (
        BUILTIN_PROVIDERS["generic"].extra_fields[1],
    )

    lkeap = BUILTIN_PROVIDERS["lkeap"]
    assert (
        lkeap.credential_label_for("Rerank").localized_label("zh-CN")
        == "SecretId（TC3 签名）"
    )
    assert lkeap.credential_label_for("KnowledgeQA") is None
    assert lkeap.extra_fields[0].secret
    assert lkeap.extra_fields[1].default == "ap-guangzhou"

    volcengine = BUILTIN_PROVIDERS["volcengine"]
    credential = volcengine.credential_label_for("Rerank")
    assert credential is not None and credential.label == "Access Key ID"
    assert [item.key for item in volcengine.extra_fields_for("Rerank")] == [
        "secret_key",
        "region",
        "instruction",
    ]


def test_provider_metadata_is_immutable():
    field = BUILTIN_PROVIDERS["lkeap"].extra_fields[0]
    with pytest.raises(TypeError):
        field.labels["en"] = "changed"


def test_provider_registry_ports_go_vendor_thinking_level_defaults():
    expected = {
        "anthropic": {"minimal": "low"},
        "deepseek": {
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "max",
            "max": "max",
        },
        "litellm": {"off": "none", "xhigh": "xhigh", "max": "max"},
        "openrouter": {"xhigh": "xhigh", "max": "max"},
        "requesty": {
            "off": "none",
            "minimal": "min",
            "xhigh": "xhigh",
            "max": "max",
        },
        "runcrate": {"off": "none", "xhigh": "xhigh", "max": "max"},
        "volcengine": {
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
        },
        "zhipu": {
            "off": "none",
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
        },
    }

    assert {
        provider_id: dict(provider.thinking_levels)
        for provider_id, provider in BUILTIN_PROVIDERS.items()
        if provider.thinking_levels
    } == expected
    with pytest.raises(TypeError):
        BUILTIN_PROVIDERS["deepseek"].thinking_levels["medium"] = "medium"


def test_provider_registry_ports_static_vendor_headers():
    pinecone = BUILTIN_PROVIDERS["pinecone"]

    assert pinecone.headers == {"X-Pinecone-Api-Version": "2026-07"}
    with pytest.raises(TypeError):
        pinecone.headers["X-Pinecone-Api-Version"] = "other"


def test_provider_registry_covers_go_openai_completions_compat_defaults():
    expected_provider_ids = {
        "aliyun",
        "azure_openai",
        "deepseek",
        "gemini",
        "generic",
        "gpustack",
        "hunyuan",
        "litellm",
        "lkeap",
        "longcat",
        "mimo",
        "minimax",
        "modelscope",
        "moonshot",
        "novita",
        "nvidia",
        "openai",
        "openrouter",
        "qianfan",
        "qiniu",
        "requesty",
        "runcrate",
        "siliconflow",
        "volcengine",
        "weknoracloud",
        "zhipu",
    }

    assert {
        provider_id
        for provider_id, provider in BUILTIN_PROVIDERS.items()
        if provider.openai_completions_compat
    } == expected_provider_ids
    assert BUILTIN_PROVIDERS["anthropic"].openai_completions_compat == {}
    assert BUILTIN_PROVIDERS["pinecone"].openai_completions_compat == {}
    with pytest.raises(TypeError):
        BUILTIN_PROVIDERS["deepseek"].openai_completions_compat["thinking_format"] = (
            "none"
        )


def test_provider_registry_covers_go_embedding_compat_defaults():
    expected_provider_ids = {
        "aliyun",
        "azure_openai",
        "gemini",
        "generic",
        "gpustack",
        "jina",
        "litellm",
        "novita",
        "nvidia",
        "openai",
        "openrouter",
        "qianfan",
        "requesty",
        "runcrate",
        "siliconflow",
        "volcengine",
        "weknoracloud",
        "zhipu",
    }

    assert {
        provider_id
        for provider_id, provider in BUILTIN_PROVIDERS.items()
        if provider.embeddings_compat
    } == expected_provider_ids
    assert BUILTIN_PROVIDERS["hunyuan"].embeddings_compat == {}
    assert BUILTIN_PROVIDERS["modelscope"].embeddings_compat == {}
    assert BUILTIN_PROVIDERS["nvidia"].embeddings_compat["input_type_values"] == {
        "document": "passage",
        "query": "query",
    }
    with pytest.raises(TypeError):
        BUILTIN_PROVIDERS["nvidia"].embeddings_compat["input_type_values"][
            "document"
        ] = "document"


def test_provider_registry_covers_go_rerank_compat_defaults():
    expected_provider_ids = {
        "aliyun",
        "cohere",
        "generic",
        "gpustack",
        "huggingface_tei",
        "jina",
        "lkeap",
        "nvidia",
        "qianfan",
        "volcengine",
        "weknoracloud",
        "zhipu",
    }

    assert {
        provider_id
        for provider_id, provider in BUILTIN_PROVIDERS.items()
        if provider.rerank_compat
    } == expected_provider_ids
    assert BUILTIN_PROVIDERS["nvidia"].rerank_compat["image_mime_types"] == (
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/tiff",
    )
    with pytest.raises(TypeError):
        BUILTIN_PROVIDERS["nvidia"].rerank_compat["score_scale"] = "probability"


def test_provider_registry_covers_go_transcription_compat_defaults():
    expected_provider_ids = {
        "generic",
        "gpustack",
        "mimo",
        "minimax",
        "openai",
        "openrouter",
        "requesty",
        "siliconflow",
        "zhipu",
    }

    assert {
        provider_id
        for provider_id, provider in BUILTIN_PROVIDERS.items()
        if provider.transcriptions_compat
    } == expected_provider_ids
    assert BUILTIN_PROVIDERS["mimo"].transcriptions_compat["max_encoded_bytes"] == (
        10 << 20
    )
    assert BUILTIN_PROVIDERS["minimax"].transcriptions_compat["language_param"] == (
        "header"
    )
    with pytest.raises(TypeError):
        BUILTIN_PROVIDERS["minimax"].transcriptions_compat["path"] = "/other"


def test_provider_registry_auth_by_api_overrides_provider_auth():
    assert BUILTIN_PROVIDERS["anthropic"].auth_style_for() == "x-api-key"
    assert BUILTIN_PROVIDERS["azure_openai"].auth_style_for() == "api-key"
    assert BUILTIN_PROVIDERS["gemini"].auth_style_for("openai-completions") == "bearer"
    assert (
        BUILTIN_PROVIDERS["gemini"].auth_style_for("google-generative-ai")
        == "x-goog-api-key"
    )
    assert (
        BUILTIN_PROVIDERS["gemini"].auth_style_for("openai-completions", "x-api-key")
        == "bearer"
    )
    assert BUILTIN_PROVIDERS["anthropic"].auth_style_for(None, "bearer") == "bearer"
    assert BUILTIN_PROVIDERS["weknoracloud"].auth_style_for() == "signed"


def test_provider_registry_ports_builtin_endpoint_hooks():
    azure = BUILTIN_PROVIDERS["azure_openai"].route_endpoint(
        EndpointRequest(
            base_url="https://x.openai.azure.com/",
            model="deploy name",
            model_type="Embedding",
            api="openai-completions",
            embedding_api="openai-embeddings",
            extra={"api_version": "2024-10-21"},
        )
    )
    aliyun = BUILTIN_PROVIDERS["aliyun"].route_endpoint(
        EndpointRequest(
            base_url="https://dashscope.example/api/v1",
            model="embed",
            model_type="Embedding",
            api="openai-completions",
            embedding_api="dashscope-embeddings",
            extra={},
        )
    )
    volcengine = BUILTIN_PROVIDERS["volcengine"].route_endpoint(
        EndpointRequest(
            base_url="https://ark.example/api/v3/embeddings/multimodal",
            model="embed",
            model_type="Embedding",
            api="openai-completions",
            embedding_api="openai-embeddings",
            extra={},
        )
    )
    weknora = BUILTIN_PROVIDERS["weknoracloud"].route_endpoint(
        EndpointRequest(
            base_url="https://weknora.weixin.qq.com/",
            model="chat",
            model_type="KnowledgeQA",
            api="openai-completions",
            embedding_api="",
            extra={},
        )
    )

    assert azure is not None
    assert azure.url == (
        "https://x.openai.azure.com/openai/deployments/deploy%20name/embeddings"
    )
    assert azure.query == {"api-version": "2024-10-21"}
    assert aliyun is not None
    assert aliyun.url == (
        "https://dashscope.example/api/v1/services/embeddings/"
        "multimodal-embedding/multimodal-embedding"
    )
    assert volcengine is not None
    assert volcengine.url == "https://ark.example/api/v3/embeddings"
    assert weknora is not None
    assert weknora.url == "https://weknora.weixin.qq.com/api/v1/chat/completions"


def test_provider_registry_prefers_openai_responses_only_for_first_party_chat():
    openai = BUILTIN_PROVIDERS["openai"]
    assert openai.preferred_api("https://api.openai.com/v1", "KnowledgeQA") == (
        "openai-responses"
    )
    assert openai.preferred_api("https://api.openai.com/v1", "VLLM") is None
    assert openai.preferred_api("https://gateway.example/v1", "KnowledgeQA") is None


def test_provider_registry_validates_default_provider_config():
    anthropic = BUILTIN_PROVIDERS["anthropic"]

    with pytest.raises(ValueError, match="^API key is required for Anthropic$"):
        anthropic.validate_config(ProviderConfig(model_name="claude"))
    with pytest.raises(ValueError, match="^model name is required$"):
        anthropic.validate_config(ProviderConfig(api_key="secret"))

    anthropic.validate_config(ProviderConfig(api_key=" secret ", model_name="claude"))


def test_provider_registry_validates_generic_provider_config():
    generic = BUILTIN_PROVIDERS["generic"]

    with pytest.raises(ValueError, match="^config is nil$"):
        generic.validate_config(None)
    with pytest.raises(ValueError, match="^base URL is required for generic provider$"):
        generic.validate_config(ProviderConfig(model_name="model"))
    with pytest.raises(ValueError, match="^model name is required$"):
        generic.validate_config(ProviderConfig(base_url=" https://api.example/v1 "))

    generic.validate_config(
        ProviderConfig(base_url=" https://api.example/v1 ", model_name=" model ")
    )


def test_provider_registry_validates_gpustack_provider_config():
    gpustack = BUILTIN_PROVIDERS["gpustack"]

    with pytest.raises(ValueError, match="^config is nil$"):
        gpustack.validate_config(None)
    with pytest.raises(
        ValueError, match="^base URL is required for GPUStack provider$"
    ):
        gpustack.validate_config(ProviderConfig(api_key="key", model_name="model"))
    with pytest.raises(ValueError, match="^API key is required for GPUStack provider$"):
        gpustack.validate_config(
            ProviderConfig(base_url="https://gpu.example", model_name="model")
        )
    with pytest.raises(ValueError, match="^model name is required$"):
        gpustack.validate_config(
            ProviderConfig(base_url="https://gpu.example", api_key="key")
        )

    gpustack.validate_config(
        ProviderConfig(
            base_url="https://gpu.example", api_key="key", model_name="model"
        )
    )


def test_provider_registry_validates_huggingface_tei_provider_config():
    tei = BUILTIN_PROVIDERS["huggingface_tei"]

    with pytest.raises(ValueError, match="^config is nil$"):
        tei.validate_config(None)
    with pytest.raises(
        ValueError,
        match="^base URL is required for Hugging Face TEI provider$",
    ):
        tei.validate_config(ProviderConfig(model_name="model"))
    with pytest.raises(ValueError, match="^model name is required$"):
        tei.validate_config(ProviderConfig(base_url="https://tei.example"))

    tei.validate_config(
        ProviderConfig(base_url="https://tei.example", model_name="model")
    )


def test_provider_registry_keeps_weknora_cloud_config_validation_as_noop():
    weknora = BUILTIN_PROVIDERS["weknoracloud"]

    weknora.validate_config(None)
    weknora.validate_config(ProviderConfig())
