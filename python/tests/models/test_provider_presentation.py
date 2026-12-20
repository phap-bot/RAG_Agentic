from rag_agentic.models.provider_presentation import (
    BUILTIN_PROVIDER_PRESENTATION,
    get_provider_presentation,
)
from rag_agentic.models.provider_registry import (
    BUILTIN_PROVIDERS,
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


def test_provider_registry_auth_by_api_overrides_provider_auth():
    assert BUILTIN_PROVIDERS["anthropic"].auth_style_for() == "x-api-key"
    assert BUILTIN_PROVIDERS["azure_openai"].auth_style_for() == "api-key"
    assert (
        BUILTIN_PROVIDERS["gemini"].auth_style_for("openai-completions")
        == "bearer"
    )
    assert (
        BUILTIN_PROVIDERS["gemini"].auth_style_for("google-generative-ai")
        == "x-goog-api-key"
    )
    assert (
        BUILTIN_PROVIDERS["gemini"].auth_style_for(
            "openai-completions", "x-api-key"
        )
        == "bearer"
    )
    assert BUILTIN_PROVIDERS["anthropic"].auth_style_for(None, "bearer") == "bearer"
    assert BUILTIN_PROVIDERS["weknoracloud"].auth_style_for() == "signed"
