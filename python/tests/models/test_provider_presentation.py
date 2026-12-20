from rag_agentic.models.provider_presentation import (
    BUILTIN_PROVIDER_PRESENTATION,
    get_provider_presentation,
)


def test_provider_presentation_covers_every_builtin_go_provider():
    assert set(BUILTIN_PROVIDER_PRESENTATION) == {
        "aliyun", "anthropic", "azure_openai", "cohere", "deepseek", "gemini",
        "generic", "gpustack", "huggingface_tei", "hunyuan", "jina", "litellm",
        "lkeap", "longcat", "mimo", "minimax", "modelscope", "moonshot",
        "novita", "nvidia", "openai", "openrouter", "pinecone", "qianfan",
        "qiniu", "requesty", "runcrate", "siliconflow", "volcengine",
        "weknoracloud", "zhipu",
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
