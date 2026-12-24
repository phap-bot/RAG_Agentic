from __future__ import annotations

from base64 import b64decode
from urllib.parse import urlsplit

from rag_agentic.models.provider_presentation import (
    get_provider_icon_data_uri,
    get_provider_presentation,
)
from rag_agentic.models.provider_registry import get_provider, list_providers
from rag_agentic.models.runtime import ModelRuntime


_GO_BUILTIN_PROVIDER_IDS = frozenset(
    {
        "generic",
        "weknoracloud",
        "huggingface_tei",
        "aliyun",
        "zhipu",
        "volcengine",
        "hunyuan",
        "siliconflow",
        "deepseek",
        "minimax",
        "moonshot",
        "mimo",
        "modelscope",
        "qianfan",
        "qiniu",
        "longcat",
        "lkeap",
        "openai",
        "azure_openai",
        "anthropic",
        "gemini",
        "openrouter",
        "litellm",
        "requesty",
        "pinecone",
        "jina",
        "nvidia",
        "novita",
        "gpustack",
        "cohere",
        "runcrate",
    }
)


def test_builtin_provider_registry_matches_go_vendor_set_and_required_metadata():
    providers = list_providers()
    assert len(providers) == 31
    assert {provider.id for provider in providers} == _GO_BUILTIN_PROVIDER_IDS

    for provider in providers:
        assert provider.id == provider.id.lower()
        assert provider.model_types
        assert get_provider(provider.id) is provider
        assert get_provider_presentation(provider.id) is not None
        icon = get_provider_icon_data_uri(provider.id)
        assert icon.startswith("data:image/svg+xml;base64,")
        svg = b64decode(icon.partition(",")[2].encode("ascii")).strip()
        assert svg.startswith(b"<svg")
        assert len(svg) <= 6 * 1024
        if provider.requires_auth:
            assert provider.auth


def test_builtin_provider_default_urls_and_catalog_entries_are_resolvable():
    runtime = ModelRuntime()
    for provider in list_providers():
        for model_type in provider.model_types:
            base_url = provider.get_default_url(model_type)
            if provider.id in {"generic", "huggingface_tei"}:
                assert base_url == ""
            else:
                assert urlsplit(base_url).scheme in {"http", "https"}
                assert urlsplit(base_url).netloc

        for entry in runtime.models(provider.id):
            assert entry.get("id") or entry.get("match"), provider.id
            model_id = entry.get("id")
            if not model_id or entry.get("deprecated"):
                continue
            kind = str(entry.get("type") or "KnowledgeQA").casefold()
            if kind == "knowledgeqa":
                assert runtime._find_model(provider.id, model_id) is not None
            elif kind == "embedding":
                assert runtime._find_embedding_model(provider.id, model_id) is not None
            elif kind == "rerank":
                assert runtime._find_rerank_model(provider.id, model_id) is not None
            elif kind == "asr":
                assert runtime._find_transcription_model(provider.id, model_id) is not None
