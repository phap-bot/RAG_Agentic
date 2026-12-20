"""Immutable built-in provider contracts used by the Python model runtime.

The static fields mirror ``internal/models/providers`` and the normalization
performed by ``internal/models/runtime``. Request hooks and mutable deployment
overrides remain owned by their respective runtime units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class ProviderDefinition:
    id: str
    api: str
    model_types: frozenset[str]
    requires_auth: bool
    auth: str
    order: int
    url_patterns: tuple[str, ...] = ()
    auth_by_api: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


def _provider(
    provider_id: str,
    model_types: str,
    order: int,
    patterns: tuple[str, ...] = (),
    *,
    api: str = "openai-completions",
    auth: str = "bearer",
    requires_auth: bool = True,
    auth_by_api: Mapping[str, str] | None = None,
) -> ProviderDefinition:
    return ProviderDefinition(
        id=provider_id,
        api=api,
        model_types=frozenset(model_types.split()),
        requires_auth=requires_auth,
        auth=auth,
        order=order,
        url_patterns=patterns,
        auth_by_api=MappingProxyType(dict(auth_by_api or {})),
    )


_BUILTINS = (
    _provider(
        "aliyun",
        "KnowledgeQA Embedding Rerank VLLM ASR",
        10,
        ("dashscope.aliyuncs.com",),
    ),
    _provider(
        "anthropic",
        "KnowledgeQA",
        32,
        ("api.anthropic.com",),
        api="anthropic-messages",
        auth="x-api-key",
    ),
    _provider(
        "azure_openai",
        "KnowledgeQA Embedding VLLM",
        31,
        ("openai.azure.com",),
        auth="api-key",
    ),
    _provider("cohere", "Rerank", 57, ("api.cohere.com",)),
    _provider("deepseek", "KnowledgeQA", 30, ("api.deepseek.com",)),
    _provider(
        "gemini",
        "KnowledgeQA Embedding",
        33,
        ("generativelanguage.googleapis.com",),
        api="google-generative-ai",
        auth="x-goog-api-key",
        auth_by_api={"openai-completions": "bearer"},
    ),
    _provider(
        "generic", "KnowledgeQA Embedding Rerank VLLM ASR", 0, requires_auth=False
    ),
    _provider("gpustack", "KnowledgeQA Embedding Rerank VLLM ASR", 60, ("gpustack",)),
    _provider("huggingface_tei", "Rerank", 61, requires_auth=False),
    _provider("hunyuan", "KnowledgeQA Embedding", 13, ("hunyuan.cloud.tencent.com",)),
    _provider("jina", "Embedding Rerank", 50, ("api.jina.ai",)),
    _provider("litellm", "KnowledgeQA Embedding Rerank VLLM ASR", 41, ("litellm",)),
    _provider(
        "lkeap",
        "KnowledgeQA Rerank",
        23,
        ("lkeap.cloud.tencent.com", "api.lkeap", "lkeap.tencentcloudapi.com"),
    ),
    _provider("longcat", "KnowledgeQA", 22, ("longcat.chat",)),
    _provider("mimo", "KnowledgeQA ASR", 18, ("xiaomimimo.com",)),
    _provider(
        "minimax", "KnowledgeQA ASR", 16, ("minimax.cn", "minimax.io", "minimaxi.com")
    ),
    _provider("modelscope", "KnowledgeQA Embedding VLLM", 19, ("modelscope.cn",)),
    _provider("moonshot", "KnowledgeQA VLLM", 17, ("moonshot.ai", "moonshot.cn")),
    _provider(
        "novita",
        "KnowledgeQA Embedding Rerank VLLM",
        52,
        ("api.novita.ai", "novita.ai"),
    ),
    _provider("nvidia", "KnowledgeQA Embedding Rerank VLLM", 51, ("nvidia.com",)),
    _provider("openai", "KnowledgeQA Embedding VLLM ASR", 30, ("api.openai.com",)),
    _provider(
        "openrouter", "KnowledgeQA Embedding Rerank VLLM ASR", 40, ("openrouter.ai",)
    ),
    _provider("pinecone", "Rerank", 56, ("api.pinecone.io",), auth="api-key"),
    _provider(
        "qianfan",
        "KnowledgeQA Embedding Rerank VLLM",
        20,
        ("qianfan.baidubce.com", "baidubce.com"),
    ),
    _provider(
        "qiniu",
        "KnowledgeQA",
        21,
        ("qiniuapi.com", "qiniu", "qnaigc.com", "modelink.ai"),
    ),
    _provider(
        "requesty",
        "KnowledgeQA Embedding VLLM ASR",
        42,
        ("router.requesty.ai", "requesty.ai"),
    ),
    _provider("runcrate", "KnowledgeQA Embedding VLLM", 53, ("api.runcrate.ai",)),
    _provider(
        "siliconflow", "KnowledgeQA Embedding Rerank VLLM ASR", 14, ("siliconflow.cn",)
    ),
    _provider(
        "volcengine",
        "KnowledgeQA Embedding Rerank VLLM",
        12,
        ("volces.com", "volcengine"),
    ),
    _provider(
        "weknoracloud",
        "KnowledgeQA Embedding Rerank VLLM",
        1,
        ("weknora.weixin.qq.com",),
        auth="signed",
    ),
    _provider(
        "zhipu",
        "KnowledgeQA Embedding Rerank VLLM ASR",
        11,
        ("open.bigmodel.cn", "zhipu"),
    ),
)

BUILTIN_PROVIDERS: Mapping[str, ProviderDefinition] = MappingProxyType(
    {provider.id: provider for provider in _BUILTINS}
)


def get_provider(provider_id: str) -> ProviderDefinition | None:
    """Return a built-in definition after Go-compatible ID normalization."""
    return BUILTIN_PROVIDERS.get(provider_id.strip().lower())


def list_providers() -> tuple[ProviderDefinition, ...]:
    """Return definitions in Go runtime UI order (Order, then ID)."""
    return tuple(
        sorted(BUILTIN_PROVIDERS.values(), key=lambda item: (item.order, item.id))
    )


def detect_provider(base_url: str) -> str:
    """Infer a provider using longest URL pattern, order, then provider ID."""
    lowered = base_url.lower()
    matches = (
        (-len(pattern), provider.order, provider.id)
        for provider in BUILTIN_PROVIDERS.values()
        for pattern in provider.url_patterns
        if pattern and pattern.lower() in lowered
    )
    best = min(matches, default=None)
    return best[2] if best is not None else "generic"


__all__ = [
    "BUILTIN_PROVIDERS",
    "ProviderDefinition",
    "detect_provider",
    "get_provider",
    "list_providers",
]
