"""Localized presentation metadata for model providers.

Ports the presentation fields of ``internal/models/providers.Definition``.
Routing, credentials, and protocol behavior stay in the model runtime; this
module owns the stable labels and descriptions consumed by catalog views.
"""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class ProviderPresentation:
    name: str
    names: Mapping[str, str]
    description: str
    descriptions: Mapping[str, str]
    website: str


_GEMINI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_MINIMAX_GLOBAL_URL = "https://api.minimax.io/v1"
_MINIMAX_ANTHROPIC_URL = "https://api.minimax.cn/anthropic"
_ZHIPU_ANTHROPIC_URL = "https://open.bigmodel.cn/api/anthropic"


def _presentation(
    name: str,
    description: str,
    website: str = "",
    *,
    zh_name: str = "",
    zh_description: str = "",
) -> ProviderPresentation:
    return ProviderPresentation(
        name=name,
        names=MappingProxyType({"zh-CN": zh_name or name}),
        description=description,
        descriptions=MappingProxyType(
            {"zh-CN": zh_description} if zh_description else {}
        ),
        website=website,
    )


BUILTIN_PROVIDER_PRESENTATION: Mapping[str, ProviderPresentation] = MappingProxyType(
    {
        "aliyun": _presentation(
            "Alibaba Cloud DashScope",
            "qwen-plus, qwen3.8-max, deepseek-v4-pro, text-embedding-v4, gte-rerank-v2, etc.",
            "https://bailian.console.aliyun.com",
            zh_name="阿里云 DashScope",
        ),
        "anthropic": _presentation(
            "Anthropic",
            "Claude models via the native Anthropic Messages API: claude-opus-5, claude-sonnet-5, claude-haiku-4-5, etc.",
            "https://console.anthropic.com",
        ),
        "azure_openai": _presentation(
            "Azure OpenAI",
            "gpt-4o, gpt-5, o3, text-embedding-3-large deployments, etc.",
            "https://ai.azure.com",
        ),
        "cohere": _presentation(
            "Cohere",
            "Cohere text reranking (rerank-v4.0-pro, rerank-v4.0-fast, rerank-v3.5)",
            "https://cohere.com",
        ),
        "deepseek": _presentation(
            "DeepSeek",
            "deepseek-flash, deepseek-v4-pro",
            "https://platform.deepseek.com",
            zh_name="DeepSeek 深度求索",
        ),
        "gemini": _presentation(
            "Google Gemini",
            "gemini-3.8-flash, gemini-3.1-pro-preview, gemini-2.5-pro, gemini-embedding-2, etc. "
            f"Native generateContent by default; set base_url to {_GEMINI_COMPAT_URL} "
            "to keep the OpenAI-compatible protocol.",
            "https://aistudio.google.com",
            zh_description=(
                "gemini-3.8-flash, gemini-3.1-pro-preview, gemini-2.5-pro, gemini-embedding-2 等。"
                f"默认走原生 generateContent 协议；将 base_url 指向 {_GEMINI_COMPAT_URL}"
                " 可继续使用 OpenAI 兼容协议。"
            ),
        ),
        "generic": _presentation(
            "Custom (OpenAI-compatible)",
            "Any OpenAI-compatible endpoint (vLLM, SGLang, Xinference, Ollama, ...)",
            zh_name="自定义 (OpenAI兼容接口)",
            zh_description="任意 OpenAI 兼容接口（vLLM、SGLang、Xinference、Ollama 等）",
        ),
        "gpustack": _presentation(
            "GPUStack",
            "Choose your deployed model on GPUStack",
            "https://gpustack.ai",
            zh_description="选择你在 GPUStack 上部署的模型",
        ),
        "huggingface_tei": _presentation(
            "Hugging Face TEI",
            "Self-hosted reranker served by Text Embeddings Inference",
            "https://huggingface.co/docs/text-embeddings-inference",
            zh_description="通过 Text Embeddings Inference 自部署的重排模型",
        ),
        "hunyuan": _presentation(
            "Tencent Hunyuan",
            "hunyuan-t1-latest, hunyuan-turbos-latest, hunyuan-a13b, hunyuan-embedding, etc.",
            "https://cloud.tencent.com/product/hunyuan",
            zh_name="腾讯混元 Hunyuan",
        ),
        "jina": _presentation(
            "Jina AI",
            "jina-embeddings-v5-text-small, jina-embeddings-v4, jina-reranker-v3.5, jina-reranker-m0, etc.",
            "https://jina.ai",
            zh_name="Jina",
        ),
        "litellm": _presentation(
            "LiteLLM",
            "Self-hosted LiteLLM proxy: one OpenAI-compatible endpoint to 100+ ",
            "https://docs.litellm.ai",
            zh_description="自建 LiteLLM 代理：一个 OpenAI 兼容入口对接 100+ 模型服务。",
        ),
        "lkeap": _presentation(
            "Tencent Cloud LKEAP",
            "deepseek-v3.2, deepseek-v3.1-terminus, deepseek-r1-0528, lke-reranker-base",
            "https://cloud.tencent.com/product/lkeap",
            zh_name="腾讯云 LKEAP",
            zh_description="DeepSeek-V3.2、DeepSeek-V3.1-Terminus、DeepSeek-R1-0528、lke-reranker-base",
        ),
        "longcat": _presentation(
            "LongCat AI",
            "LongCat-2.0",
            "https://longcat.chat/platform",
            zh_name="美团 LongCat",
        ),
        "mimo": _presentation(
            "Xiaomi MiMo",
            "mimo-v2.5-pro, mimo-v2.5",
            "https://platform.xiaomimimo.com",
            zh_name="小米 MiMo",
        ),
        "minimax": _presentation(
            "MiniMax",
            "MiniMax-M4, MiniMax-M3, MiniMax-M2.7, etc. Global endpoint "
            f"{_MINIMAX_GLOBAL_URL}; Anthropic-compatible facade {_MINIMAX_ANTHROPIC_URL}",
            "https://platform.minimax.cn",
            zh_description=(
                "MiniMax-M4、MiniMax-M3、MiniMax-M2.7 等。国际版 "
                f"{_MINIMAX_GLOBAL_URL}；Anthropic 兼容接口 {_MINIMAX_ANTHROPIC_URL}"
            ),
        ),
        "modelscope": _presentation(
            "ModelScope",
            "Qwen/Qwen3-235B-A22B-Instruct-2507, ZhipuAI/GLM-4.6, Qwen/Qwen3-Embedding-8B, etc.",
            "https://modelscope.cn",
            zh_name="魔搭 ModelScope",
        ),
        "moonshot": _presentation(
            "Moonshot AI",
            "kimi-k3, kimi-k2.7-code, kimi-k2.7-code-highspeed, kimi-k2.6",
            "https://platform.kimi.com",
            zh_name="月之暗面 Moonshot",
        ),
        "novita": _presentation(
            "Novita AI",
            "moonshotai/kimi-k3, zai-org/glm-5.2, deepseek/deepseek-v4-pro, qwen/qwen3-embedding-0.6b, etc.",
            "https://novita.ai",
        ),
        "nvidia": _presentation(
            "NVIDIA",
            "nvidia/nemotron-3-ultra-550b-a55b, deepseek-ai/deepseek-v4-pro-0813, "
            "nvidia/nemotron-3-embed-1b, nvidia/nv-rerankqa-mistral-4b-v3, etc.",
            "https://build.nvidia.com",
        ),
        "openai": _presentation(
            "OpenAI",
            "gpt-6-astra, gpt-5.6-sol, gpt-5.5, gpt-4.1, text-embedding-3-large, etc.",
            "https://developers.openai.com",
        ),
        "openrouter": _presentation(
            "OpenRouter",
            "openai/gpt-5.5, anthropic/claude-opus-5, google/gemini-3.8-flash, "
            "deepseek/deepseek-v4-pro, etc.",
            "https://openrouter.ai",
        ),
        "pinecone": _presentation(
            "Pinecone",
            "Pinecone Inference standalone reranking (bge-reranker-v2-m3, pinecone-rerank-v0)",
            "https://www.pinecone.io",
        ),
        "qianfan": _presentation(
            "Baidu Qianfan",
            "ernie-5.0-thinking-preview, ernie-4.5-turbo-128k, embedding-v1, bce-reranker-base, etc.",
            "https://console.bce.baidu.com/qianfan",
            zh_name="百度千帆 Baidu Cloud",
        ),
        "qiniu": _presentation(
            "Qiniu Cloud",
            "deepseek/deepseek-v3.2-251201, z-ai/glm-4.7, qwen3.5-397b-a17b, etc.",
            "https://portal.qiniu.com/ai-inference",
            zh_name="七牛云 Qiniu",
        ),
        "requesty": _presentation(
            "Requesty",
            "openai/gpt-5.5, anthropic/claude-opus-5, google/gemini-3.1-pro-preview, zai/glm-5.2, etc.",
            "https://requesty.ai",
        ),
        "runcrate": _presentation(
            "Runcrate",
            "deepseek-ai/DeepSeek-V4.1-Flash, zai-org/GLM-5.3, Qwen/Qwen3.8-Flash, "
            "Qwen/Qwen3-Embedding-8B, etc.",
            "https://www.runcrate.ai/inference/free?utm_source=WeKnora&utm_medium=directory&utm_campaign=gpu_pricing",
        ),
        "siliconflow": _presentation(
            "SiliconFlow",
            "deepseek-ai/DeepSeek-V4-Pro, zai-org/GLM-5.2, Qwen/Qwen3.5-397B-A17B, BAAI/bge-m3, etc.",
            "https://cloud.siliconflow.cn",
            zh_name="硅基流动 SiliconFlow",
        ),
        "volcengine": _presentation(
            "Volcengine Ark",
            "doubao-seed-2-1-pro-260628, deepseek-v4-pro-ga-260813, "
            "doubao-embedding-vision-250615, doubao-seed-rerank, etc.",
            "https://console.volcengine.com/ark",
            zh_name="火山引擎 Volcengine",
        ),
        "weknoracloud": _presentation(
            "WeKnora Cloud",
            "WeKnora managed models: chat, embedding, rerank, vlm",
            "https://weknora.weixin.qq.com",
            zh_name="WeKnora 云服务",
            zh_description="WeKnora云服务，模型：chat, embedding, rerank, vlm",
        ),
        "zhipu": _presentation(
            "Zhipu BigModel",
            "glm-5.3, glm-5.2, glm-4.7, embedding-3, rerank; "
            f"Anthropic-compatible facade at {_ZHIPU_ANTHROPIC_URL}",
            "https://open.bigmodel.cn",
            zh_name="智谱 BigModel",
            zh_description=(
                "glm-5.3, glm-5.2, glm-4.7, embedding-3, rerank；Anthropic 兼容接口 "
                f"{_ZHIPU_ANTHROPIC_URL}"
            ),
        ),
    }
)


def get_provider_presentation(provider_id: str) -> ProviderPresentation | None:
    """Return a built-in provider's immutable display metadata, if registered."""
    return BUILTIN_PROVIDER_PRESENTATION.get(provider_id.strip().lower())


def get_provider_icon_data_uri(provider_id: str) -> str:
    """Return the provider's bundled SVG icon in the Go DTO wire format."""
    icon_dir = Path(__file__).with_name("provider_icons")
    icon_name = provider_id.strip().lower()
    if not icon_name.replace("_", "").isalnum():
        icon_name = "generic"
    icon_path = icon_dir / f"{icon_name}.svg"
    if not icon_path.is_file():
        icon_path = icon_dir / "generic.svg"
    try:
        svg = icon_path.read_bytes()
    except OSError:
        return ""
    return "data:image/svg+xml;base64," + b64encode(svg).decode("ascii")


__all__ = [
    "BUILTIN_PROVIDER_PRESENTATION",
    "ProviderPresentation",
    "get_provider_icon_data_uri",
    "get_provider_presentation",
]
