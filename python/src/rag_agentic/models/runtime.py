"""Resolve chat provider/model metadata and assemble protocol endpoints.

The generated model catalog remains a single shared source in the repository
while Go and Python runtimes coexist. This module resolves migrated provider
profiles against the shared Anthropic, OpenAI and native Gemini protocols.
Vendor behavior is ported from Tencent/WeKnora's Go provider definitions;
original attribution and terms are retained in the repository LICENSE.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping
from urllib.parse import quote, urlsplit

from rag_agentic.models.api import ALL_REASONING_EFFORTS, API, ThinkingLevelMap
from rag_agentic.models.embedding_contracts import (
    EmbeddingAPI,
    EmbeddingsSettings,
)
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.transcription_contracts import (
    LANGUAGE_ASR_OPTIONS,
    LANGUAGE_FORM,
    LANGUAGE_HEADER,
    TranscriptionAPI,
    TranscriptionsSettings,
)
from rag_agentic.models.endpoint import (
    Endpoint,
    bearer_auth,
    header_auth,
    no_auth,
    same_url_origin,
)
from rag_agentic.models.protocols.anthropic_messages import AnthropicMessagesSettings
from rag_agentic.models.protocols.google_generative_ai import (
    GoogleGenerativeAISettings,
)
from rag_agentic.models.chat_factory import create_chat_client, decorate_chat_client
from rag_agentic.models.protocols.openai_completions import (
    MessageSettings,
    RequestSettings,
    ResponseSettings,
    ThinkingSettings,
    THINKING_FORMAT_CHAT_TEMPLATE_KWARGS,
    THINKING_FORMAT_ENABLE_THINKING,
    THINKING_FORMAT_OPENAI,
    THINKING_FORMAT_OPENROUTER,
    THINKING_FORMAT_THINKING_TYPE,
)
from rag_agentic.models.protocols.openai_responses import OpenAIResponsesSettings
from rag_agentic.models.weknora_cloud_signing import WeKnoraCloudSigner


CATALOG_RELATIVE_PATH = Path("internal/models/catalog/data/models.generated.json")
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
ALIYUN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
HUNYUAN_BASE_URL = "https://api.hunyuan.cloud.tencent.com/v1"
MOONSHOT_BASE_URL = "https://api.moonshot.ai/v1"
LONGCAT_BASE_URL = "https://api.longcat.chat/openai/v1"
MINIMAX_BASE_URL = "https://api.minimax.cn/v1"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
VOLCENGINE_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
QIANFAN_BASE_URL = "https://qianfan.baidubce.com/v2"
JINA_BASE_URL = "https://api.jina.ai/v1"
QINIU_BASE_URL = "https://api.qnaigc.com/v1"
ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
ZHIPU_RERANK_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/rerank"
MODELSCOPE_BASE_URL = "https://api-inference.modelscope.cn/v1"
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NOVITA_BASE_URL = "https://api.novita.ai/openai/v1"
REQUESTY_BASE_URL = "https://router.requesty.ai/v1"
RUNCRATE_BASE_URL = "https://api.runcrate.ai/v1"
MIMO_BASE_URL = "https://api.xiaomimimo.com/v1"
GPUSTACK_BASE_URL = "http://your_gpustack_server_url/v1"
LITELLM_BASE_URL = "http://your_litellm_proxy/v1"
LKEAP_BASE_URL = "https://api.lkeap.cloud.tencent.com/v1"
AZURE_OPENAI_BASE_URL = "https://{resource}.openai.azure.com"
WEKNORA_CLOUD_BASE_URL = "https://weknora.weixin.qq.com"
VOLCENGINE_EMBEDDING_BASE_URL = (
    "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal"
)
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
COHERE_BASE_URL = "https://api.cohere.com/v2"
ALIYUN_RERANK_BASE_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)
NVIDIA_RERANK_BASE_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/reranking"
PINECONE_RERANK_BASE_URL = "https://api.pinecone.io"
VOLCENGINE_RERANK_BASE_URL = (
    "https://api-knowledgebase.mlp.cn-beijing.volces.com"
)
LKEAP_RERANK_BASE_URL = "https://lkeap.tencentcloudapi.com"
_PYTHON_CHAT_PROVIDERS = frozenset(
    {
        "anthropic", "openai", "azure_openai", "gemini", "deepseek", "aliyun", "mimo",
        "litellm", "weknoracloud",
        "openrouter", "novita", "requesty", "runcrate", "hunyuan", "moonshot", "lkeap", "longcat", "minimax", "nvidia",
        "qianfan", "qiniu", "zhipu", "modelscope", "siliconflow", "gpustack",
        "volcengine", "generic",
    }
)
_TRANSCRIPTION_PROVIDERS = frozenset(
    {
        "generic",
        "aliyun",
        "gpustack",
        "litellm",
        "mimo",
        "minimax",
        "openai",
        "openrouter",
        "requesty",
        "siliconflow",
        "zhipu",
    }
)
_TRANSCRIPTION_DEFAULT_BASE_URLS = {
    "aliyun": ALIYUN_BASE_URL,
    "gpustack": GPUSTACK_BASE_URL,
    "litellm": LITELLM_BASE_URL,
    "mimo": MIMO_BASE_URL,
    "minimax": MINIMAX_BASE_URL,
    "openai": OPENAI_BASE_URL,
    "openrouter": OPENROUTER_BASE_URL,
    "requesty": REQUESTY_BASE_URL,
    "siliconflow": SILICONFLOW_BASE_URL,
    "zhipu": ZHIPU_BASE_URL,
}
_CHAT_DEFAULT_BASE_URLS = {
    "anthropic": ANTHROPIC_BASE_URL,
    "openai": OPENAI_BASE_URL,
    "azure_openai": AZURE_OPENAI_BASE_URL,
    "gemini": GEMINI_BASE_URL,
    "deepseek": DEEPSEEK_BASE_URL,
    "aliyun": ALIYUN_BASE_URL,
    "hunyuan": HUNYUAN_BASE_URL,
    "moonshot": MOONSHOT_BASE_URL,
    "lkeap": LKEAP_BASE_URL,
    "longcat": LONGCAT_BASE_URL,
    "minimax": MINIMAX_BASE_URL,
    "mimo": MIMO_BASE_URL,
    "nvidia": NVIDIA_BASE_URL,
    "volcengine": VOLCENGINE_BASE_URL,
    "qianfan": QIANFAN_BASE_URL,
    "qiniu": QINIU_BASE_URL,
    "zhipu": ZHIPU_BASE_URL,
    "modelscope": MODELSCOPE_BASE_URL,
    "siliconflow": SILICONFLOW_BASE_URL,
    "weknoracloud": WEKNORA_CLOUD_BASE_URL,
    "novita": NOVITA_BASE_URL,
    "requesty": REQUESTY_BASE_URL,
}
_EMBEDDING_DEFAULT_BASE_URLS = {
    "openai": OPENAI_BASE_URL,
    "azure_openai": AZURE_OPENAI_BASE_URL,
    "openrouter": OPENROUTER_BASE_URL,
    "requesty": REQUESTY_BASE_URL,
    "runcrate": RUNCRATE_BASE_URL,
    "hunyuan": HUNYUAN_BASE_URL,
    "qianfan": QIANFAN_BASE_URL,
    "jina": JINA_BASE_URL,
    "nvidia": NVIDIA_BASE_URL,
    "aliyun": ALIYUN_BASE_URL,
    "volcengine": VOLCENGINE_EMBEDDING_BASE_URL,
    "gemini": GEMINI_BASE_URL,
    "modelscope": MODELSCOPE_BASE_URL,
    "zhipu": ZHIPU_BASE_URL,
    "siliconflow": SILICONFLOW_BASE_URL,
}
_RERANK_DEFAULT_BASE_URLS = {
    "cohere": COHERE_BASE_URL,
    "jina": JINA_BASE_URL,
    "openrouter": OPENROUTER_BASE_URL,
    "novita": NOVITA_BASE_URL,
    "qianfan": QIANFAN_BASE_URL,
    "aliyun": ALIYUN_RERANK_BASE_URL,
    "nvidia": NVIDIA_RERANK_BASE_URL,
    "volcengine": VOLCENGINE_RERANK_BASE_URL,
    "lkeap": LKEAP_RERANK_BASE_URL,
    "pinecone": PINECONE_RERANK_BASE_URL,
    "zhipu": ZHIPU_RERANK_BASE_URL,
    "siliconflow": SILICONFLOW_BASE_URL,
}
LEGACY_EMBEDDING_TRUNCATE_PROMPT_TOKENS = 511
_EMBEDDING_COMPAT_FIELDS = {
    "api": "api",
    "path": "path",
    "send_encoding_format": "send_encoding_format",
    "dimensions_field": "dimensions_field",
    "truncate_field": "truncate_field",
    "truncate_value": "truncate_value",
    "input_type_field": "input_type_field",
    "input_type_values": "input_type_values",
    "max_batch_size": "max_batch_size",
    "max_input_chars": "max_input_chars",
    "accepts_truncate_prompt_tokens": "accepts_truncate_prompt_tokens",
    "request_timeout_seconds": "request_timeout_seconds",
    "extra_body": "extra_body",
    "image_field": "image_field",
    "max_image_batch_size": "max_image_batch_size",
    "max_image_bytes": "max_image_bytes",
    "image_mime_types": "image_mime_types",
    "image_format": "image_format",
    "image_prompt": "image_prompt",
    "text_as_messages": "text_as_messages",
    "batch_messages": "batch_messages",
}
_EMBEDDING_BOOL_FIELDS = {
    "send_encoding_format",
    "accepts_truncate_prompt_tokens",
    "text_as_messages",
    "batch_messages",
}
_EMBEDDING_INT_FIELDS = {
    "max_batch_size",
    "max_input_chars",
    "request_timeout_seconds",
    "max_image_batch_size",
    "max_image_bytes",
}
_EMBEDDING_STRING_FIELDS = {
    "path",
    "dimensions_field",
    "truncate_field",
    "truncate_value",
    "input_type_field",
    "image_field",
    "image_format",
    "image_prompt",
}
_PROVIDER_URL_PATTERNS = {
    # (UI order, URL substrings), mirrored from internal/models/providers.
    "aliyun": (10, ("dashscope.aliyuncs.com",)),
    "anthropic": (32, ("api.anthropic.com",)),
    "azure_openai": (31, ("openai.azure.com",)),
    "cohere": (57, ("api.cohere.com",)),
    "deepseek": (30, ("api.deepseek.com",)),
    "gemini": (33, ("generativelanguage.googleapis.com",)),
    "gpustack": (60, ("gpustack",)),
    "hunyuan": (13, ("hunyuan.cloud.tencent.com",)),
    "jina": (50, ("api.jina.ai",)),
    "litellm": (41, ("litellm",)),
    "lkeap": (
        23,
        ("lkeap.cloud.tencent.com", "api.lkeap", "lkeap.tencentcloudapi.com"),
    ),
    "longcat": (22, ("longcat.chat",)),
    "mimo": (18, ("xiaomimimo.com",)),
    "minimax": (16, ("minimax.cn", "minimax.io", "minimaxi.com")),
    "modelscope": (19, ("modelscope.cn",)),
    "moonshot": (17, ("moonshot.ai", "moonshot.cn")),
    "novita": (52, ("api.novita.ai", "novita.ai")),
    "nvidia": (51, ("nvidia.com",)),
    "openai": (30, ("api.openai.com",)),
    "openrouter": (40, ("openrouter.ai",)),
    "pinecone": (56, ("api.pinecone.io",)),
    "qianfan": (20, ("qianfan.baidubce.com", "baidubce.com")),
    "qiniu": (21, ("qiniuapi.com", "qiniu", "qnaigc.com", "modelink.ai")),
    "requesty": (42, ("router.requesty.ai", "requesty.ai")),
    "runcrate": (53, ("api.runcrate.ai",)),
    "siliconflow": (14, ("siliconflow.cn",)),
    "volcengine": (12, ("volces.com", "volcengine")),
    "weknoracloud": (1, ("weknora.weixin.qq.com",)),
    "zhipu": (11, ("open.bigmodel.cn", "zhipu")),
}
_RERANK_COMPAT_FIELDS = {
    "path": ("path", str),
    "send_top_n": ("send_top_n", bool),
    "send_return_documents": ("send_return_documents", bool),
    "score_scale": ("score_scale", str),
    "truncate": ("truncate", str),
    "max_documents": ("max_documents", int),
    "max_query_chars": ("max_query_chars", int),
    "max_document_chars": ("max_document_chars", int),
    "max_request_chars": ("max_request_chars", int),
    "max_concurrency": ("max_concurrency", int),
    "request_timeout_seconds": ("request_timeout_seconds", int),
    "accepts_truncate_prompt_tokens": ("accepts_truncate_prompt_tokens", bool),
    "unsupported_reason": ("unsupported_reason", str),
    "extra_body": ("extra_body", dict),
    "image_field": ("image_field", str),
    "max_image_batch_size": ("max_image_batch_size", int),
    "max_image_bytes": ("max_image_bytes", int),
    "image_mime_types": ("image_mime_types", list),
}
_ANTHROPIC_VENDOR_LEVELS = {"minimal": "low"}
_ANTHROPIC_COMPAT_FIELDS = {
    "thinking_mode": "thinking_mode",
    "thinking_off_type": "thinking_off_type",
    "supports_effort": "supports_effort",
    "thinking_budgets": "thinking_budgets",
    "default_max_tokens": "default_max_tokens",
    "supports_temperature": "supports_temperature",
    "temperature_with_thinking": "temperature_with_thinking",
    "supports_top_p": "supports_top_p",
    "supports_cache_control": "supports_cache_control",
    "supports_cache_control_on_tools": "supports_cache_control_on_tool",
    "long_cache_ttl": "long_cache_ttl",
    "version": "version",
    "beta_headers": "beta_headers",
    "interleaved_thinking_beta": "interleaved_thinking_beta",
    "prompt_cache_accounting": "prompt_cache_accounting",
    "extra_body": "extra_body",
}
_OPENAI_COMPAT_FIELDS = {
    "max_tokens_field": "request_settings.max_tokens_field",
    "thinking_format": "thinking_settings.format",
    "thinking_enabled_value": "thinking_settings.thinking_enabled_value",
    "thinking_always_send": "thinking_settings.thinking_always_send",
    "thinking_disable_on_non_stream": "thinking_settings.thinking_disable_on_non_stream",
    "thinking_budget_field": "thinking_settings.thinking_budget_field",
    "thinking_budget_excludes_effort": "thinking_settings.thinking_budget_excludes_effort",
    "reasoning_effort_field": "thinking_settings.reasoning_effort_field",
    "supports_reasoning_effort": "thinking_settings.supports_reasoning_effort",
    "supports_developer_role": "message_settings.supports_developer_role",
    "supports_store": "request_settings.supports_store",
    "supports_usage_in_streaming": "request_settings.supports_usage_in_streaming",
    "supports_temperature": "request_settings.supports_temperature",
    "fixed_temperature": "request_settings.fixed_temperature",
    "supports_seed": "request_settings.supports_seed",
    "tool_choice_modes": "request_settings.tool_choice_modes",
    "supports_parallel_tool_calls": "request_settings.supports_parallel_tool_calls",
    "supports_response_format": "request_settings.supports_response_format",
    "supports_multi_content": "message_settings.supports_multi_content",
    "replay_reasoning_content": "message_settings.replay_reasoning_content",
    "prompt_cache_key": "request_settings.prompt_cache_key",
    "cache_control_format": "request_settings.cache_control_format",
    "prompt_cache_accounting": "response_settings.prompt_cache_accounting",
    "tool_call_extra_fields": "message_settings.tool_call_extra_fields",
    "reasoning_fields": "response_settings.reasoning_fields",
    "extra_body": "request_settings.extra_body",
}
_OPENAI_RESPONSES_COMPAT_FIELDS = {
    "supports_developer_role": "supports_developer_role",
    "supports_max_output_tokens": "supports_max_output_tokens",
    "supports_reasoning_summary": "supports_reasoning_summary",
    "supports_encrypted_reasoning": "supports_encrypted_reasoning",
    "supports_store": "supports_store",
    "supports_temperature": "supports_temperature",
    "prompt_cache_key": "prompt_cache_key",
    "supports_long_cache_retention": "supports_long_cache_retention",
    "supports_parallel_tool_calls": "supports_parallel_tool_calls",
    "extra_body": "extra_body",
}
_GOOGLE_GENERATIVE_AI_COMPAT_FIELDS = {
    "thinking_mode",
    "thinking_budgets",
    "include_thoughts",
    "supports_seed",
    "supports_penalty",
    "extra_generation_config",
    "prompt_cache_accounting",
    "api_version_prefix",
}
_ALL_REASONING_LEVELS = tuple(ALL_REASONING_EFFORTS)


def _catalog_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / CATALOG_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"model catalog not found at repository path {CATALOG_RELATIVE_PATH}"
    )


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_MODEL_TYPE_NAMES = {
    "knowledgeqa": "KnowledgeQA",
    "embedding": "Embedding",
    "rerank": "Rerank",
    "vllm": "VLLM",
    "asr": "ASR",
}


def _interpolate_env(value: str) -> str:
    return _ENV_REFERENCE.sub(
        lambda match: os.environ.get(match.group(1) or match.group(2), ""), value
    )


def _canonical_model_type(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return _MODEL_TYPE_NAMES.get(value.casefold())


@dataclass
class ModelRef:
    provider: str = ""
    model: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    extra: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict)
    override: Mapping[str, Any] | None = None
    truncate_prompt_tokens: int = 0
    max_concurrency: int = 0
    model_type: str = ""
    app_id: str = field(default="", repr=False)
    app_secret: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class ModelCost:
    """Catalog price per million tokens, matching Go's ``models.ModelCost``."""

    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0
    currency: str = ""


@dataclass
class ResolvedChatModel:
    provider: str
    protocol: API
    base_url: str
    model: str
    cataloged: bool
    reasoning: bool
    thinking_levels: ThinkingLevelMap
    endpoint: Endpoint
    input: tuple[str, ...] = ()
    context_window: int = 0
    max_output_tokens: int = 0
    cost: ModelCost | None = None
    thinking_format: str = ""
    max_tokens_field: str = ""
    max_concurrency: int = 0
    settings: AnthropicMessagesSettings | None = None
    request_settings: RequestSettings | None = None
    message_settings: MessageSettings | None = None
    response_settings: ResponseSettings | None = None
    thinking_settings: ThinkingSettings | None = None
    responses_settings: OpenAIResponsesSettings | None = None
    google_settings: GoogleGenerativeAISettings | None = None

    def create_protocol_client(self):
        """Create the catalog-selected wire client without model decorators.

        Composition roots such as VLM wrap a chat protocol at a higher layer
        and must avoid installing the chat observability decorators twice.
        """
        client = None
        if self.protocol == API.ANTHROPIC_MESSAGES:
            client = create_chat_client(
                self.protocol, self.endpoint, settings=self.settings
            )
        elif self.protocol == API.OPENAI_COMPLETIONS:
            client = create_chat_client(
                self.protocol,
                self.endpoint,
                request_settings=self.request_settings,
                message_settings=self.message_settings,
                response_settings=self.response_settings,
                thinking_settings=self.thinking_settings,
                thinking_levels=self.thinking_levels,
                reasoning=self.reasoning,
            )
        elif self.protocol == API.OPENAI_RESPONSES:
            client = create_chat_client(
                self.protocol,
                self.endpoint,
                settings=self.responses_settings,
                thinking_levels=self.thinking_levels,
                reasoning=self.reasoning,
            )
        elif self.protocol == API.GOOGLE_GENERATIVE_AI:
            client = create_chat_client(
                self.protocol,
                self.endpoint,
                settings=self.google_settings,
                thinking_levels=self.thinking_levels,
                reasoning=self.reasoning,
            )
        else:
            client = create_chat_client(self.protocol, self.endpoint)
        return client

    def create_client(self):
        return decorate_chat_client(
            self.create_protocol_client(), self.max_concurrency
        )


@dataclass
class ResolvedEmbeddingModel:
    """Resolved embedding protocol facts and authenticated endpoint."""

    provider: str
    protocol: EmbeddingAPI
    base_url: str
    remote_model: str
    cataloged: bool
    accepts_images: bool
    endpoint: Endpoint
    settings: EmbeddingsSettings


@dataclass
class ResolvedRerankModel:
    """Resolved rerank protocol facts and authenticated endpoint."""

    provider: str
    protocol: str
    base_url: str
    remote_model: str
    cataloged: bool
    accepts_images: bool
    endpoint: Endpoint
    settings: RerankSettings


@dataclass
class ResolvedTranscriptionModel:
    """Resolved transcription protocol facts and authenticated endpoint."""

    provider: str
    protocol: TranscriptionAPI
    base_url: str
    remote_model: str
    cataloged: bool
    endpoint: Endpoint
    settings: TranscriptionsSettings


@dataclass(frozen=True)
class ModelRuntimeSnapshot:
    """Owned current and built-in catalog generations for rollback."""

    current: dict[str, list[dict[str, Any]]]
    baseline: dict[str, list[dict[str, Any]]]
    current_base_urls: dict[str, dict[str, str]]
    baseline_base_urls: dict[str, dict[str, str]]
    current_options: dict[str, dict[str, Any]] = field(repr=False)
    baseline_options: dict[str, dict[str, Any]] = field(repr=False)


@dataclass(frozen=True)
class _EndpointConnection:
    api_key: str = field(repr=False)
    headers: dict[str, str] = field(repr=False)
    deployment_secret_origin: str
    deployment_auth: bool
    deployment_header_keys: set[str]


def _resolved_model_cost(value: Any) -> ModelCost | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("catalog: model cost must be an object")
    allowed = {"input", "output", "cache_read", "cache_write", "currency"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"catalog: unknown model cost fields: {', '.join(sorted(unknown))}")
    numbers = {key: value.get(key, 0.0) for key in allowed - {"currency"}}
    if any(
        isinstance(number, bool)
        or not isinstance(number, (int, float))
        or number < 0
        for number in numbers.values()
    ):
        raise ValueError("catalog: model cost values must be non-negative numbers")
    currency = value.get("currency", "")
    if not isinstance(currency, str):
        raise ValueError("catalog: model cost currency must be a string")
    return ModelCost(
        input=float(numbers["input"]),
        output=float(numbers["output"]),
        cache_read=float(numbers["cache_read"]),
        cache_write=float(numbers["cache_write"]),
        currency=currency,
    )


class ModelRuntime:
    """Per-runtime catalog view for protocol and connection resolution."""

    def __init__(self, catalog_path: str | Path | None = None) -> None:
        path = Path(catalog_path) if catalog_path is not None else _catalog_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"load model catalog {path}: {exc}") from exc
        if data.get("version") != 1 or not isinstance(data.get("providers"), dict):
            raise ValueError(f"unsupported generated model catalog format: {path}")
        self._baseline: dict[str, list[dict[str, Any]]] = copy.deepcopy(
            data["providers"]
        )
        self._providers: dict[str, list[dict[str, Any]]] = copy.deepcopy(
            self._baseline
        )
        self._baseline_base_urls: dict[str, dict[str, str]] = {}
        self._provider_base_urls: dict[str, dict[str, str]] = {}
        self._baseline_options: dict[str, dict[str, Any]] = {}
        self._provider_options: dict[str, dict[str, Any]] = {}

    def models(self, provider: str) -> list[dict[str, Any]]:
        """Return owned catalog entries for one provider, including hidden rules."""
        provider_id = provider.strip().lower()
        return copy.deepcopy(self._providers.get(provider_id, []))

    def models_by_type(
        self, provider: str, model_type: str
    ) -> list[dict[str, Any]]:
        """Return visible catalog entries for a capability, matching Go Catalog."""
        requested = model_type.strip().casefold()
        if requested in ("knowledgeqa", "vllm"):
            entry_type = "knowledgeqa"
        elif requested in ("embedding", "rerank", "asr"):
            entry_type = requested
        else:
            return []

        visible: list[dict[str, Any]] = []
        for entry in self._providers.get(provider.strip().lower(), []):
            if entry.get("deprecated") is True or not entry.get("id"):
                continue
            raw_type = entry.get("type") or "KnowledgeQA"
            if not isinstance(raw_type, str) or raw_type.casefold() != entry_type:
                continue
            if requested == "vllm":
                modalities = entry.get("input") or []
                if not isinstance(modalities, list) or "image" not in modalities:
                    continue
            visible.append(copy.deepcopy(entry))
        return visible

    def snapshot_current(self) -> ModelRuntimeSnapshot:
        """Capture independent current and built-in catalog generations."""
        return ModelRuntimeSnapshot(
            current=copy.deepcopy(self._providers),
            baseline=copy.deepcopy(self._baseline),
            current_base_urls=copy.deepcopy(self._provider_base_urls),
            baseline_base_urls=copy.deepcopy(self._baseline_base_urls),
            current_options=copy.deepcopy(self._provider_options),
            baseline_options=copy.deepcopy(self._baseline_options),
        )

    def restore_snapshot(self, snapshot: ModelRuntimeSnapshot) -> None:
        """Restore an owned copy of a previously captured runtime state."""
        if not isinstance(snapshot, ModelRuntimeSnapshot):
            raise TypeError("snapshot must be a ModelRuntimeSnapshot")
        self._providers = copy.deepcopy(snapshot.current)
        self._baseline = copy.deepcopy(snapshot.baseline)
        self._provider_base_urls = copy.deepcopy(snapshot.current_base_urls)
        self._baseline_base_urls = copy.deepcopy(snapshot.baseline_base_urls)
        self._provider_options = copy.deepcopy(snapshot.current_options)
        self._baseline_options = copy.deepcopy(snapshot.baseline_options)

    def apply_overlay(self, data: str | bytes | Mapping[str, Any]) -> None:
        """Atomically replace the current catalog using a Go-compatible model overlay.

        Python owns model catalogs, endpoint URLs, deployment credentials,
        overlay auth styles and model-row endpoint construction. Provider
        presentation metadata and custom signers remain in later units.
        """
        overlay = self._decode_overlay(data)
        candidate = copy.deepcopy(self._baseline)
        candidate_base_urls = copy.deepcopy(self._baseline_base_urls)
        candidate_options = copy.deepcopy(self._baseline_options)
        for raw_provider_id, provider_overlay in overlay["providers"].items():
            provider_id = str(raw_provider_id).strip().lower()
            if not provider_id:
                raise ValueError("provider id is empty")
            if not isinstance(provider_overlay, dict):
                raise ValueError(f"provider {provider_id}: expected an object")
            unknown = set(provider_overlay) - {
                "base_url", "base_urls", "api_key", "headers", "models",
                "model_overrides", "auth", "requires_auth",
            }
            if unknown:
                raise ValueError(
                    f"provider {provider_id}: unsupported provider fields: "
                    f"{', '.join(sorted(unknown))}"
                )
            base_urls = candidate_base_urls.setdefault(provider_id, {})
            base_url = provider_overlay.get("base_url", "")
            if not isinstance(base_url, str):
                raise ValueError(f"provider {provider_id}: base_url must be a string")
            if base_url:
                base_urls["KnowledgeQA"] = _interpolate_env(base_url)
            type_urls = provider_overlay.get("base_urls", {})
            if not isinstance(type_urls, dict):
                raise ValueError(f"provider {provider_id}: base_urls must be an object")
            for model_type, url in type_urls.items():
                canonical_type = _canonical_model_type(model_type)
                if canonical_type is None:
                    raise ValueError(
                        f"provider {provider_id}: unknown model type {model_type!r} in base_urls"
                    )
                if not isinstance(url, str):
                    raise ValueError(
                        f"provider {provider_id}: base_urls.{model_type} must be a string"
                    )
                base_urls[canonical_type] = _interpolate_env(url)
            options = candidate_options.setdefault(provider_id, {})
            api_key = provider_overlay.get("api_key", "")
            if not isinstance(api_key, str):
                raise ValueError(f"provider {provider_id}: api_key must be a string")
            if api_key:
                options["api_key"] = _interpolate_env(api_key)
            headers = provider_overlay.get("headers", {})
            if not isinstance(headers, dict):
                raise ValueError(f"provider {provider_id}: headers must be an object")
            if headers:
                if any(not isinstance(key, str) or not isinstance(value, str)
                       for key, value in headers.items()):
                    raise ValueError(
                        f"provider {provider_id}: header names and values must be strings"
                    )
                options["headers"] = {
                    key: _interpolate_env(value) for key, value in headers.items()
                }
            auth_style = provider_overlay.get("auth", "")
            if auth_style is None:
                auth_style = ""
            if not isinstance(auth_style, str):
                raise ValueError(f"provider {provider_id}: auth must be a string")
            if auth_style:
                if auth_style not in {
                    "bearer", "api-key", "x-api-key", "x-goog-api-key", "none", "signed"
                }:
                    raise ValueError(
                        f"provider {provider_id}: unknown auth style {auth_style!r}"
                    )
                options["auth"] = auth_style
            if "requires_auth" in provider_overlay:
                requires_auth = provider_overlay["requires_auth"]
                if requires_auth is not None and not isinstance(requires_auth, bool):
                    raise ValueError(
                        f"provider {provider_id}: requires_auth must be a boolean"
                    )
                if requires_auth is not None:
                    options["requires_auth"] = requires_auth
            entries = candidate.setdefault(provider_id, [])
            models = provider_overlay.get("models", [])
            if not isinstance(models, list):
                raise ValueError(f"provider {provider_id}: models must be an array")
            for raw_model in models:
                self._upsert_overlay_model(entries, raw_model)
            overrides = provider_overlay.get("model_overrides", {})
            if not isinstance(overrides, dict):
                raise ValueError(
                    f"provider {provider_id}: model_overrides must be an object"
                )
            for model_id, patch in overrides.items():
                self._patch_overlay_model(entries, str(model_id), patch)
        self._providers = candidate
        self._provider_base_urls = candidate_base_urls
        self._provider_options = candidate_options

    def reload_overlay(self, data: str | bytes | Mapping[str, Any]) -> None:
        """Validate and publish a replacement overlay from the built-in baseline."""
        self.apply_overlay(data)

    def load_overlay(self, config_dir: str | Path) -> None:
        """Load MODELS_CONFIG or config/models.json; a missing file is a no-op."""
        configured_path = os.environ.get("MODELS_CONFIG", "")
        path = Path(configured_path) if configured_path else Path(config_dir) / "models.json"
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"read {path}: {exc}") from exc
        self.apply_overlay(data)

    @staticmethod
    def _decode_overlay(data: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
        try:
            overlay = json.loads(data) if isinstance(data, (str, bytes)) else data
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"parse models overlay: {exc}") from exc
        if not isinstance(overlay, dict):
            raise ValueError("parse models overlay: expected an object")
        unknown = set(overlay) - {"providers"}
        if unknown:
            raise ValueError(
                f"parse models overlay: unknown fields: {', '.join(sorted(unknown))}"
            )
        providers = overlay.get("providers", {})
        if not isinstance(providers, dict):
            raise ValueError("parse models overlay: providers must be an object")
        return {"providers": providers}

    def _configured_base_url(self, provider: str, model_type: str) -> str | None:
        """Return an overlay URL, falling back to its chat URL like Go GetDefaultURL."""
        urls = self._provider_base_urls.get(provider, {})
        if model_type in urls:
            return urls[model_type]
        return urls.get("KnowledgeQA")

    def _default_provider_url(self, provider: str, model_type: str) -> str:
        configured = self._configured_base_url(provider, model_type)
        if configured is not None:
            return configured
        if model_type == "Embedding":
            return _EMBEDDING_DEFAULT_BASE_URLS.get(provider, "")
        if model_type == "Rerank":
            return _RERANK_DEFAULT_BASE_URLS.get(provider, "")
        if model_type == "ASR":
            return _TRANSCRIPTION_DEFAULT_BASE_URLS.get(provider, "")
        return _CHAT_DEFAULT_BASE_URLS.get(provider, "")

    def default_base_url(self, provider: str, model_type: str) -> str:
        """Resolve the overlay-aware provider URL for a model capability."""
        return self._default_provider_url(provider.strip().lower(), model_type)

    def _endpoint_connection(
        self,
        provider: str,
        model_type: str,
        base_url: str,
        api_key: str,
        row_headers: Mapping[str, str],
        *,
        protocol_headers: Mapping[str, str] | None = None,
    ) -> _EndpointConnection:
        options = self._provider_options.get(provider, {})
        default_url = self._default_provider_url(provider, model_type)
        same_origin = bool(default_url) and same_url_origin(base_url, default_url)
        configured_key = options.get("api_key", "")
        use_deployment_key = not api_key and bool(configured_key) and same_origin
        effective_key = api_key or (configured_key if use_deployment_key else "")

        overlay_headers = options.get("headers", {})
        headers = dict(protocol_headers or {}) if not overlay_headers else {}
        included_overlay_headers = overlay_headers if same_origin else {}
        headers.update(included_overlay_headers)
        deployment_header_keys = set(included_overlay_headers)
        for key, value in row_headers.items():
            headers[key] = value
            deployment_header_keys.discard(key)

        secret_origin = (
            default_url
            if use_deployment_key or deployment_header_keys
            else ""
        )
        return _EndpointConnection(
            api_key=effective_key,
            headers=headers,
            deployment_secret_origin=secret_origin,
            deployment_auth=use_deployment_key,
            deployment_header_keys=deployment_header_keys,
        )

    def _requires_api_key(self, provider: str, default: bool) -> bool:
        options = self._provider_options.get(provider, {})
        if options.get("auth") == "signed":
            return False
        return options.get("requires_auth", default)

    def _validate_overlay_auth(
        self,
        provider: str,
        model_type: str,
        ref: ModelRef,
        connection: _EndpointConnection,
        protocol: API | None = None,
    ) -> None:
        options = self._provider_options.get(provider, {})
        style = options.get("auth")
        if provider == "gemini" and protocol == API.OPENAI_COMPLETIONS:
            style = "bearer"
        label = "provider" if model_type in ("KnowledgeQA", "VLLM") else model_type.lower()
        if style == "signed":
            if not ref.app_id:
                raise ValueError(f"{provider} {label}: AppID is required")
            if not ref.app_secret:
                raise ValueError(f"{provider} {label}: AppSecret is required")
        elif options.get("requires_auth") is True and not connection.api_key.strip():
            raise ValueError(f"API key is required for {provider}")

    def _apply_auth_style(
        self, provider: str, protocol: API | None, default_auth, api_key: str
    ):
        """Apply overlay AuthStyle after provider protocol-specific defaults."""
        style = self._provider_options.get(provider, {}).get("auth")
        # Gemini's Go definition has AuthByAPI entries, which take precedence
        # over vendor-wide Auth for its OpenAI facade, even when an overlay
        # changes Auth. Other protocols use the overlaid vendor-wide style.
        if not style or (provider == "gemini" and protocol == API.OPENAI_COMPLETIONS):
            return default_auth
        if style == "bearer":
            return bearer_auth(api_key)
        if style == "api-key":
            return header_auth("api-key", api_key)
        if style == "x-api-key":
            return header_auth("x-api-key", api_key)
        if style == "x-goog-api-key":
            return header_auth("x-goog-api-key", api_key)
        return no_auth()

    @classmethod
    def _upsert_overlay_model(
        cls, entries: list[dict[str, Any]], raw_model: Any
    ) -> None:
        allowed = {
            "id", "name", "type", "api", "aliases", "match", "reasoning",
            "input", "context_window", "max_output_tokens", "cost",
            "thinking_levels", "compat", "alternate_compat", "dimension",
            "deprecated", "source",
        }
        if not isinstance(raw_model, dict):
            raise ValueError("model entry must be an object")
        unknown = set(raw_model) - allowed
        if unknown:
            raise ValueError(f"model entry: unknown fields: {', '.join(sorted(unknown))}")
        model_id = raw_model.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model without id")
        model_type = raw_model.get("type", "")
        matches = [
            item for item in entries
            if str(item.get("id", "")).casefold() == model_id.casefold()
        ]
        if not model_type and len(matches) > 1:
            raise ValueError(f"model {model_id} matches multiple types; specify type")
        for index, entry in enumerate(entries):
            if str(entry.get("id", "")).casefold() != model_id.casefold():
                continue
            if model_type and str(entry.get("type", "KnowledgeQA")).casefold() != str(model_type).casefold():
                continue
            merged = copy.deepcopy(entry)
            merged.update(copy.deepcopy(raw_model))
            entries[index] = merged
            return
        entries.append(copy.deepcopy(raw_model))

    @classmethod
    def _patch_overlay_model(
        cls, entries: list[dict[str, Any]], model_id: str, patch: Any
    ) -> None:
        if not isinstance(patch, dict):
            raise ValueError(f"model_overrides {model_id}: expected an object")
        allowed = {
            "name", "api", "reasoning", "input", "context_window",
            "max_output_tokens", "cost", "thinking_levels", "compat",
            "aliases", "deprecated",
        }
        unknown = set(patch) - allowed
        if unknown:
            raise ValueError(
                f"model_overrides {model_id}: unknown fields: {', '.join(sorted(unknown))}"
            )
        matches = [
            (index, entry) for index, entry in enumerate(entries)
            if str(entry.get("id", "")).casefold() == model_id.casefold()
        ]
        if len(matches) > 1:
            raise ValueError(
                f"model_overrides {model_id} matches multiple types; "
                "use models with an explicit type"
            )
        if matches:
            index, existing = matches[0]
            updated = copy.deepcopy(existing)
        else:
            index, updated = len(entries), {"id": model_id}
        for key, value in patch.items():
            if key in {"name", "api"} and not value:
                continue
            if key in {"input", "thinking_levels", "aliases"} and not value:
                continue
            if key in {"context_window", "max_output_tokens"} and value <= 0:
                continue
            if key == "compat" and isinstance(value, dict):
                updated[key] = {**updated.get(key, {}), **copy.deepcopy(value)}
            elif key == "thinking_levels" and isinstance(value, dict):
                updated[key] = {**updated.get(key, {}), **copy.deepcopy(value)}
            elif key == "aliases" and isinstance(value, list):
                updated[key] = [*updated.get(key, []), *copy.deepcopy(value)]
            else:
                updated[key] = copy.deepcopy(value)
        if index == len(entries):
            entries.append(updated)
        else:
            entries[index] = updated

    def resolve(self, ref: ModelRef) -> ResolvedChatModel:
        requested_provider = ref.provider.strip().lower()
        base_url = ref.base_url.strip().rstrip("/")
        if not requested_provider:
            requested_provider = self._detect_provider(base_url)
        if requested_provider not in _PYTHON_CHAT_PROVIDERS and requested_provider in self._providers:
            raise UnsupportedPythonProvider(requested_provider)
        provider = requested_provider if requested_provider in _PYTHON_CHAT_PROVIDERS else "generic"
        model_type = _canonical_model_type(ref.model_type) or "KnowledgeQA"
        configured_base_url = self._configured_base_url(provider, model_type)
        if not base_url and configured_base_url is not None:
            base_url = configured_base_url
        if not base_url and configured_base_url is None:
            if provider == "anthropic":
                base_url = ANTHROPIC_BASE_URL
            elif provider == "openai":
                base_url = OPENAI_BASE_URL
            elif provider == "azure_openai":
                base_url = AZURE_OPENAI_BASE_URL
            elif provider == "gemini":
                base_url = GEMINI_BASE_URL
            elif provider == "deepseek":
                base_url = DEEPSEEK_BASE_URL
            elif provider == "aliyun":
                base_url = ALIYUN_BASE_URL
            elif provider == "hunyuan":
                base_url = HUNYUAN_BASE_URL
            elif provider == "moonshot":
                base_url = MOONSHOT_BASE_URL
            elif provider == "lkeap":
                base_url = LKEAP_BASE_URL
            elif provider == "longcat":
                base_url = LONGCAT_BASE_URL
            elif provider == "minimax":
                base_url = MINIMAX_BASE_URL
            elif provider == "nvidia":
                base_url = NVIDIA_BASE_URL
            elif provider == "qianfan":
                base_url = QIANFAN_BASE_URL
            elif provider == "qiniu":
                base_url = QINIU_BASE_URL
            elif provider == "zhipu":
                base_url = ZHIPU_BASE_URL
            elif provider == "modelscope":
                base_url = MODELSCOPE_BASE_URL
            elif provider == "siliconflow":
                base_url = SILICONFLOW_BASE_URL
            elif provider == "openrouter":
                base_url = OPENROUTER_BASE_URL
            elif provider == "novita":
                base_url = NOVITA_BASE_URL
            elif provider == "requesty":
                base_url = REQUESTY_BASE_URL
            elif provider == "runcrate":
                base_url = RUNCRATE_BASE_URL
            elif provider == "mimo":
                base_url = MIMO_BASE_URL
            elif provider == "volcengine":
                base_url = VOLCENGINE_BASE_URL
            elif provider == "litellm":
                raise ValueError("base URL is required for LiteLLM provider")
            elif provider == "weknoracloud":
                base_url = WEKNORA_CLOUD_BASE_URL
            elif provider == "gpustack":
                raise ValueError("base URL is required for GPUStack provider")
            else:
                raise ValueError("base URL is required for generic provider")

        spec = self._find_model(provider, ref.model)
        cataloged = spec is not None
        if spec is None:
            spec = {"id": ref.model}
        catalog_api = API(
            spec.get("api")
            or (
                API.ANTHROPIC_MESSAGES
                if provider == "anthropic"
                else API.GOOGLE_GENERATIVE_AI
                if provider == "gemini"
                else API.OPENAI_COMPLETIONS
            )
        )
        override = ref.override or {}
        if "api" in override and override["api"]:
            spec = {**spec, "api": override["api"]}
        resolved_protocol = API(spec.get("api") or catalog_api)

        forced_api = ref.extra.get("api", "").strip()
        if forced_api:
            resolved_protocol = API(forced_api)
        elif not override.get("api"):
            resolved_protocol = _infer_api_from_url(base_url, resolved_protocol)
            if provider == "openai" and _is_first_party_openai_url(base_url):
                resolved_protocol = API.OPENAI_RESPONSES
        if not resolved_protocol.known():
            raise ValueError(
                f"catalog: unknown api {resolved_protocol!s} for provider {provider}"
            )

        model = ref.extra.get("remote_model_name", "").strip() or ref.model
        levels: dict[str, str | None] = {}
        if provider == "anthropic":
            levels.update(_ANTHROPIC_VENDOR_LEVELS)
        elif provider == "deepseek":
            levels.update({
                "minimal": "low",
                "low": "low",
                "medium": "high",
                "high": "high",
                "xhigh": "max",
                "max": "max",
            })
        elif provider == "requesty":
            levels.update({
                "off": "none",
                "minimal": "min",
                "xhigh": "xhigh",
                "max": "max",
            })
        elif provider == "runcrate":
            levels.update({"off": "none", "xhigh": "xhigh", "max": "max"})
        elif provider == "openrouter":
            levels.update({"xhigh": "xhigh", "max": "max"})
        elif provider == "volcengine":
            levels.update({
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
                "max": "max",
            })
        elif provider == "litellm":
            levels.update({
                "off": "none",
                "xhigh": "xhigh",
                "max": "max",
            })
        elif provider == "zhipu":
            levels.update({
                "off": "none",
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
                "max": "max",
            })
        levels.update(spec.get("thinking_levels") or {})
        levels.update(override.get("thinking_levels") or {})
        reasoning = bool(spec.get("reasoning", False))
        if override.get("reasoning") is not None:
            reasoning = bool(override["reasoning"])
        settings = None
        request_settings = None
        message_settings = None
        response_settings = None
        thinking_settings = None
        responses_settings = None
        google_settings = None
        if resolved_protocol == API.ANTHROPIC_MESSAGES:
            settings = AnthropicMessagesSettings(
                thinking_levels=ThinkingLevelMap(levels)
            )
            model_compat = _compat_for_protocol(spec, catalog_api, resolved_protocol)
            _apply_anthropic_compat(settings, model_compat)
            _apply_anthropic_compat(settings, override.get("compat") or {})
        elif resolved_protocol == API.OPENAI_COMPLETIONS:
            request_settings, message_settings, response_settings, thinking_settings = (
                _default_openai_settings(provider)
            )
            model_compat = _compat_for_protocol(spec, catalog_api, resolved_protocol)
            _apply_openai_compat(
                request_settings,
                message_settings,
                response_settings,
                thinking_settings,
                model_compat,
            )
            if not override.get("api") or API(override["api"]) == resolved_protocol:
                _apply_openai_compat(
                    request_settings,
                    message_settings,
                    response_settings,
                    thinking_settings,
                    override.get("compat") or {},
                )
            legacy_applied = _apply_legacy_thinking_control(
                thinking_settings, ref.extra.get("thinking_control", "")
            )
            if cataloged and not reasoning and not legacy_applied:
                thinking_settings.format = "none"
                thinking_settings.supports_reasoning_effort = False
                thinking_settings.thinking_budget_field = ""
                levels = {level: None for level in _ALL_REASONING_LEVELS}
        elif resolved_protocol == API.OPENAI_RESPONSES:
            responses_settings = OpenAIResponsesSettings()
            model_compat = _compat_for_protocol(spec, catalog_api, resolved_protocol)
            _apply_openai_responses_compat(responses_settings, model_compat)
            if not override.get("api") or API(override["api"]) == resolved_protocol:
                _apply_openai_responses_compat(
                    responses_settings, override.get("compat") or {}
                )
        elif resolved_protocol == API.GOOGLE_GENERATIVE_AI:
            google_settings = GoogleGenerativeAISettings()
            model_compat = _compat_for_protocol(spec, catalog_api, resolved_protocol)
            _apply_google_compat(google_settings, model_compat)
            if not override.get("api") or API(override["api"]) == resolved_protocol:
                _apply_google_compat(google_settings, override.get("compat") or {})
            if cataloged and not reasoning:
                google_settings.thinking_mode = "none"
                levels = {level: None for level in _ALL_REASONING_LEVELS}

        connection = self._endpoint_connection(
            provider, model_type, base_url, ref.api_key, ref.custom_headers
        )
        self._validate_overlay_auth(
            provider, model_type, ref, connection, resolved_protocol
        )
        if provider == "weknoracloud":
            if not ref.app_id:
                raise ValueError("weknoracloud provider: AppID is required")
            if not ref.app_secret:
                raise ValueError("weknoracloud provider: AppSecret is required")
        auth = None
        if provider == "azure_openai":
            if connection.api_key:
                auth = header_auth("api-key", connection.api_key)
        elif provider == "anthropic":
            if (
                self._requires_api_key(provider, True)
                and not connection.api_key.strip()
                and resolved_protocol == API.ANTHROPIC_MESSAGES
            ):
                raise ValueError("Anthropic provider: API key is required")
            if connection.api_key:
                auth = header_auth("x-api-key", connection.api_key)
        elif provider == "deepseek":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("DeepSeek provider: API key is required")
            auth = bearer_auth(connection.api_key)
        elif provider == "aliyun":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Alibaba Cloud DashScope")
            auth = bearer_auth(connection.api_key)
        elif provider == "hunyuan":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Tencent Hunyuan")
            auth = bearer_auth(connection.api_key)
        elif provider == "moonshot":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Moonshot AI")
            auth = bearer_auth(connection.api_key)
        elif provider == "lkeap":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Tencent Cloud LKEAP")
            auth = bearer_auth(connection.api_key)
        elif provider == "longcat":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for LongCat AI")
            auth = bearer_auth(connection.api_key)
        elif provider == "minimax":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for MiniMax")
            auth = bearer_auth(connection.api_key)
        elif provider == "nvidia":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for NVIDIA")
            auth = bearer_auth(connection.api_key)
        elif provider == "qianfan":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Baidu Qianfan")
            auth = bearer_auth(connection.api_key)
        elif provider == "qiniu":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Qiniu Cloud")
            auth = bearer_auth(connection.api_key)
        elif provider == "zhipu":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for Zhipu BigModel")
            auth = bearer_auth(connection.api_key)
        elif provider == "modelscope":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for ModelScope")
            auth = bearer_auth(connection.api_key)
        elif provider == "siliconflow":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for SiliconFlow")
            auth = bearer_auth(connection.api_key)
        elif provider == "volcengine":
            if not connection.api_key.strip():
                raise ValueError("API key is required for Volcengine Ark")
            auth = bearer_auth(connection.api_key)
        elif provider == "mimo":
            if not connection.api_key.strip():
                raise ValueError("API key is required for Xiaomi MiMo")
            auth = bearer_auth(connection.api_key)
        elif provider == "litellm":
            if not connection.api_key.strip():
                raise ValueError("API key is required for LiteLLM")
            auth = bearer_auth(connection.api_key)
        elif provider == "gpustack":
            if not connection.api_key.strip():
                raise ValueError("API key is required for GPUStack provider")
            auth = bearer_auth(connection.api_key)
        elif provider == "runcrate":
            if self._requires_api_key(provider, True) and not connection.api_key.strip():
                raise ValueError("API key is required for runcrate")
            auth = bearer_auth(connection.api_key)
        elif connection.api_key:
            auth = (
                header_auth("x-goog-api-key", connection.api_key)
                if provider == "gemini" and resolved_protocol == API.GOOGLE_GENERATIVE_AI
                else bearer_auth(connection.api_key)
            )
        auth = self._apply_auth_style(
            provider, resolved_protocol, auth, connection.api_key
        )
        if provider == "weknoracloud":
            auth = WeKnoraCloudSigner(ref.app_id, ref.app_secret)
        endpoint_url = ""
        endpoint_query: dict[str, str] = {}
        if provider == "weknoracloud":
            endpoint_url = base_url.rstrip("/") + "/api/v1/chat/completions"
        elif provider == "azure_openai":
            path = (
                "/responses"
                if resolved_protocol == API.OPENAI_RESPONSES
                else "/chat/completions"
            )
            root = base_url.rstrip("/")
            api_version = ref.extra.get("api_version", "").strip()
            if api_version:
                deployment = quote(model, safe="")
                endpoint_url = (
                    f"{root}/openai/deployments/{deployment}{path}"
                )
                endpoint_query["api-version"] = api_version
            elif root.endswith("/openai/v1"):
                endpoint_url = root + path
            else:
                endpoint_url = root + "/openai/v1" + path

        endpoint = Endpoint(
            base_url=base_url,
            url=endpoint_url,
            query=endpoint_query,
            model=model,
            model_id=ref.model_id,
            auth=auth,
            headers=connection.headers,
            deployment_secret_origin=connection.deployment_secret_origin,
            deployment_auth=connection.deployment_auth,
            deployment_header_keys=connection.deployment_header_keys,
        )
        return ResolvedChatModel(
            provider=provider,
            protocol=resolved_protocol,
            base_url=base_url,
            model=model,
            cataloged=cataloged,
            reasoning=reasoning,
            thinking_levels=ThinkingLevelMap(levels),
            endpoint=endpoint,
            input=tuple(spec.get("input") or ()),
            context_window=int(spec.get("context_window") or 0),
            max_output_tokens=int(spec.get("max_output_tokens") or 0),
            cost=_resolved_model_cost(spec.get("cost")),
            thinking_format=self._resolved_thinking_format(
                resolved_protocol,
                thinking_settings,
                settings,
                responses_settings,
                google_settings,
            ),
            max_tokens_field=self._resolved_max_tokens_field(
                resolved_protocol, request_settings, responses_settings
            ),
            max_concurrency=ref.max_concurrency,
            settings=settings,
            request_settings=request_settings,
            message_settings=message_settings,
            response_settings=response_settings,
            thinking_settings=thinking_settings,
            responses_settings=responses_settings,
            google_settings=google_settings,
        )


    @staticmethod
    def _resolved_thinking_format(
        protocol: API,
        thinking: ThinkingSettings | None,
        anthropic: AnthropicMessagesSettings | None,
        responses: OpenAIResponsesSettings | None,
        google: GoogleGenerativeAISettings | None,
    ) -> str:
        if protocol == API.OPENAI_COMPLETIONS:
            return thinking.format if thinking is not None else ""
        if protocol == API.OPENAI_RESPONSES:
            return "reasoning.effort"
        if protocol == API.ANTHROPIC_MESSAGES:
            mode = anthropic.thinking_mode if anthropic is not None else ""
            return f"thinking.{mode}" if mode else ""
        if protocol == API.GOOGLE_GENERATIVE_AI:
            mode = google.thinking_mode if google is not None else ""
            return f"thinkingConfig.{mode}" if mode else ""
        if protocol == API.OLLAMA:
            return "think"
        return ""

    @staticmethod
    def _resolved_max_tokens_field(
        protocol: API,
        request: RequestSettings | None,
        responses: OpenAIResponsesSettings | None,
    ) -> str:
        if protocol == API.OPENAI_COMPLETIONS:
            return request.max_tokens_field if request is not None else ""
        if protocol == API.OPENAI_RESPONSES:
            return "max_output_tokens"
        if protocol == API.ANTHROPIC_MESSAGES:
            return "max_tokens"
        if protocol == API.GOOGLE_GENERATIVE_AI:
            return "maxOutputTokens"
        if protocol == API.OLLAMA:
            return "num_predict"
        return ""

    def resolve_embedding(self, ref: ModelRef) -> ResolvedEmbeddingModel:
        """Resolve OpenAI-shaped remote embedding models from the shared catalog.

        The catalog supplies model compat; vendor defaults mirror the Go
        provider definitions for OpenAI, Azure OpenAI, Alibaba Cloud,
        Volcengine, Gemini, Novita, Requesty, Runcrate, Hunyuan, Qianfan,
        Jina, NVIDIA, GPUStack, LiteLLM, WeKnora Cloud, Zhipu, SiliconFlow, and generic endpoints.
        Other known providers remain on the Go compatibility path until their
        provider contracts are migrated.
        """
        requested_provider = ref.provider.strip().lower()
        base_url = ref.base_url.strip().rstrip("/")
        if not requested_provider:
            requested_provider = self._detect_embedding_provider(base_url)
        if (
            requested_provider
            not in (
                "openai",
                "azure_openai",
                "openrouter",
                "novita",
                "requesty",
                "runcrate",
                "hunyuan",
                "qianfan",
                "jina",
                "nvidia",
                "gpustack",
                "weknoracloud",
                "litellm",
                "generic",
                "aliyun",
                "volcengine",
                "gemini",
                "zhipu",
                "siliconflow",
                "modelscope",
            )
            and requested_provider in self._providers
        ):
            raise UnsupportedPythonProvider(requested_provider)
        provider = (
            requested_provider
            if requested_provider
            in (
                "openai",
                "azure_openai",
                "openrouter",
                "novita",
                "requesty",
                "runcrate",
                "hunyuan",
                "qianfan",
                "jina",
                "nvidia",
                "gpustack",
                "weknoracloud",
                "litellm",
                "generic",
                "aliyun",
                "volcengine",
                "gemini",
                "zhipu",
                "siliconflow",
                "modelscope",
            )
            else "generic"
        )

        configured_base_url = self._configured_base_url(provider, "Embedding")
        if not base_url and configured_base_url is not None:
            base_url = configured_base_url
        if not base_url and configured_base_url is None:
            if provider == "openai":
                base_url = OPENAI_BASE_URL
            elif provider == "azure_openai":
                base_url = AZURE_OPENAI_BASE_URL
            elif provider == "openrouter":
                base_url = OPENROUTER_BASE_URL
            elif provider == "novita":
                base_url = NOVITA_BASE_URL
            elif provider == "requesty":
                base_url = REQUESTY_BASE_URL
            elif provider == "runcrate":
                base_url = RUNCRATE_BASE_URL
            elif provider == "hunyuan":
                base_url = HUNYUAN_BASE_URL
            elif provider == "qianfan":
                base_url = QIANFAN_BASE_URL
            elif provider == "jina":
                base_url = JINA_BASE_URL
            elif provider == "nvidia":
                base_url = NVIDIA_BASE_URL
            elif provider == "gpustack":
                raise ValueError("base URL is required for GPUStack provider")
            elif provider == "litellm":
                raise ValueError("base URL is required for LiteLLM provider")
            elif provider == "weknoracloud":
                base_url = WEKNORA_CLOUD_BASE_URL
            elif provider == "aliyun":
                base_url = ALIYUN_BASE_URL
            elif provider == "volcengine":
                base_url = VOLCENGINE_EMBEDDING_BASE_URL
            elif provider == "gemini":
                base_url = GEMINI_BASE_URL
            elif provider == "modelscope":
                base_url = MODELSCOPE_BASE_URL
            elif provider == "zhipu":
                base_url = ZHIPU_BASE_URL
            elif provider == "siliconflow":
                base_url = SILICONFLOW_BASE_URL
            else:
                raise ValueError("base URL is required for generic provider")

        spec = self._find_embedding_model(provider, ref.model)
        cataloged = spec is not None
        if spec is None:
            spec = {"id": ref.model, "type": "Embedding"}
        override = ref.override or {}
        if not isinstance(override, Mapping):
            raise ValueError("model override must be an object")
        if "input" in override and override["input"] is not None:
            if not isinstance(override["input"], list) or any(
                not isinstance(item, str) for item in override["input"]
            ):
                raise ValueError("model override input must be an array of strings")
            if override["input"]:
                spec = {**spec, "input": override["input"]}

        settings = EmbeddingsSettings.default()
        if provider in (
            "openai",
            "azure_openai",
            "openrouter",
            "requesty",
            "runcrate",
            "aliyun",
            "volcengine",
            "siliconflow",
        ):
            settings.send_encoding_format = True
            settings.dimensions_field = "dimensions"
            if provider == "openai":
                settings.max_batch_size = 2048
            elif provider == "volcengine":
                settings.max_batch_size = 1
            elif provider == "siliconflow":
                settings.max_batch_size = 32
        elif provider == "novita":
            settings.send_encoding_format = True
        elif provider == "hunyuan":
            settings.send_encoding_format = False
            settings.dimensions_field = ""
        elif provider == "qianfan":
            settings.send_encoding_format = True
            settings.max_batch_size = 16
        elif provider == "jina":
            settings.dimensions_field = "dimensions"
            settings.truncate_field = "truncate"
            settings.truncate_value = "true"
            settings.image_field = "image"
            settings.max_image_bytes = 5_000_000
        elif provider == "nvidia":
            settings.send_encoding_format = True
            settings.input_type_field = "input_type"
            settings.input_type_values = {"document": "passage", "query": "query"}
            settings.truncate_field = "truncate"
            settings.truncate_value = "END"
        elif provider == "gpustack":
            settings.send_encoding_format = True
            settings.dimensions_field = "dimensions"
            settings.accepts_truncate_prompt_tokens = True
        elif provider == "weknoracloud":
            settings.dimensions_field = "dimensions"
            settings.path = "/api/v1/embeddings"
        elif provider == "litellm":
            settings.send_encoding_format = True
            settings.dimensions_field = "dimensions"
        elif provider == "zhipu":
            settings.dimensions_field = "dimensions"
        elif provider == "modelscope":
            # ModelScope documents no optional embedding request parameters.
            pass
        else:
            settings.send_encoding_format = True
            settings.dimensions_field = "dimensions"
            settings.accepts_truncate_prompt_tokens = True
            settings.image_format = "messages"
            if provider == "gemini":
                settings.send_encoding_format = False
                settings.dimensions_field = "outputDimensionality"

        self._apply_embedding_compat(settings, spec.get("compat") or {})
        self._apply_embedding_compat(settings, override.get("compat") or {})
        if settings.path and (
            not settings.path.startswith("/")
            or settings.path.startswith("//")
            or any(character in settings.path for character in " \t\r\n")
        ):
            raise ValueError(
                f"embeddings compat: invalid path override {settings.path!r}: "
                "must start with a single '/'"
            )
        if settings.accepts_truncate_prompt_tokens:
            settings.truncate_prompt_tokens = ref.truncate_prompt_tokens
            if settings.truncate_prompt_tokens <= 0:
                settings.truncate_prompt_tokens = (
                    LEGACY_EMBEDDING_TRUNCATE_PROMPT_TOKENS
                )
        if settings.api:
            protocol = EmbeddingAPI(settings.api)
            if not protocol.known():
                raise ValueError(
                    f"catalog: unknown embedding api {protocol!s} on "
                    f"{provider}/{spec.get('id', ref.model)}"
                )
        else:
            protocol = (
                EmbeddingAPI.ARK
                if provider == "volcengine"
                else EmbeddingAPI.GOOGLE
                if provider == "gemini"
                else EmbeddingAPI.OPENAI
            )
        settings.api = protocol
        if settings.image_format not in ("", "object", "messages"):
            raise ValueError(
                f"catalog: unknown embedding image_format {settings.image_format!r} "
                f"on {provider}/{spec.get('id', ref.model)} "
                '(expected "object" or "messages")'
            )
        model_input = spec.get("input", [])
        if model_input is None:
            model_input = []
        if not isinstance(model_input, list) or any(
            not isinstance(item, str) for item in model_input
        ):
            raise ValueError("embedding model input must be an array of strings")
        accepts_images = "image" in model_input
        if (
            protocol == EmbeddingAPI.OPENAI
            and accepts_images
            and settings.image_format == ""
            and settings.image_field == ""
        ):
            settings.image_format = "messages"

        remote_model = ref.extra.get("remote_model_name", "").strip() or ref.model
        connection = self._endpoint_connection(
            provider, "Embedding", base_url, ref.api_key, ref.custom_headers
        )
        self._validate_overlay_auth(provider, "Embedding", ref, connection)
        if provider == "weknoracloud":
            if not ref.app_id:
                raise ValueError("weknoracloud embedding: AppID is required")
            if not ref.app_secret:
                raise ValueError("weknoracloud embedding: AppSecret is required")
        auth = None
        if (
            provider in (
                "zhipu",
                "siliconflow",
                "runcrate",
                "hunyuan",
                "qianfan",
                "jina",
                "nvidia",
                "gpustack",
                "litellm",
                "modelscope",
            )
            and self._requires_api_key(provider, True)
            and not connection.api_key.strip()
        ):
            display_name = {
                "zhipu": "Zhipu BigModel",
                "siliconflow": "SiliconFlow",
                "runcrate": "runcrate",
                "hunyuan": "Tencent Hunyuan",
                "qianfan": "Baidu Qianfan",
                "jina": "Jina AI",
                "nvidia": "NVIDIA",
                "gpustack": "GPUStack provider",
                "litellm": "LiteLLM",
                "modelscope": "ModelScope",
            }[provider]
            raise ValueError(f"API key is required for {display_name}")
        if connection.api_key:
            auth = (
                header_auth("x-goog-api-key", connection.api_key)
                if provider == "gemini"
                else header_auth("api-key", connection.api_key)
                if provider == "azure_openai"
                else bearer_auth(connection.api_key)
            )
        auth = self._apply_auth_style(provider, None, auth, connection.api_key)
        if provider == "weknoracloud":
            auth = WeKnoraCloudSigner(ref.app_id, ref.app_secret)
        endpoint_url = ""
        endpoint_query: dict[str, str] = {}
        if provider == "aliyun":
            root = base_url
            for marker in ("/compatible-mode", "/api/v1"):
                if marker in root:
                    root = root.split(marker, 1)[0]
            if protocol == EmbeddingAPI.DASHSCOPE:
                endpoint_url = (
                    root + "/api/v1/services/embeddings/multimodal-embedding/"
                    "multimodal-embedding"
                )
            else:
                endpoint_url = root + "/compatible-mode/v1/embeddings"
        elif provider == "volcengine":
            root = base_url.split("/api/", 1)[0]
            if protocol == EmbeddingAPI.OPENAI:
                endpoint_url = root + "/api/v3/embeddings"
            else:
                endpoint_url = root + "/api/v3/embeddings/multimodal"
        elif provider == "azure_openai":
            root = base_url.rstrip("/")
            api_version = ref.extra.get("api_version", "").strip()
            if api_version:
                endpoint_url = (
                    f"{root}/openai/deployments/{quote(remote_model, safe='')}/embeddings"
                )
                endpoint_query["api-version"] = api_version
            elif root.endswith("/openai/v1"):
                endpoint_url = root + "/embeddings"
            else:
                endpoint_url = root + "/openai/v1/embeddings"
        elif provider == "weknoracloud":
            endpoint_url = base_url.rstrip("/") + "/api/v1/embeddings"
        endpoint = Endpoint(
            base_url="" if endpoint_url else base_url,
            url=endpoint_url,
            query=endpoint_query,
            model=remote_model,
            model_id=ref.model_id,
            auth=auth,
            headers=connection.headers,
            deployment_secret_origin=connection.deployment_secret_origin,
            deployment_auth=connection.deployment_auth,
            deployment_header_keys=connection.deployment_header_keys,
        )
        return ResolvedEmbeddingModel(
            provider=provider,
            protocol=protocol,
            base_url=base_url,
            remote_model=remote_model,
            cataloged=cataloged,
            accepts_images=accepts_images,
            endpoint=endpoint,
            settings=settings,
        )

    def resolve_rerank(self, ref: ModelRef) -> ResolvedRerankModel:
        """Resolve rerank model protocols and endpoints from the shared catalog."""
        requested_provider = ref.provider.strip().lower()
        base_url = ref.base_url.strip().rstrip("/")
        if not requested_provider:
            host = base_url.lower()
            if "api.cohere.com" in host:
                requested_provider = "cohere"
            elif "api.jina.ai" in host:
                requested_provider = "jina"
            elif "openrouter.ai" in host:
                requested_provider = "openrouter"
            elif "novita.ai" in host:
                requested_provider = "novita"
            elif "qianfan.baidubce.com" in host or "baidubce.com" in host:
                requested_provider = "qianfan"
            elif "dashscope.aliyuncs.com" in host:
                requested_provider = "aliyun"
            elif "nvidia.com" in host:
                requested_provider = "nvidia"
            elif "volces.com" in host or "volcengine" in host:
                requested_provider = "volcengine"
            elif any(
                pattern in host
                for pattern in (
                    "lkeap.cloud.tencent.com",
                    "api.lkeap",
                    "lkeap.tencentcloudapi.com",
                )
            ):
                requested_provider = "lkeap"
            elif "api.pinecone.io" in host:
                requested_provider = "pinecone"
            elif "open.bigmodel.cn" in host or "zhipu" in host:
                requested_provider = "zhipu"
            elif "siliconflow.cn" in host:
                requested_provider = "siliconflow"
            elif "gpustack" in host:
                requested_provider = "gpustack"
            elif "weknora.weixin.qq.com" in host:
                requested_provider = "weknoracloud"
            elif "litellm" in host:
                requested_provider = "litellm"
            else:
                requested_provider = "generic"
        supported_providers = (
            "cohere",
            "jina",
            "openrouter",
            "novita",
            "qianfan",
            "generic",
            "aliyun",
            "nvidia",
            "huggingface_tei",
            "volcengine",
            "lkeap",
            "pinecone",
            "zhipu",
            "siliconflow",
            "gpustack",
            "weknoracloud",
            "litellm",
        )
        if (
            requested_provider not in supported_providers
            and requested_provider in self._providers
        ):
            raise UnsupportedPythonProvider(requested_provider)
        provider = (
            requested_provider
            if requested_provider in supported_providers
            else "generic"
        )
        configured_base_url = self._configured_base_url(provider, "Rerank")
        if not base_url and configured_base_url is not None:
            base_url = configured_base_url
        if not base_url and configured_base_url is None:
            if provider == "cohere":
                base_url = COHERE_BASE_URL
            elif provider == "jina":
                base_url = JINA_BASE_URL
            elif provider == "openrouter":
                base_url = OPENROUTER_BASE_URL
            elif provider == "novita":
                base_url = NOVITA_BASE_URL
            elif provider == "qianfan":
                base_url = QIANFAN_BASE_URL
            elif provider == "aliyun":
                base_url = ALIYUN_RERANK_BASE_URL
            elif provider == "nvidia":
                base_url = NVIDIA_RERANK_BASE_URL
            elif provider == "huggingface_tei":
                raise ValueError("base URL is required for huggingface_tei provider")
            elif provider == "volcengine":
                base_url = VOLCENGINE_RERANK_BASE_URL
            elif provider == "lkeap":
                base_url = LKEAP_RERANK_BASE_URL
            elif provider == "pinecone":
                base_url = PINECONE_RERANK_BASE_URL
            elif provider == "zhipu":
                base_url = ZHIPU_RERANK_BASE_URL
            elif provider == "siliconflow":
                base_url = SILICONFLOW_BASE_URL
            elif provider == "gpustack":
                raise ValueError("base URL is required for GPUStack provider")
            elif provider == "weknoracloud":
                base_url = WEKNORA_CLOUD_BASE_URL
            elif provider == "litellm":
                raise ValueError("base URL is required for LiteLLM provider")
            else:
                raise ValueError("base URL is required for generic provider")

        if provider == "volcengine" and "://" not in base_url:
            base_url = "https://" + base_url

        spec = self._find_rerank_model(provider, ref.model)
        cataloged = spec is not None
        if spec is None:
            spec = {"id": ref.model, "type": "Rerank"}

        settings = RerankSettings(
            max_documents=(
                1000
                if provider == "cohere"
                else 64
                if provider == "qianfan"
                else 500
                if provider == "aliyun"
                else 512
                if provider == "nvidia"
                else 32
                if provider == "huggingface_tei"
                else 200
                if provider == "volcengine"
                else 60
                if provider == "lkeap"
                else 100
                if provider == "pinecone"
                else 128
                if provider == "zhipu"
                else 0
            ),
            max_query_chars=(
                1600 if provider == "qianfan" else 4096 if provider == "zhipu" else 0
            ),
            max_document_chars=(
                4096 if provider in ("qianfan", "zhipu") else 0
            ),
            send_return_documents=provider in ("zhipu", "jina"),
            max_request_chars=2000 if provider == "lkeap" else 0,
            max_concurrency=(
                1 if provider == "lkeap" else 4 if provider == "volcengine" else 0
            ),
            request_timeout_seconds=30 if provider == "volcengine" else 60,
            score_scale="logit" if provider in ("nvidia", "gpustack") else "probability",
            truncate="END" if provider == "nvidia" else "",
            max_image_batch_size=512 if provider == "nvidia" else 0,
            image_mime_types=(
                [
                    "image/png",
                    "image/jpeg",
                    "image/webp",
                    "image/gif",
                    "image/bmp",
                    "image/tiff",
                ]
                if provider == "nvidia"
                else []
            ),
            accepts_truncate_prompt_tokens=provider in ("generic", "gpustack"),
            image_field="image" if provider == "jina" else "",
        )
        if provider == "weknoracloud":
            settings.path = "/api/v1/rerank"
            settings.request_timeout_seconds = 60
        elif provider == "litellm":
            settings.path = "/rerank"
        self._apply_rerank_compat(settings, spec.get("compat") or {})
        override = ref.override or {}
        if not isinstance(override, Mapping):
            raise ValueError("model override must be an object")
        self._apply_rerank_compat(settings, override.get("compat") or {})
        if settings.score_scale not in ("probability", "logit"):
            raise ValueError(
                f"rerank compat: invalid score_scale {settings.score_scale!r}"
            )
        if settings.path and (
            not settings.path.startswith("/")
            or settings.path.startswith("//")
            or any(character in settings.path for character in " \t\r\n")
        ):
            raise ValueError(
                f"rerank compat: invalid path override {settings.path!r}: "
                "must start with a single '/'"
            )
        score_scale = ref.extra.get("score_scale", "").strip().lower()
        if score_scale:
            if score_scale not in ("probability", "logit"):
                raise ValueError(
                    f"catalog: invalid score_scale in extra_config: {score_scale!r}"
                )
            settings.score_scale = score_scale
        truncate_tokens = ref.extra.get("truncate_prompt_tokens", "").strip()
        if truncate_tokens:
            if not settings.accepts_truncate_prompt_tokens:
                raise ValueError(
                    "catalog: truncate_prompt_tokens is a vLLM extension and "
                    f"{provider} does not implement it"
                )
            try:
                parsed_tokens = int(truncate_tokens)
            except ValueError as exc:
                raise ValueError(
                    f"catalog: invalid truncate_prompt_tokens: {truncate_tokens!r}"
                ) from exc
            if parsed_tokens <= 0:
                raise ValueError("catalog: truncate_prompt_tokens must be positive")
            settings.truncate_prompt_tokens = parsed_tokens
        if settings.unsupported_reason:
            raise ValueError(
                f"unsupported rerank model {provider}/{spec.get('id', ref.model)}: "
                f"{settings.unsupported_reason}"
            )

        model_input = spec.get("input") or []
        if not isinstance(model_input, list) or any(
            not isinstance(item, str) for item in model_input
        ):
            raise ValueError("rerank model input must be an array of strings")
        remote_model = ref.extra.get("remote_model_name", "").strip() or ref.model
        connection = self._endpoint_connection(
            provider,
            "Rerank",
            base_url,
            ref.api_key,
            ref.custom_headers,
            protocol_headers=(
                {"X-Pinecone-Api-Version": "2026-07"}
                if provider == "pinecone"
                else None
            ),
        )
        self._validate_overlay_auth(provider, "Rerank", ref, connection)
        if provider == "weknoracloud":
            if not ref.app_id:
                raise ValueError("weknoracloud rerank: AppID is required")
            if not ref.app_secret:
                raise ValueError("weknoracloud rerank: AppSecret is required")
        elif provider == "litellm" and not connection.api_key.strip():
            raise ValueError("API key is required for LiteLLM")
        if (
            provider == "qianfan"
            and self._requires_api_key(provider, True)
            and not connection.api_key.strip()
        ):
            raise ValueError("API key is required for Baidu Qianfan")
        if (
            provider == "zhipu"
            and self._requires_api_key(provider, True)
            and not connection.api_key.strip()
        ):
            raise ValueError("API key is required for Zhipu BigModel")
        if (
            provider == "siliconflow"
            and self._requires_api_key(provider, True)
            and not connection.api_key.strip()
        ):
            raise ValueError("API key is required for SiliconFlow")
        if (
            provider == "gpustack"
            and self._requires_api_key(provider, True)
            and not connection.api_key.strip()
        ):
            raise ValueError("API key is required for GPUStack provider")
        if (
            provider == "jina"
            and self._requires_api_key(provider, True)
            and not connection.api_key.strip()
        ):
            raise ValueError("API key is required for Jina AI")
        endpoint = Endpoint(
            base_url="" if provider in ("aliyun", "nvidia", "lkeap") else base_url,
            url=base_url if provider in ("aliyun", "nvidia", "lkeap") else "",
            model=remote_model,
            model_id=ref.model_id,
            auth=(
                header_auth("Api-Key", connection.api_key)
                if connection.api_key and provider == "pinecone"
                else bearer_auth(connection.api_key)
                if connection.api_key and provider not in ("volcengine", "lkeap")
                else None
            ),
            headers=connection.headers,
            deployment_secret_origin=connection.deployment_secret_origin,
            deployment_auth=connection.deployment_auth,
            deployment_header_keys=connection.deployment_header_keys,
        )
        endpoint.auth = self._apply_auth_style(
            provider, None, endpoint.auth, connection.api_key
        )
        if provider == "weknoracloud":
            endpoint.auth = WeKnoraCloudSigner(ref.app_id, ref.app_secret)
        return ResolvedRerankModel(
            provider=provider,
            protocol=(
                "dashscope-rerank"
                if provider == "aliyun"
                else "nim-rerank"
                if provider == "nvidia"
                else "tei-rerank"
                if provider == "huggingface_tei"
                else "volcengine-knowledge-rerank"
                if provider == "volcengine"
                else "tencent-lkeap-rerank"
                if provider == "lkeap"
                else "pinecone-rerank"
                if provider == "pinecone"
                else "cohere-rerank"
            ),
            base_url=base_url,
            remote_model=remote_model,
            cataloged=cataloged,
            accepts_images="image" in model_input,
            endpoint=endpoint,
            settings=settings,
        )

    def resolve_transcription(self, ref: ModelRef) -> ResolvedTranscriptionModel:
        """Resolve one ASR model using provider and catalog transcription rules."""
        explicit_provider = ref.provider.strip().lower()
        requested_provider = explicit_provider or self._detect_provider_from_patterns(
            ref.base_url
        )
        if requested_provider not in _TRANSCRIPTION_PROVIDERS:
            if explicit_provider and explicit_provider in self._providers:
                display_name = {
                    "azure_openai": "Azure OpenAI",
                    "qianfan": "Baidu Qianfan",
                    "volcengine": "Volcengine Ark",
                }.get(explicit_provider, explicit_provider)
                raise ValueError(
                    f"{display_name} does not offer speech recognition in this build"
                )
            provider = "generic"
        else:
            provider = requested_provider

        base_url = ref.base_url.strip().rstrip("/")
        configured_base_url = self._configured_base_url(provider, "ASR")
        if not base_url and configured_base_url is not None:
            base_url = configured_base_url
        if not base_url and configured_base_url is None:
            base_url = _TRANSCRIPTION_DEFAULT_BASE_URLS.get(provider, "")
            if not base_url:
                raise ValueError("base URL is required for generic provider")

        spec = self._find_transcription_model(provider, ref.model)
        cataloged = spec is not None
        if spec is None:
            spec = {"id": ref.model}

        settings = TranscriptionsSettings(
            api=(
                TranscriptionAPI.CHAT_AUDIO
                if provider == "mimo"
                else TranscriptionAPI.OPENAI
            )
        )
        if provider in ("generic", "gpustack"):
            settings.language_param = LANGUAGE_FORM
        elif provider in ("openai", "openrouter"):
            settings.max_file_bytes = 25 << 20
            settings.language_param = LANGUAGE_FORM
            if provider == "openai":
                settings.formats = [
                    "flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm",
                ]
        elif provider == "requesty":
            settings.max_file_bytes = 32 << 20
            settings.formats = [
                "flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm",
            ]
            settings.language_param = LANGUAGE_FORM
        elif provider == "siliconflow":
            settings.max_file_bytes = 50 << 20
        elif provider == "zhipu":
            settings.max_file_bytes = 25 << 20
            settings.formats = ["wav", "mp3"]
        elif provider == "minimax":
            settings.path = "/speech_to_text"
            settings.max_file_bytes = 50 << 20
            settings.formats = [
                "wav", "aiff", "flac", "m4a", "mp3", "aac", "opus", "ogg",
            ]
            settings.language_param = LANGUAGE_HEADER
        elif provider == "mimo":
            settings.max_encoded_bytes = 10 << 20
            settings.formats = ["wav", "mp3"]
            settings.language_param = LANGUAGE_ASR_OPTIONS

        override = ref.override or {}
        if not isinstance(override, Mapping):
            raise ValueError("model override must be an object")
        self._apply_transcription_compat(settings, spec.get("compat") or {})
        self._apply_transcription_compat(settings, override.get("compat") or {})
        if settings.api and not TranscriptionAPI(settings.api).known():
            raise ValueError(
                f"catalog: unknown transcription api {settings.api!s} "
                f"for provider {provider}"
            )
        settings.api = TranscriptionAPI(settings.api or TranscriptionAPI.OPENAI)
        if settings.path and (
            not settings.path.startswith("/")
            or settings.path.startswith("//")
            or any(character in settings.path for character in " \t\r\n")
        ):
            raise ValueError(
                f"transcriptions compat: invalid path override {settings.path!r}: "
                "must start with a single '/'"
            )
        if settings.language_param not in (
            "",
            LANGUAGE_FORM,
            LANGUAGE_HEADER,
            LANGUAGE_ASR_OPTIONS,
        ):
            raise ValueError(
                f"catalog: unknown language_param {settings.language_param!r}"
            )
        if settings.unsupported_reason:
            raise ValueError(
                f"unsupported transcription model {provider}/"
                f"{spec.get('id', ref.model)}: {settings.unsupported_reason}"
            )

        remote_model = ref.extra.get("remote_model_name", "").strip() or ref.model
        connection = self._endpoint_connection(
            provider, "ASR", base_url, ref.api_key, ref.custom_headers
        )
        self._validate_overlay_auth(provider, "ASR", ref, connection)
        endpoint = Endpoint(
            base_url=base_url,
            model=remote_model,
            model_id=ref.model_id,
            auth=bearer_auth(connection.api_key) if connection.api_key else None,
            headers=connection.headers,
            deployment_secret_origin=connection.deployment_secret_origin,
            deployment_auth=connection.deployment_auth,
            deployment_header_keys=connection.deployment_header_keys,
        )
        endpoint.auth = self._apply_auth_style(
            provider, None, endpoint.auth, connection.api_key
        )
        return ResolvedTranscriptionModel(
            provider=provider,
            protocol=settings.api,
            base_url=base_url,
            remote_model=remote_model,
            cataloged=cataloged,
            endpoint=endpoint,
            settings=settings,
        )

    @staticmethod
    def _apply_transcription_compat(
        settings: TranscriptionsSettings, compat: Mapping[str, Any]
    ) -> None:
        if not isinstance(compat, Mapping):
            raise ValueError("transcriptions compat: expected an object")
        fields = {
            "api": ("api", str),
            "path": ("path", str),
            "response_format": ("response_format", str),
            "language_param": ("language_param", str),
            "max_file_bytes": ("max_file_bytes", int),
            "max_encoded_bytes": ("max_encoded_bytes", int),
            "formats": ("formats", list),
            "request_timeout_seconds": ("request_timeout_seconds", int),
            "unsupported_reason": ("unsupported_reason", str),
        }
        for key, value in compat.items():
            target = fields.get(key)
            if target is None:
                raise ValueError(f"transcriptions compat: unknown field {key!r}")
            if value is None:
                continue
            attribute, expected = target
            if expected is int:
                valid = type(value) is int and 0 <= value <= (1 << 31) - 1
            elif expected is list:
                valid = isinstance(value, list) and all(
                    isinstance(item, str) for item in value
                )
            else:
                valid = isinstance(value, expected)
            if not valid:
                raise ValueError(f"transcriptions compat: invalid {key}")
            setattr(settings, attribute, list(value) if expected is list else value)

    @staticmethod
    def _apply_rerank_compat(
        settings: RerankSettings, compat: Mapping[str, Any]
    ) -> None:
        if not isinstance(compat, Mapping):
            raise ValueError("rerank compat: expected an object")
        for key, value in compat.items():
            definition = _RERANK_COMPAT_FIELDS.get(key)
            if definition is None:
                raise ValueError(f"rerank compat: unknown field {key!r}")
            attribute, expected = definition
            if expected is bool:
                valid = type(value) is bool
            elif expected is int:
                valid = type(value) is int and 0 <= value <= (1 << 31) - 1
            elif expected is dict:
                valid = isinstance(value, dict)
            elif expected is list:
                valid = isinstance(value, list) and all(
                    isinstance(item, str) for item in value
                )
            else:
                valid = isinstance(value, expected)
            if not valid:
                raise ValueError(f"rerank compat: invalid {key}")
            if expected is dict:
                value = dict(value)
            elif expected is list:
                value = list(value)
            setattr(settings, attribute, value)

    def _detect_provider(self, base_url: str) -> str:
        lowered = base_url.lower()
        matches = [
            (-len(pattern), order, provider)
            for provider, (order, patterns) in _PROVIDER_URL_PATTERNS.items()
            for pattern in patterns
            if pattern and pattern in lowered
        ]
        return min(matches)[2] if matches else "generic"

    def _detect_provider_from_patterns(self, base_url: str) -> str:
        return self._detect_provider(base_url)

    def _detect_embedding_provider(self, base_url: str) -> str:
        return self._detect_provider(base_url)

    def _find_model(self, provider: str, model: str) -> dict[str, Any] | None:
        return self._find_catalog_model(provider, model, {"knowledgeqa", "vllm"})

    def _find_embedding_model(self, provider: str, model: str) -> dict[str, Any] | None:
        return self._find_catalog_model(provider, model, {"embedding"})

    def _find_rerank_model(self, provider: str, model: str) -> dict[str, Any] | None:
        return self._find_catalog_model(provider, model, {"rerank"})

    def _find_transcription_model(
        self, provider: str, model: str
    ) -> dict[str, Any] | None:
        return self._find_catalog_model(provider, model, {"asr"})

    def find_model_cost(
        self, provider: str, model: str, model_type: str
    ) -> ModelCost | None:
        """Return the resolved catalog price for one typed model name."""
        canonical_type = _canonical_model_type(model_type)
        if canonical_type is None:
            return None
        allowed_types = {
            "KnowledgeQA": {"knowledgeqa", "vllm"},
            "VLLM": {"knowledgeqa", "vllm"},
            "Embedding": {"embedding"},
            "Rerank": {"rerank"},
            "ASR": {"asr"},
        }.get(canonical_type)
        if allowed_types is None:
            return None
        entry = self._find_catalog_model(
            provider.strip().casefold(), model, allowed_types
        )
        return _resolved_model_cost(entry.get("cost")) if entry is not None else None

    def _find_catalog_model(
        self, provider: str, model: str, model_types: set[str]
    ) -> dict[str, Any] | None:
        """Match catalog IDs, aliases, then the most specific family pattern."""
        needle = model.strip().casefold()
        if not needle:
            return None
        entries = [
            entry
            for entry in self._providers.get(provider, [])
            if str(entry.get("type") or "KnowledgeQA").casefold() in model_types
        ]
        for entry in entries:
            if str(entry.get("id", "")).casefold() == needle:
                return entry
        for entry in entries:
            if any(
                str(alias).casefold() == needle
                for alias in (entry.get("aliases") or [])
            ):
                return entry
        matches = [
            entry
            for entry in entries
            if entry.get("match")
            and _glob_match(str(entry["match"]).casefold(), needle)
        ]
        if not matches:
            return None
        return max(matches, key=lambda item: len(str(item["match"]).split("*", 1)[0]))

    @staticmethod
    def _apply_embedding_compat(
        settings: EmbeddingsSettings, compat: Mapping[str, Any]
    ) -> None:
        if not isinstance(compat, Mapping):
            raise ValueError("embeddings compat: expected an object")
        for key, value in compat.items():
            if key not in _EMBEDDING_COMPAT_FIELDS:
                raise ValueError(
                    f"embeddings compat: decode compat: unknown field {key!r}"
                )
            if value is None:
                continue
            field_name = _EMBEDDING_COMPAT_FIELDS[key]
            if field_name in _EMBEDDING_BOOL_FIELDS:
                if type(value) is not bool:
                    raise ValueError(f"embeddings compat: {key} must be a boolean")
            elif field_name in _EMBEDDING_INT_FIELDS:
                if type(value) is not int or not -(1 << 63) <= value <= (1 << 63) - 1:
                    raise ValueError(f"embeddings compat: {key} must be an integer")
            elif field_name in _EMBEDDING_STRING_FIELDS:
                if not isinstance(value, str):
                    raise ValueError(f"embeddings compat: {key} must be a string")
            elif key == "api":
                if not isinstance(value, str):
                    raise ValueError("embeddings compat: api must be a string")
            elif key in ("input_type_values", "extra_body"):
                if not isinstance(value, Mapping):
                    raise ValueError(f"embeddings compat: {key} must be an object")
                if key == "input_type_values" and any(
                    not isinstance(k, str) or not isinstance(v, str)
                    for k, v in value.items()
                ):
                    raise ValueError(
                        "embeddings compat: input_type_values must map strings to strings"
                    )
                if value:
                    current = getattr(settings, field_name)
                    setattr(settings, field_name, {**current, **value})
                continue
            elif key == "image_mime_types":
                if not isinstance(value, list) or any(
                    not isinstance(item, str) for item in value
                ):
                    raise ValueError(
                        "embeddings compat: image_mime_types must be an array of strings"
                    )
                if value:
                    settings.image_mime_types = list(value)
                continue
            setattr(settings, field_name, value)


def _infer_api_from_url(base_url: str, current: API) -> API:
    lower = base_url.lower().rstrip("/")
    if lower.endswith("/anthropic") or lower.endswith("/anthropic/v1"):
        return API.ANTHROPIC_MESSAGES
    if current == API.GOOGLE_GENERATIVE_AI and (
        lower.endswith("/openai") or "/openai/" in lower
    ):
        return API.OPENAI_COMPLETIONS
    return current


def _glob_match(pattern: str, value: str) -> bool:
    """Match the catalog's '*' wildcard syntax, in Go catalog order semantics."""
    parts = pattern.split("*")
    if len(parts) == 1:
        return pattern == value
    if not value.startswith(parts[0]):
        return False
    remainder = value[len(parts[0]) :]
    for part in parts[1:-1]:
        position = remainder.find(part)
        if position < 0:
            return False
        remainder = remainder[position + len(part) :]
    return remainder.endswith(parts[-1])


def _compat_for_protocol(
    spec: Mapping[str, Any], catalog_api: API, resolved_api: API
) -> Mapping[str, Any]:
    if catalog_api == resolved_api:
        return spec.get("compat") or {}
    return (spec.get("alternate_compat") or {}).get(str(resolved_api), {})


def _default_openai_settings(
    provider: str,
) -> tuple[RequestSettings, MessageSettings, ResponseSettings, ThinkingSettings]:
    request = RequestSettings()
    message = MessageSettings()
    response = ResponseSettings()
    thinking = ThinkingSettings(thinking_enabled_value="enabled")
    if provider == "qianfan":
        request.max_tokens_field = "max_completion_tokens"
        thinking.format = THINKING_FORMAT_ENABLE_THINKING
        thinking.thinking_budget_field = "thinking_budget"
        response.prompt_cache_accounting = True
    elif provider == "qiniu":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        thinking.supports_reasoning_effort = True
    elif provider == "zhipu":
        request.max_tokens_field = "max_tokens"
        request.tool_choice_modes = ("auto",)
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        thinking.supports_reasoning_effort = True
        response.prompt_cache_accounting = True
    elif provider == "modelscope":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_ENABLE_THINKING
    elif provider == "siliconflow":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_ENABLE_THINKING
        thinking.thinking_budget_field = "thinking_budget"
        thinking.supports_reasoning_effort = True
        response.prompt_cache_accounting = True
    elif provider == "volcengine":
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        thinking.supports_reasoning_effort = True
        response.prompt_cache_accounting = True
    elif provider == "mimo":
        request.tool_choice_modes = ("auto",)
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        response.prompt_cache_accounting = True
    elif provider == "litellm":
        thinking.format = THINKING_FORMAT_OPENAI
        thinking.supports_reasoning_effort = True
    elif provider == "weknoracloud":
        message.supports_multi_content = False
    elif provider in {"nvidia", "gpustack"}:
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_CHAT_TEMPLATE_KWARGS
    elif provider == "minimax":
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        thinking.thinking_enabled_value = "adaptive"
        response.prompt_cache_accounting = True
    elif provider == "moonshot":
        request.tool_choice_modes = ("none", "auto")
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        response.prompt_cache_accounting = True
    elif provider == "lkeap":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_THINKING_TYPE
    elif provider == "longcat":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_THINKING_TYPE
    elif provider == "hunyuan":
        request.max_tokens_field = "max_tokens"
        request.tool_choice_modes = ("none", "auto")
        thinking.format = THINKING_FORMAT_ENABLE_THINKING
    elif provider == "aliyun":
        request.max_tokens_field = "max_completion_tokens"
        request.cache_control_format = "anthropic"
        thinking.format = THINKING_FORMAT_ENABLE_THINKING
        thinking.thinking_budget_field = "thinking_budget"
        thinking.supports_reasoning_effort = False
        response.prompt_cache_accounting = True
    elif provider == "deepseek":
        request.max_tokens_field = "max_tokens"
        request.supports_store = False
        request.tool_choice_modes = ("none", "auto")
        thinking.format = THINKING_FORMAT_THINKING_TYPE
        thinking.supports_reasoning_effort = True
        response.prompt_cache_accounting = True
    elif provider == "novita":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_ENABLE_THINKING
    elif provider == "requesty":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_OPENAI
        thinking.supports_reasoning_effort = True
    elif provider == "runcrate":
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_OPENAI
        thinking.supports_reasoning_effort = True
    elif provider == "openrouter":
        request.prompt_cache_key = True
        thinking.format = THINKING_FORMAT_OPENROUTER
        thinking.supports_reasoning_effort = True
        response.prompt_cache_accounting = True
    elif provider in {"openai", "azure_openai"}:
        request.supports_store = True
        request.prompt_cache_key = True
        message.supports_developer_role = True
        thinking.format = THINKING_FORMAT_OPENAI
        thinking.supports_reasoning_effort = True
        response.prompt_cache_accounting = True
    else:
        request.max_tokens_field = "max_tokens"
        thinking.format = THINKING_FORMAT_CHAT_TEMPLATE_KWARGS
        if provider == "gemini":
            message.tool_call_extra_fields = ("extra_content",)
            thinking.format = THINKING_FORMAT_OPENAI
            thinking.supports_reasoning_effort = True
            response.prompt_cache_accounting = True
    return request, message, response, thinking


def _apply_openai_compat(
    request: RequestSettings,
    message: MessageSettings,
    response: ResponseSettings,
    thinking: ThinkingSettings,
    compat: Mapping[str, Any],
) -> None:
    if not isinstance(compat, Mapping):
        raise ValueError("openai-completions compat must be an object")
    targets = {
        "request_settings": request,
        "message_settings": message,
        "response_settings": response,
        "thinking_settings": thinking,
    }
    for wire_name, value in compat.items():
        attribute_path = _OPENAI_COMPAT_FIELDS.get(wire_name)
        if attribute_path is None:
            raise ValueError(f"openai-completions compat: unknown field {wire_name!r}")
        if value is None:
            continue
        target_name, attribute = attribute_path.split(".", 1)
        if isinstance(value, list):
            if not value:
                continue
            value = tuple(value)
        if wire_name == "extra_body":
            if not isinstance(value, Mapping):
                raise ValueError(
                    "openai-completions compat: extra_body must be an object"
                )
            if not value:
                continue
            merged = dict(getattr(request, "extra_body") or {})
            merged.update(value)
            value = merged
        setattr(targets[target_name], attribute, value)
        if wire_name == "tool_call_extra_fields":
            response.tool_call_extra_fields = value


def _apply_openai_responses_compat(
    settings: OpenAIResponsesSettings, compat: Mapping[str, Any]
) -> None:
    if not isinstance(compat, Mapping):
        raise ValueError("openai-responses compat must be an object")
    for wire_name, value in compat.items():
        attribute = _OPENAI_RESPONSES_COMPAT_FIELDS.get(wire_name)
        if attribute is None:
            raise ValueError(f"openai-responses compat: unknown field {wire_name!r}")
        if value is None:
            continue
        if wire_name == "extra_body":
            if not isinstance(value, Mapping):
                raise ValueError(
                    "openai-responses compat: extra_body must be an object"
                )
            if not value:
                continue
            merged = dict(settings.extra_body)
            merged.update(value)
            value = merged
        setattr(settings, attribute, value)


def _apply_legacy_thinking_control(settings: ThinkingSettings, value: str) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return False
    formats = {
        "none": "none",
        "enable_thinking": "enable-thinking",
        "thinking_type": "thinking-type",
    }
    settings.format = formats.get(normalized, THINKING_FORMAT_CHAT_TEMPLATE_KWARGS)
    return True


def _is_first_party_openai_url(base_url: str) -> bool:
    try:
        return (urlsplit(base_url).hostname or "").lower() == "api.openai.com"
    except ValueError:
        return False


def _apply_anthropic_compat(
    settings: AnthropicMessagesSettings, compat: Mapping[str, Any]
) -> None:
    if not isinstance(compat, Mapping):
        raise ValueError("anthropic-messages compat must be an object")
    updates: dict[str, Any] = {}
    for wire_name, value in compat.items():
        attribute = _ANTHROPIC_COMPAT_FIELDS.get(wire_name)
        if attribute is None:
            raise ValueError(f"anthropic-messages compat: unknown field {wire_name!r}")
        updates[attribute] = value
    for attribute, value in updates.items():
        if attribute == "thinking_budgets":
            value = {str(key): int(tokens) for key, tokens in value.items()}
        elif attribute == "beta_headers":
            value = tuple(value)
        elif attribute == "extra_body":
            value = dict(value)
        setattr(settings, attribute, value)


def _apply_google_compat(
    settings: GoogleGenerativeAISettings, compat: Mapping[str, Any]
) -> None:
    if not isinstance(compat, Mapping):
        raise ValueError("google-generative-ai compat must be an object")
    bool_fields = {
        "include_thoughts": "include_thoughts",
        "supports_seed": "supports_seed",
        "supports_penalty": "supports_penalty",
        "prompt_cache_accounting": "prompt_cache_accounting",
    }
    for key, value in compat.items():
        if key not in _GOOGLE_GENERATIVE_AI_COMPAT_FIELDS:
            raise ValueError(f"google-generative-ai compat: unknown field {key!r}")
        if value is None:
            continue
        if key in bool_fields:
            if type(value) is not bool:
                raise ValueError(f"google-generative-ai compat: {key} must be a boolean")
            setattr(settings, bool_fields[key], value)
        elif key == "thinking_mode":
            if value not in ("budget", "level", "none"):
                raise ValueError(
                    f"google-generative-ai compat: unknown thinking mode {value!r}"
                )
            settings.thinking_mode = value
        elif key == "thinking_budgets":
            if not isinstance(value, Mapping) or any(
                not isinstance(level, str)
                or type(tokens) is not int
                or not -(1 << 31) <= tokens < (1 << 31)
                for level, tokens in value.items()
            ):
                raise ValueError(
                    "google-generative-ai compat: thinking_budgets must map strings to integers"
                )
            settings.thinking_budgets = {**settings.thinking_budgets, **value}
        elif key == "extra_generation_config":
            if not isinstance(value, Mapping):
                raise ValueError(
                    "google-generative-ai compat: extra_generation_config must be an object"
                )
            settings.extra_generation = {**settings.extra_generation, **value}
        elif key == "api_version_prefix":
            if not isinstance(value, str):
                raise ValueError(
                    "google-generative-ai compat: api_version_prefix must be a string"
                )
            settings.api_version_prefix = value


class UnsupportedPythonProvider(NotImplementedError):
    """A known Go provider whose endpoint/auth rules have not migrated yet."""

    def __init__(self, provider: str):
        self.provider = provider
        super().__init__(
            f"Python runtime provider {provider!r} has not been ported yet; "
            "keep this provider on the Go compatibility path"
        )
