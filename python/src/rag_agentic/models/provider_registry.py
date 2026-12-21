"""Immutable built-in provider contracts used by the Python model runtime.

The contract mirrors ``internal/models/providers`` and provider normalization
performed by ``internal/models/runtime``. Deployment overrides remain owned by
the model runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Mapping
from urllib.parse import quote, urlsplit

from rag_agentic.models.provider_presentation import get_provider_presentation


def _localized(locale: str, values: Mapping[str, str], fallback: str) -> str:
    return values.get(locale) or fallback


@dataclass(frozen=True, slots=True)
class ExtraFieldOption:
    label: str
    value: str
    labels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def localized_label(self, locale: str) -> str:
        return _localized(locale, self.labels, self.label)


@dataclass(frozen=True, slots=True)
class ExtraFieldDefinition:
    key: str
    label: str
    type: str
    labels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    required: bool = False
    default: str = ""
    placeholder: str = ""
    placeholders: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    options: tuple[ExtraFieldOption, ...] = ()
    model_types: frozenset[str] = frozenset()
    secret: bool = False

    def applies_to(self, model_type: str) -> bool:
        return not self.model_types or model_type in self.model_types

    def localized_label(self, locale: str) -> str:
        return _localized(locale, self.labels, self.label)

    def localized_placeholder(self, locale: str) -> str:
        return _localized(locale, self.placeholders, self.placeholder)


@dataclass(frozen=True, slots=True)
class CredentialLabelDefinition:
    label: str
    labels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    placeholder: str = ""
    placeholders: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    hint: str = ""
    hints: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    model_types: frozenset[str] = frozenset()
    required: bool = False

    def applies_to(self, model_type: str) -> bool:
        return not self.model_types or model_type in self.model_types

    def localized_label(self, locale: str) -> str:
        return _localized(locale, self.labels, self.label)

    def localized_placeholder(self, locale: str) -> str:
        return _localized(locale, self.placeholders, self.placeholder)

    def localized_hint(self, locale: str) -> str:
        return _localized(locale, self.hints, self.hint)


@dataclass(frozen=True, slots=True)
class ProviderDefinition:
    id: str
    api: str
    model_types: frozenset[str]
    requires_auth: bool
    auth: str
    order: int
    extra_fields: tuple[ExtraFieldDefinition, ...] = ()
    credential_labels: tuple[CredentialLabelDefinition, ...] = ()
    url_patterns: tuple[str, ...] = ()
    auth_by_api: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    thinking_levels: Mapping[str, str | None] = field(
        default_factory=lambda: MappingProxyType({})
    )
    openai_completions_compat: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    embeddings_compat: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    rerank_compat: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    transcriptions_compat: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    headers: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    default_base_urls: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    rerank_api: str = ""
    embedding_api: str = ""
    transcription_api: str = ""
    endpoint_hook: Callable[[EndpointRequest], EndpointRoute | None] | None = None
    prefer_first_party_responses: bool = False

    def get_default_url(self, model_type: str) -> str:
        """Return a type-specific URL, falling back to Go's chat URL."""
        return self.default_base_urls.get(
            model_type, self.default_base_urls.get("KnowledgeQA", "")
        )

    def auth_style_for(self, protocol: str | None = None, override: str = "") -> str:
        """Resolve AuthByAPI, deployment override, then provider auth."""
        if protocol:
            protocol_style = self.auth_by_api.get(protocol)
            if protocol_style:
                return protocol_style
        return override or self.auth

    def credential_label_for(self, model_type: str) -> CredentialLabelDefinition | None:
        """Return the first credential override that covers this model type."""
        return next(
            (item for item in self.credential_labels if item.applies_to(model_type)),
            None,
        )

    def extra_fields_for(self, model_type: str) -> tuple[ExtraFieldDefinition, ...]:
        """Return editor fields applicable to a model type, preserving order."""
        return tuple(item for item in self.extra_fields if item.applies_to(model_type))

    def preferred_api(self, base_url: str, model_type: str) -> str | None:
        """Return the OpenAI Responses preference for its first-party host."""
        if not self.prefer_first_party_responses:
            return None
        if model_type and model_type != "KnowledgeQA":
            return None
        try:
            hostname = urlsplit(base_url.strip()).hostname
        except ValueError:
            return None
        if hostname and hostname.lower() == "api.openai.com":
            return "openai-responses"
        return None

    def route_endpoint(self, request: EndpointRequest) -> EndpointRoute | None:
        """Apply this provider's endpoint hook, if it defines one."""
        return self.endpoint_hook(request) if self.endpoint_hook else None

    def validate_config(self, config: ProviderConfig | None) -> None:
        """Run the Go provider's built-in or custom configuration checks."""
        if self.id == "weknoracloud":
            return
        if config is None:
            raise ValueError("config is nil")
        if self.id == "generic":
            if not config.base_url.strip():
                raise ValueError("base URL is required for generic provider")
            if not config.model_name.strip():
                raise ValueError("model name is required")
            return
        if self.id == "gpustack":
            if not config.base_url.strip():
                raise ValueError("base URL is required for GPUStack provider")
            if not config.api_key.strip():
                raise ValueError("API key is required for GPUStack provider")
            if not config.model_name.strip():
                raise ValueError("model name is required")
            return
        if self.id == "huggingface_tei":
            if not config.base_url.strip():
                raise ValueError("base URL is required for Hugging Face TEI provider")
            if not config.model_name.strip():
                raise ValueError("model name is required")
            return
        if self.requires_auth and self.auth != "signed" and not config.api_key.strip():
            presentation = get_provider_presentation(self.id)
            provider_name = presentation.name if presentation else self.id
            raise ValueError(f"API key is required for {provider_name}")
        if not config.model_name.strip():
            raise ValueError("model name is required")

    @property
    def rerank_runtime_protocol(self) -> str:
        """Adapt Go API IDs to the existing Python rerank client selectors."""
        return {
            "volcengine-knowledge": "volcengine-knowledge-rerank",
            "tencent-lkeap": "tencent-lkeap-rerank",
        }.get(self.rerank_api, self.rerank_api)


@dataclass(frozen=True, slots=True)
class EndpointRequest:
    base_url: str
    model: str
    model_type: str
    api: str
    embedding_api: str
    extra: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    base_url: str = ""
    api_key: str = ""
    model_name: str = ""


@dataclass(frozen=True, slots=True)
class EndpointRoute:
    url: str
    query: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


def _aliyun_endpoint(request: EndpointRequest) -> EndpointRoute | None:
    if request.model_type != "Embedding":
        return None
    root = request.base_url.rstrip("/")
    for marker in ("/compatible-mode", "/api/v1"):
        if marker in root:
            root = root.split(marker, 1)[0]
    if request.embedding_api == "dashscope-embeddings":
        return EndpointRoute(
            root + "/api/v1/services/embeddings/multimodal-embedding/"
            "multimodal-embedding"
        )
    return EndpointRoute(root + "/compatible-mode/v1/embeddings")


def _azure_openai_endpoint(request: EndpointRequest) -> EndpointRoute:
    if request.model_type == "Embedding":
        path = "/embeddings"
    elif request.model_type == "ASR":
        path = "/audio/transcriptions"
    else:
        path = (
            "/responses" if request.api == "openai-responses" else "/chat/completions"
        )
    root = request.base_url.rstrip("/")
    version = request.extra.get("api_version", "").strip()
    if version:
        deployment = quote(request.model, safe="")
        return EndpointRoute(
            f"{root}/openai/deployments/{deployment}{path}",
            MappingProxyType({"api-version": version}),
        )
    if root.endswith("/openai/v1"):
        return EndpointRoute(root + path)
    return EndpointRoute(root + "/openai/v1" + path)


def _volcengine_endpoint(request: EndpointRequest) -> EndpointRoute | None:
    if request.model_type != "Embedding":
        return None
    root = request.base_url.rstrip("/")
    if "/api/" in root:
        root = root.split("/api/", 1)[0]
    path = (
        "/api/v3/embeddings"
        if request.embedding_api == "openai-embeddings"
        else "/api/v3/embeddings/multimodal"
    )
    return EndpointRoute(root + path)


def _weknoracloud_endpoint(request: EndpointRequest) -> EndpointRoute | None:
    # Go's embedding client appends this path from EmbeddingsCompat; Python's
    # resolved Endpoint stores the full URL, so preserve the same wire route.
    if request.model_type == "Embedding":
        return EndpointRoute(request.base_url.rstrip("/") + "/api/v1/embeddings")
    if request.model_type not in {"KnowledgeQA", "VLLM"}:
        return None
    return EndpointRoute(request.base_url.rstrip("/") + "/api/v1/chat/completions")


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
    extra_fields: tuple[ExtraFieldDefinition, ...] = (),
    credential_labels: tuple[CredentialLabelDefinition, ...] = (),
) -> ProviderDefinition:
    return ProviderDefinition(
        id=provider_id,
        api=api,
        model_types=frozenset(model_types.split()),
        requires_auth=requires_auth,
        auth=auth,
        order=order,
        extra_fields=extra_fields,
        credential_labels=credential_labels,
        url_patterns=patterns,
        auth_by_api=MappingProxyType(dict(auth_by_api or {})),
    )


def _labels(**values: str) -> Mapping[str, str]:
    return MappingProxyType(values)


_RERANK_ONLY = frozenset({"Rerank"})
_SCORE_SCALE_FIELD = ExtraFieldDefinition(
    key="score_scale",
    label="Rerank score scale",
    type="select",
    labels=_labels(**{"zh-CN": "Rerank 分数标度"}),
    placeholder="match the endpoint output; vLLM Qwen3 no/yes recipe: probability",
    placeholders=_labels(
        **{"zh-CN": "按端点输出选择；vLLM Qwen3 no/yes 配方选择 probability"}
    ),
    options=(
        ExtraFieldOption(
            "Unnormalized logits (apply sigmoid)",
            "logit",
            _labels(**{"zh-CN": "未归一化的 logit（应用 sigmoid）"}),
        ),
        ExtraFieldOption(
            "Already normalized relevance (0..1)",
            "probability",
            _labels(**{"zh-CN": "已归一化的相关度（0~1）"}),
        ),
    ),
    model_types=_RERANK_ONLY,
)
_TRUNCATE_TOKENS_FIELD = ExtraFieldDefinition(
    key="truncate_prompt_tokens",
    label="Rerank prompt truncation (vLLM)",
    type="number",
    labels=_labels(**{"zh-CN": "Rerank 提示词截断长度（vLLM）"}),
    placeholder="empty unless the backend rejects long documents",
)
_RERANK_TRUNCATE_TOKENS_FIELD = replace(
    _TRUNCATE_TOKENS_FIELD,
    placeholders=_labels(**{"zh-CN": "留空，除非后端因文档过长而报错"}),
    model_types=_RERANK_ONLY,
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
        extra_fields=(
            ExtraFieldDefinition(
                key="api_version",
                label="API Version (legacy deployments path)",
                labels=_labels(**{"zh-CN": "API 版本（旧版 deployments 路径）"}),
                type="string",
                placeholder="leave empty for /openai/v1, or e.g. 2025-04-01-preview",
                placeholders=_labels(
                    **{"zh-CN": "留空走 /openai/v1，或填如 2025-04-01-preview"}
                ),
            ),
        ),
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
        "generic",
        "KnowledgeQA Embedding Rerank VLLM ASR",
        0,
        requires_auth=False,
        extra_fields=(_SCORE_SCALE_FIELD, _TRUNCATE_TOKENS_FIELD),
    ),
    _provider(
        "gpustack",
        "KnowledgeQA Embedding Rerank VLLM ASR",
        60,
        ("gpustack",),
        extra_fields=(_SCORE_SCALE_FIELD, _RERANK_TRUNCATE_TOKENS_FIELD),
    ),
    _provider("huggingface_tei", "Rerank", 61, requires_auth=False),
    _provider("hunyuan", "KnowledgeQA Embedding", 13, ("hunyuan.cloud.tencent.com",)),
    _provider("jina", "Embedding Rerank", 50, ("api.jina.ai",)),
    _provider(
        "litellm",
        "KnowledgeQA Embedding Rerank VLLM ASR",
        41,
        ("litellm",),
        extra_fields=(_SCORE_SCALE_FIELD, _TRUNCATE_TOKENS_FIELD),
    ),
    _provider(
        "lkeap",
        "KnowledgeQA Rerank",
        23,
        ("lkeap.cloud.tencent.com", "api.lkeap", "lkeap.tencentcloudapi.com"),
        credential_labels=(
            CredentialLabelDefinition(
                label="SecretId",
                labels=_labels(**{"zh-CN": "SecretId（TC3 签名）"}),
                placeholder="Tencent Cloud SecretId (AKID...)",
                placeholders=_labels(**{"zh-CN": "腾讯云 SecretId（AKID 开头）"}),
                hint="Rerank is signed with a CAM key pair; this is not an sk- API key.",
                hints=_labels(
                    **{"zh-CN": "Rerank 使用 CAM 密钥对签名，不是 sk- 开头的 API Key。"}
                ),
                model_types=_RERANK_ONLY,
                required=True,
            ),
        ),
        extra_fields=(
            ExtraFieldDefinition(
                key="secret_key",
                label="Secret Key",
                type="password",
                required=True,
                labels=_labels(**{"zh-CN": "SecretKey（TC3 签名）"}),
                placeholder="Tencent Cloud SecretKey (the API Key field holds the SecretId)",
                placeholders=_labels(
                    **{"zh-CN": "腾讯云 SecretKey（API Key 那一栏填的是 SecretId）"}
                ),
                model_types=_RERANK_ONLY,
                secret=True,
            ),
            ExtraFieldDefinition(
                key="region",
                label="Region",
                type="select",
                default="ap-guangzhou",
                labels=_labels(**{"zh-CN": "地域"}),
                placeholder="ap-guangzhou",
                options=(
                    ExtraFieldOption("ap-guangzhou", "ap-guangzhou"),
                    ExtraFieldOption("ap-beijing", "ap-beijing"),
                ),
                model_types=_RERANK_ONLY,
            ),
        ),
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
        credential_labels=(
            CredentialLabelDefinition(
                label="Access Key ID",
                labels=_labels(**{"zh-CN": "Access Key ID（AK/SK 签名）"}),
                placeholder="Volcengine IAM access key id (AKLT...)",
                placeholders=_labels(
                    **{"zh-CN": "火山引擎 IAM Access Key ID（AKLT 开头）"}
                ),
                hint="Rerank is signed with an IAM key pair; this is not an Ark API key.",
                hints=_labels(
                    **{"zh-CN": "Rerank 使用 IAM 密钥对签名，不是方舟的 API Key。"}
                ),
                model_types=_RERANK_ONLY,
                required=True,
            ),
        ),
        extra_fields=(
            ExtraFieldDefinition(
                key="secret_key",
                label="Secret Key",
                type="password",
                required=True,
                labels=_labels(**{"zh-CN": "Secret Key（AK/SK 签名）"}),
                placeholder="Volcengine IAM secret key (the API Key field holds the access key)",
                placeholders=_labels(
                    **{
                        "zh-CN": "火山引擎 IAM Secret Access Key（API Key 那一栏填的是 Access Key ID）"
                    }
                ),
                model_types=_RERANK_ONLY,
                secret=True,
            ),
            ExtraFieldDefinition(
                key="region",
                label="Region",
                type="string",
                default="cn-beijing",
                labels=_labels(**{"zh-CN": "地域"}),
                placeholder="cn-beijing",
                model_types=_RERANK_ONLY,
            ),
            ExtraFieldDefinition(
                key="instruction",
                label="Rerank Instruction",
                type="string",
                labels=_labels(**{"zh-CN": "重排指令"}),
                default="Whether the document answers the query or matches the content retrieval intent",
                placeholder="Instruction passed to the rerank model",
                placeholders=_labels(**{"zh-CN": "传给重排模型的 instruction"}),
                model_types=_RERANK_ONLY,
            ),
        ),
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

# These protocol and URL defaults mirror each Go Definition after runtime
# normalization. URL lookup deliberately falls back to KnowledgeQA through
# ProviderDefinition.get_default_url, matching Definition.GetDefaultURL.
_BASE_URLS = {
    "aliyun": {
        "KnowledgeQA": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "Embedding": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "Rerank": "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
        "VLLM": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "anthropic": {"KnowledgeQA": "https://api.anthropic.com/v1"},
    "azure_openai": {
        "KnowledgeQA": "https://{resource}.openai.azure.com",
        "Embedding": "https://{resource}.openai.azure.com",
        "VLLM": "https://{resource}.openai.azure.com",
    },
    "cohere": {"Rerank": "https://api.cohere.com/v2"},
    "deepseek": {"KnowledgeQA": "https://api.deepseek.com/v1"},
    "gemini": {
        "KnowledgeQA": "https://generativelanguage.googleapis.com/v1beta",
        "Embedding": "https://generativelanguage.googleapis.com/v1beta",
    },
    "gpustack": {
        model_type: "http://your_gpustack_server_url/v1"
        for model_type in ("KnowledgeQA", "Embedding", "Rerank", "VLLM", "ASR")
    },
    "hunyuan": {
        "KnowledgeQA": "https://api.hunyuan.cloud.tencent.com/v1",
        "Embedding": "https://api.hunyuan.cloud.tencent.com/v1",
    },
    "jina": {
        "Embedding": "https://api.jina.ai/v1",
        "Rerank": "https://api.jina.ai/v1",
    },
    "litellm": {
        "KnowledgeQA": "http://your_litellm_proxy/v1",
        "Embedding": "http://your_litellm_proxy/v1",
        "Rerank": "http://your_litellm_proxy",
        "VLLM": "http://your_litellm_proxy/v1",
        "ASR": "http://your_litellm_proxy/v1",
    },
    "lkeap": {
        "KnowledgeQA": "https://api.lkeap.cloud.tencent.com/v1",
        "Rerank": "https://lkeap.tencentcloudapi.com",
    },
    "longcat": {"KnowledgeQA": "https://api.longcat.chat/openai/v1"},
    "mimo": {"KnowledgeQA": "https://api.xiaomimimo.com/v1"},
    "minimax": {"KnowledgeQA": "https://api.minimax.cn/v1"},
    "modelscope": {
        "KnowledgeQA": "https://api-inference.modelscope.cn/v1",
        "Embedding": "https://api-inference.modelscope.cn/v1",
        "VLLM": "https://api-inference.modelscope.cn/v1",
    },
    "moonshot": {"KnowledgeQA": "https://api.moonshot.ai/v1"},
    "novita": {
        model_type: "https://api.novita.ai/openai/v1"
        for model_type in ("KnowledgeQA", "Embedding", "Rerank", "VLLM")
    },
    "nvidia": {
        "KnowledgeQA": "https://integrate.api.nvidia.com/v1",
        "Embedding": "https://integrate.api.nvidia.com/v1",
        "Rerank": "https://ai.api.nvidia.com/v1/retrieval/nvidia/reranking",
        "VLLM": "https://integrate.api.nvidia.com/v1",
    },
    "openai": {
        model_type: "https://api.openai.com/v1"
        for model_type in ("KnowledgeQA", "Embedding", "VLLM", "ASR")
    },
    "openrouter": {
        model_type: "https://openrouter.ai/api/v1"
        for model_type in ("KnowledgeQA", "Embedding", "Rerank", "VLLM")
    },
    "pinecone": {"Rerank": "https://api.pinecone.io"},
    "qianfan": {
        "KnowledgeQA": "https://qianfan.baidubce.com/v2",
        "Embedding": "https://qianfan.baidubce.com/v2",
        "Rerank": "https://qianfan.baidubce.com/v2",
    },
    "qiniu": {"KnowledgeQA": "https://api.qnaigc.com/v1"},
    "requesty": {
        model_type: "https://router.requesty.ai/v1"
        for model_type in ("KnowledgeQA", "Embedding", "VLLM", "ASR")
    },
    "runcrate": {
        model_type: "https://api.runcrate.ai/v1"
        for model_type in ("KnowledgeQA", "Embedding", "VLLM")
    },
    "siliconflow": {
        model_type: "https://api.siliconflow.cn/v1"
        for model_type in ("KnowledgeQA", "Embedding", "Rerank", "VLLM", "ASR")
    },
    "volcengine": {
        "KnowledgeQA": "https://ark.cn-beijing.volces.com/api/v3",
        "Embedding": "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal",
        "Rerank": "https://api-knowledgebase.mlp.cn-beijing.volces.com",
        "VLLM": "https://ark.cn-beijing.volces.com/api/v3",
    },
    "weknoracloud": {"KnowledgeQA": "https://weknora.weixin.qq.com"},
    "zhipu": {
        "KnowledgeQA": "https://open.bigmodel.cn/api/paas/v4",
        "Embedding": "https://open.bigmodel.cn/api/paas/v4",
        "Rerank": "https://open.bigmodel.cn/api/paas/v4/rerank",
        "VLLM": "https://open.bigmodel.cn/api/paas/v4",
        "ASR": "https://open.bigmodel.cn/api/paas/v4",
    },
}
_PROTOCOL_DEFAULTS = {
    "aliyun": {"rerank_api": "dashscope-rerank"},
    "cohere": {"rerank_api": "cohere-rerank"},
    "gemini": {"embedding_api": "google-embeddings"},
    "huggingface_tei": {"rerank_api": "tei-rerank"},
    "lkeap": {"rerank_api": "tencent-lkeap"},
    "mimo": {"transcription_api": "openai-chat-audio"},
    "nvidia": {"rerank_api": "nim-rerank"},
    "pinecone": {"rerank_api": "pinecone-rerank"},
    "volcengine": {
        "embedding_api": "ark-embeddings",
        "rerank_api": "volcengine-knowledge",
    },
}
_THINKING_LEVELS = {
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
_OPENAI_COMPLETIONS_COMPAT = {
    "aliyun": {
        "max_tokens_field": "max_completion_tokens",
        "thinking_format": "enable-thinking",
        "thinking_budget_field": "thinking_budget",
        "cache_control_format": "anthropic",
        "prompt_cache_accounting": True,
        "supports_reasoning_effort": False,
    },
    "azure_openai": {
        "thinking_format": "openai",
        "supports_reasoning_effort": True,
        "supports_developer_role": True,
        "supports_store": True,
        "prompt_cache_key": True,
        "prompt_cache_accounting": True,
    },
    "deepseek": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "thinking-type",
        "supports_reasoning_effort": True,
        "prompt_cache_accounting": True,
        "supports_store": False,
        "tool_choice_modes": ("none", "auto"),
    },
    "gemini": {
        "tool_call_extra_fields": ("extra_content",),
        "thinking_format": "openai",
        "supports_reasoning_effort": True,
        "prompt_cache_accounting": True,
    },
    "generic": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "chat-template-kwargs",
    },
    "gpustack": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "chat-template-kwargs",
    },
    "hunyuan": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "enable-thinking",
        "tool_choice_modes": ("none", "auto"),
    },
    "litellm": {
        "thinking_format": "openai",
        "supports_reasoning_effort": True,
    },
    "lkeap": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "thinking-type",
    },
    "longcat": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "thinking-type",
    },
    "mimo": {
        "thinking_format": "thinking-type",
        "prompt_cache_accounting": True,
        "tool_choice_modes": ("auto",),
    },
    "minimax": {
        "thinking_format": "thinking-type",
        "thinking_enabled_value": "adaptive",
        "prompt_cache_accounting": True,
    },
    "modelscope": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "enable-thinking",
    },
    "moonshot": {
        "thinking_format": "thinking-type",
        "prompt_cache_accounting": True,
        "tool_choice_modes": ("none", "auto"),
    },
    "nvidia": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "chat-template-kwargs",
    },
    "novita": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "enable-thinking",
    },
    "openai": {
        "thinking_format": "openai",
        "supports_reasoning_effort": True,
        "supports_developer_role": True,
        "supports_store": True,
        "prompt_cache_key": True,
        "prompt_cache_accounting": True,
    },
    "openrouter": {
        "thinking_format": "openrouter",
        "supports_reasoning_effort": True,
        "prompt_cache_key": True,
        "prompt_cache_accounting": True,
    },
    "qianfan": {
        "max_tokens_field": "max_completion_tokens",
        "thinking_format": "enable-thinking",
        "thinking_budget_field": "thinking_budget",
        "prompt_cache_accounting": True,
    },
    "qiniu": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "thinking-type",
        "supports_reasoning_effort": True,
    },
    "requesty": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "openai",
        "supports_reasoning_effort": True,
    },
    "runcrate": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "openai",
        "supports_reasoning_effort": True,
    },
    "siliconflow": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "enable-thinking",
        "thinking_budget_field": "thinking_budget",
        "supports_reasoning_effort": True,
        "prompt_cache_accounting": True,
    },
    "volcengine": {
        "thinking_format": "thinking-type",
        "supports_reasoning_effort": True,
        "prompt_cache_accounting": True,
    },
    "weknoracloud": {
        "supports_multi_content": False,
        "prompt_cache_accounting": False,
    },
    "zhipu": {
        "max_tokens_field": "max_tokens",
        "thinking_format": "thinking-type",
        "supports_reasoning_effort": True,
        "prompt_cache_accounting": True,
        "tool_choice_modes": ("auto",),
    },
}
_EMBEDDINGS_COMPAT = {
    "aliyun": {"send_encoding_format": True, "dimensions_field": "dimensions"},
    "azure_openai": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
    },
    "gemini": {"dimensions_field": "outputDimensionality"},
    "generic": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
        "accepts_truncate_prompt_tokens": True,
        "image_format": "messages",
    },
    "gpustack": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
        "accepts_truncate_prompt_tokens": True,
    },
    "jina": {
        "dimensions_field": "dimensions",
        "truncate_field": "truncate",
        "truncate_value": "true",
        "image_field": "image",
        "max_image_bytes": 5_000_000,
    },
    "litellm": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
    },
    "novita": {"send_encoding_format": True},
    "nvidia": {
        "send_encoding_format": True,
        "input_type_field": "input_type",
        "input_type_values": MappingProxyType(
            {"document": "passage", "query": "query"}
        ),
        "truncate_field": "truncate",
        "truncate_value": "END",
    },
    "openai": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
        "max_batch_size": 2048,
    },
    "openrouter": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
    },
    "qianfan": {"send_encoding_format": True, "max_batch_size": 16},
    "requesty": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
    },
    "runcrate": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
    },
    "siliconflow": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
        "max_batch_size": 32,
    },
    "volcengine": {
        "send_encoding_format": True,
        "dimensions_field": "dimensions",
        "max_batch_size": 1,
    },
    "weknoracloud": {
        "path": "/api/v1/embeddings",
        "dimensions_field": "dimensions",
        "request_timeout_seconds": 60,
    },
    "zhipu": {"dimensions_field": "dimensions"},
}
_RERANK_COMPAT = {
    "aliyun": {"send_return_documents": True, "max_documents": 500},
    "cohere": {"max_documents": 1000},
    "generic": {"accepts_truncate_prompt_tokens": True},
    "gpustack": {
        "accepts_truncate_prompt_tokens": True,
        "score_scale": "logit",
    },
    "huggingface_tei": {"max_documents": 32},
    "jina": {"send_return_documents": True, "image_field": "image"},
    "lkeap": {
        "max_documents": 60,
        "max_request_chars": 2000,
        "max_concurrency": 1,
    },
    "nvidia": {
        "score_scale": "logit",
        "truncate": "END",
        "max_documents": 512,
        "max_image_batch_size": 512,
        "image_mime_types": (
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
            "image/bmp",
            "image/tiff",
        ),
    },
    "qianfan": {
        "max_documents": 64,
        "max_query_chars": 1600,
        "max_document_chars": 4096,
    },
    "volcengine": {"max_documents": 200, "max_concurrency": 4},
    "weknoracloud": {"path": "/api/v1/rerank", "request_timeout_seconds": 60},
    "zhipu": {
        "send_return_documents": True,
        "max_documents": 128,
        "max_query_chars": 4096,
        "max_document_chars": 4096,
    },
}
_TRANSCRIPTIONS_COMPAT = {
    "generic": {"language_param": "form"},
    "gpustack": {"language_param": "form"},
    "mimo": {
        "max_encoded_bytes": 10 << 20,
        "formats": ("wav", "mp3"),
        "language_param": "asr_options",
    },
    "minimax": {
        "path": "/speech_to_text",
        "max_file_bytes": 50 << 20,
        "formats": ("wav", "aiff", "flac", "m4a", "mp3", "aac", "opus", "ogg"),
        "language_param": "header",
    },
    "openai": {
        "max_file_bytes": 25 << 20,
        "formats": (
            "flac",
            "mp3",
            "mp4",
            "mpeg",
            "mpga",
            "m4a",
            "ogg",
            "wav",
            "webm",
        ),
        "language_param": "form",
    },
    "openrouter": {"max_file_bytes": 25 << 20, "language_param": "form"},
    "requesty": {
        "max_file_bytes": 32 << 20,
        "formats": (
            "flac",
            "mp3",
            "mp4",
            "mpeg",
            "mpga",
            "m4a",
            "ogg",
            "wav",
            "webm",
        ),
        "language_param": "form",
    },
    "siliconflow": {"max_file_bytes": 50 << 20},
    "zhipu": {"max_file_bytes": 25 << 20, "formats": ("wav", "mp3")},
}
_STATIC_HEADERS = {"pinecone": {"X-Pinecone-Api-Version": "2026-07"}}
_ENDPOINT_HOOKS = {
    "aliyun": _aliyun_endpoint,
    "azure_openai": _azure_openai_endpoint,
    "volcengine": _volcengine_endpoint,
    "weknoracloud": _weknoracloud_endpoint,
}

BUILTIN_PROVIDERS = MappingProxyType(
    {
        provider_id: replace(
            provider,
            thinking_levels=MappingProxyType(_THINKING_LEVELS.get(provider_id, {})),
            openai_completions_compat=MappingProxyType(
                _OPENAI_COMPLETIONS_COMPAT.get(provider_id, {})
            ),
            embeddings_compat=MappingProxyType(_EMBEDDINGS_COMPAT.get(provider_id, {})),
            rerank_compat=MappingProxyType(_RERANK_COMPAT.get(provider_id, {})),
            transcriptions_compat=MappingProxyType(
                _TRANSCRIPTIONS_COMPAT.get(provider_id, {})
            ),
            headers=MappingProxyType(_STATIC_HEADERS.get(provider_id, {})),
            default_base_urls=MappingProxyType(_BASE_URLS.get(provider_id, {})),
            rerank_api=_PROTOCOL_DEFAULTS.get(provider_id, {}).get(
                "rerank_api",
                "cohere-rerank" if "Rerank" in provider.model_types else "",
            ),
            embedding_api=_PROTOCOL_DEFAULTS.get(provider_id, {}).get(
                "embedding_api",
                "openai-embeddings" if "Embedding" in provider.model_types else "",
            ),
            transcription_api=_PROTOCOL_DEFAULTS.get(provider_id, {}).get(
                "transcription_api",
                "openai-transcriptions" if "ASR" in provider.model_types else "",
            ),
            endpoint_hook=_ENDPOINT_HOOKS.get(provider_id),
            prefer_first_party_responses=provider_id == "openai",
        )
        for provider_id, provider in BUILTIN_PROVIDERS.items()
    }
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
    "CredentialLabelDefinition",
    "EndpointRequest",
    "EndpointRoute",
    "ExtraFieldDefinition",
    "ExtraFieldOption",
    "ProviderConfig",
    "ProviderDefinition",
    "detect_provider",
    "get_provider",
    "list_providers",
]
