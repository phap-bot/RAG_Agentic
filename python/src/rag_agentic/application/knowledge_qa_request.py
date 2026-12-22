"""Build the resolved chat state used by one KnowledgeQA pipeline run.

This ports the setup portion of ``sessionService.KnowledgeQA``. Session
leases, turn persistence, and HTTP validation stay in the session boundary;
scope, model, retrieval tenant, target construction, and per-agent runtime
overrides are assembled here before pipeline planning.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_model_selection import (
    ChatModelRequestPolicy,
    KnowledgeQASelectionAccess,
    KnowledgeQASelectionModelService,
    resolve_chat_model_for_knowledge_qa,
)
from rag_agentic.application.knowledge_search_access import TenantAPIKeySearchScope
from rag_agentic.application.knowledge_scope_resolution import (
    KnowledgeScopeAccess,
    KnowledgeScopeRequest,
    resolve_knowledge_scope,
)
from rag_agentic.application.knowledge_search_targets import KnowledgeSearchTargetBuilder
from rag_agentic.models.api import parse_reasoning_effort, reasoning_effort_enabled
from rag_agentic.models.memory import MemoryScope


class RerankModelResolver(Protocol):
    def __call__(self, current_model_id: str, retrieval_config: Any = None) -> str: ...


class AgentPromptResolver(Protocol):
    def __call__(self, agent: Mapping[str, Any]) -> tuple[str, str]: ...


class WebSearchProviderResolver(Protocol):
    def __call__(self, tenant_id: int) -> str: ...


@dataclass(frozen=True, slots=True)
class KnowledgeQASetupSettings:
    """Workspace conversation defaults copied into each chat request."""

    max_rounds: int = 0
    vector_threshold: float = 0.0
    keyword_threshold: float = 0.0
    embedding_top_k: int = 0
    rerank_top_k: int = 0
    rerank_threshold: float = 0.0
    fallback_strategy: str = ""
    fallback_response: str = ""
    fallback_prompt: str = ""
    enable_rewrite: bool = False
    enable_query_expansion: bool = False
    rewrite_prompt_system: str = ""
    rewrite_prompt_user: str = ""
    summary_config: Mapping[str, Any] = field(default_factory=dict)
    tenant_web_search_config: Mapping[str, Any] | None = None
    retrieval_config: Any = None


@dataclass(frozen=True, slots=True)
class KnowledgeQASetupRequest:
    """Inputs already parsed by the transport/session boundary."""

    scope: KnowledgeScopeRequest
    model_policy: ChatModelRequestPolicy
    session_id: str
    session_tenant_id: int
    session_owner_id: str
    query: str
    request_id: str = ""
    assistant_message_id: str = ""
    user_message_id: str = ""
    effective_tenant_id: int = 0
    model_tenant_id: int = 0
    web_search_requested: bool = False
    summary_reasoning_effort: str = ""
    image_urls: tuple[str, ...] = ()
    image_description: str = ""
    quoted_context: str = ""
    attachments: tuple[Any, ...] = ()
    language: str = ""
    event_bus: Any = None
    api_key_scope: TenantAPIKeySearchScope | None = None
    agent: Mapping[str, Any] | None = None
    # HTTP send may acquire the session sandbox lease before persisting turns.
    turn_lease_held: bool = False
    cancellation_event: Event | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeQASetupDependencies:
    scope_access: KnowledgeScopeAccess
    model_access: KnowledgeQASelectionAccess
    model_service: KnowledgeQASelectionModelService
    target_builder: KnowledgeSearchTargetBuilder
    resolve_rerank_model: RerankModelResolver | None = None
    resolve_agent_prompts: AgentPromptResolver | None = None
    resolve_default_web_search_provider: WebSearchProviderResolver | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeQABuildResult:
    chat_manage: ChatManage
    memory_enabled: bool | None = None


def resolve_retrieval_tenant_id(
    session_tenant_id: int,
    agent_tenant_id: int = 0,
    effective_tenant_id: int = 0,
) -> int:
    """Match Go's agent > effective context > session tenant precedence."""
    if agent_tenant_id:
        return agent_tenant_id
    if effective_tenant_id:
        return effective_tenant_id
    return session_tenant_id


def _agent_config(agent: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if agent is None:
        return None
    config = agent.get("config")
    return config if isinstance(config, Mapping) else {}


def _model_supports_vision(model: Mapping[str, Any] | None) -> bool:
    if model is None:
        return False
    parameters = model.get("parameters") or {}
    if isinstance(parameters, Mapping):
        return parameters.get("supports_vision") is True
    return getattr(parameters, "supports_vision", False) is True


def _effective_web_search_max_results(
    agent_config: Mapping[str, Any] | None,
    tenant_config: Mapping[str, Any] | None,
) -> int:
    # CustomAgent.EnsureDefaults materializes 5 before the service resolves it.
    if agent_config is not None:
        configured = int(agent_config.get("web_search_max_results") or 0)
        return configured if configured > 0 else 5
    configured = int((tenant_config or {}).get("max_results") or 0)
    return configured if configured > 0 else 10


def _normalized_agent_config(
    source: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if source is None:
        return None
    config = dict(source)
    # Match the defaults materialized by CustomAgent.EnsureDefaults before
    # applyAgentOverridesToChatManage reads the config.
    config.setdefault("temperature", 0.0)
    if float(config.get("temperature") or 0) < 0:
        config["temperature"] = 0.7
    for name, default in (
        ("history_turns", 5),
        ("embedding_top_k", 10),
        ("keyword_threshold", 0.3),
        ("vector_threshold", 0.5),
        ("rerank_top_k", 5),
        ("web_search_max_results", 5),
    ):
        if not config.get(name):
            config[name] = default
    if not config.get("fallback_strategy"):
        config["fallback_strategy"] = "model"
    if config.get("agent_mode") == "smart-reasoning":
        config["multi_turn_enabled"] = True

    effort = str(config.get("reasoning_effort") or "")
    if effort:
        level, valid = parse_reasoning_effort(effort)
        if valid and level:
            config["thinking"] = reasoning_effort_enabled(level)
    if config.get("thinking") is None:
        config["thinking"] = False
    if config.get("citation_enabled") is None:
        config["citation_enabled"] = True
    return config


def _set_summary_value(summary: Any, name: str, value: Any) -> None:
    if isinstance(summary, dict):
        summary[name] = value
    else:
        setattr(summary, name, value)


def _apply_agent_overrides(
    chat: ChatManage,
    agent: Mapping[str, Any] | None,
    *,
    resolve_prompts: AgentPromptResolver | None,
) -> None:
    config = _normalized_agent_config(_agent_config(agent))
    if config is None:
        return

    system_prompt = str(config.get("system_prompt") or "")
    context_template = str(config.get("context_template") or "")
    if resolve_prompts is not None and agent is not None:
        resolved_prompt, resolved_context = resolve_prompts(agent)
        system_prompt = resolved_prompt or system_prompt
        context_template = resolved_context or context_template
    if system_prompt:
        _set_summary_value(chat.summary_config, "prompt", system_prompt)
    if context_template:
        _set_summary_value(chat.summary_config, "context_template", context_template)

    if float(config.get("temperature", 0)) >= 0:
        _set_summary_value(chat.summary_config, "temperature", config["temperature"])
    if int(config.get("max_completion_tokens") or 0) > 0:
        _set_summary_value(
            chat.summary_config, "max_completion_tokens", config["max_completion_tokens"]
        )
    _set_summary_value(chat.summary_config, "thinking", config["thinking"])
    _set_summary_value(
        chat.summary_config, "reasoning_effort", str(config.get("reasoning_effort") or "")
    )
    chat.citation_enabled = config["citation_enabled"]

    for config_name, field_name in (
        ("embedding_top_k", "embedding_top_k"),
        ("keyword_threshold", "keyword_threshold"),
        ("vector_threshold", "vector_threshold"),
        ("rerank_top_k", "rerank_top_k"),
    ):
        value = config.get(config_name) or 0
        if value > 0:
            setattr(chat, field_name, value)
    chat.rerank_threshold = float(config.get("rerank_threshold") or 0)
    if config.get("rerank_model_id"):
        chat.rerank_model_id = str(config["rerank_model_id"])
    chat.enable_rewrite = bool(config.get("enable_rewrite"))
    chat.enable_query_expansion = bool(config.get("enable_query_expansion"))
    for config_name, field_name in (
        ("rewrite_prompt_system", "rewrite_prompt_system"),
        ("rewrite_prompt_user", "rewrite_prompt_user"),
        ("query_understand_model_id", "query_understand_model_id"),
        ("fallback_response", "fallback_response"),
        ("fallback_prompt", "fallback_prompt"),
    ):
        if config.get(config_name):
            setattr(chat, field_name, str(config[config_name]))
    if config.get("fallback_strategy"):
        chat.fallback_strategy = str(config["fallback_strategy"])
    history_turns = int(config.get("history_turns") or 0)
    if history_turns > 0:
        chat.max_rounds = history_turns
    if not config.get("multi_turn_enabled", False):
        chat.max_rounds = 0
    chat.faq_priority_enabled = bool(config.get("faq_priority_enabled"))
    chat.faq_direct_answer_threshold = float(
        config.get("faq_direct_answer_threshold") or 0
    )
    chat.faq_score_boost = float(config.get("faq_score_boost") or 0)
    chat.data_analysis_enabled = bool(config.get("data_analysis_enabled"))
    intents = config.get("intent_prompts")
    if isinstance(intents, Mapping) and intents:
        chat.intent_prompt_overrides = dict(intents)


def build_knowledge_qa_chat_manage(
    request: KnowledgeQASetupRequest,
    settings: KnowledgeQASetupSettings,
    dependencies: KnowledgeQASetupDependencies,
) -> KnowledgeQABuildResult:
    """Resolve a QA request and construct its pipeline state in Go order."""
    scope = resolve_knowledge_scope(
        request.scope,
        access=dependencies.scope_access,
        api_key_scope=request.api_key_scope,
    )
    model = resolve_chat_model_for_knowledge_qa(
        request.model_tenant_id,
        scope.knowledge_base_ids,
        scope.knowledge_ids,
        request.model_policy,
        access=dependencies.model_access,
        model_service=dependencies.model_service,
    )
    agent_config = _agent_config(request.agent)
    agent_tenant_id = int((request.agent or {}).get("tenant_id") or 0)
    retrieval_tenant_id = resolve_retrieval_tenant_id(
        request.session_tenant_id,
        agent_tenant_id,
        request.effective_tenant_id,
    )
    targets = dependencies.target_builder.build(
        retrieval_tenant_id,
        scope.knowledge_base_ids,
        scope.knowledge_ids,
        scope.tag_scopes,
    )

    try:
        model_info = dependencies.model_service.get_model_by_id(model.tenant_id, model.model_id)
    except Exception:
        model_info = None
    web_enabled = request.web_search_requested
    if agent_config is not None:
        web_enabled = web_enabled and bool(agent_config.get("web_search_enabled"))
    provider_id = str((agent_config or {}).get("web_search_provider_id") or "")
    if not provider_id and dependencies.resolve_default_web_search_provider is not None:
        try:
            provider_id = dependencies.resolve_default_web_search_provider(
                retrieval_tenant_id
            )
        except Exception:
            provider_id = ""

    summary = dict(settings.summary_config)
    if not settings.fallback_strategy:
        fallback_strategy = "fixed"
    else:
        fallback_strategy = settings.fallback_strategy
    agent_memory_enabled = None
    if agent_config is not None and "memory_enabled" in agent_config:
        value = agent_config.get("memory_enabled")
        agent_memory_enabled = value if isinstance(value, bool) else None

    chat = ChatManage(
        query=request.query,
        session_id=request.session_id,
        user_id=request.session_owner_id,
        memory_scope=MemoryScope(request.session_tenant_id, request.session_owner_id),
        max_rounds=settings.max_rounds,
        knowledge_base_ids=list(scope.knowledge_base_ids),
        knowledge_ids=list(scope.knowledge_ids),
        search_targets=list(targets),
        vector_threshold=settings.vector_threshold,
        keyword_threshold=settings.keyword_threshold,
        embedding_top_k=settings.embedding_top_k,
        rerank_top_k=settings.rerank_top_k,
        rerank_threshold=settings.rerank_threshold,
        chat_model_id=model.model_id,
        chat_model_tenant_id=model.tenant_id,
        summary_config=summary,
        fallback_strategy=fallback_strategy,
        fallback_response=settings.fallback_response,
        fallback_prompt=settings.fallback_prompt,
        enable_rewrite=settings.enable_rewrite,
        enable_query_expansion=settings.enable_query_expansion,
        rewrite_prompt_system=settings.rewrite_prompt_system,
        rewrite_prompt_user=settings.rewrite_prompt_user,
        web_search_enabled=web_enabled,
        web_search_provider_id=provider_id,
        web_search_max_results=_effective_web_search_max_results(
            agent_config, settings.tenant_web_search_config
        ),
        web_fetch_enabled=bool(agent_config and agent_config.get("web_fetch_enabled")),
        web_fetch_top_n=(
            int(agent_config.get("web_fetch_top_n") or 0)
            if agent_config and int(agent_config.get("web_fetch_top_n") or 0) > 0
            else 3
        ),
        tenant_id=retrieval_tenant_id,
        images=list(request.image_urls),
        vlm_model_id=str(agent_config.get("vlm_model_id") or "") if agent_config else "",
        chat_model_supports_vision=_model_supports_vision(model_info),
        attachments=list(request.attachments),
        language=request.language,
        rewrite_query=request.query,
        image_description=request.image_description,
        quoted_context=request.quoted_context,
        event_bus=request.event_bus,
        message_id=request.assistant_message_id,
        user_message_id=request.user_message_id,
        cancellation_event=request.cancellation_event,
    )
    _apply_agent_overrides(
        chat,
        request.agent,
        resolve_prompts=dependencies.resolve_agent_prompts,
    )

    if request.summary_reasoning_effort:
        effort, valid = parse_reasoning_effort(request.summary_reasoning_effort)
        if valid and effort:
            _set_summary_value(chat.summary_config, "thinking", reasoning_effort_enabled(effort))
            _set_summary_value(chat.summary_config, "reasoning_effort", effort)

    if dependencies.resolve_rerank_model is not None:
        try:
            chat.rerank_model_id = dependencies.resolve_rerank_model(
                chat.rerank_model_id, settings.retrieval_config
            )
        except Exception:
            chat.rerank_model_id = ""

    return KnowledgeQABuildResult(chat, agent_memory_enabled)


__all__ = [
    "KnowledgeQABuildResult",
    "KnowledgeQASetupDependencies",
    "KnowledgeQASetupRequest",
    "KnowledgeQASetupSettings",
    "build_knowledge_qa_chat_manage",
    "resolve_retrieval_tenant_id",
]
