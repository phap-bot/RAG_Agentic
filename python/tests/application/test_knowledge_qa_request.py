from rag_agentic.application.chat_model_selection import ChatModelRequestPolicy
from rag_agentic.application.knowledge_scope_resolution import KnowledgeScopeRequest
from rag_agentic.application.knowledge_qa_request import (
    KnowledgeQASetupDependencies,
    KnowledgeQASetupRequest,
    KnowledgeQASetupSettings,
    build_knowledge_qa_chat_manage,
    resolve_retrieval_tenant_id,
)
from rag_agentic.models.memory import MemoryScope


class ScopeAccess:
    def resolve_agent_knowledge_base_ids(self, agent, session_tenant_id):
        return ("kb-agent",)

    def get_knowledge_batch(self, tenant_id, knowledge_ids):
        return ()


class ModelAccess:
    def get_knowledge_batch_with_shared_access(self, tenant_id, knowledge_ids):
        return ()

    def get_knowledge_base_by_id(self, knowledge_base_id):
        return None

    def can_read_knowledge_base(self, knowledge_base_id, owner_tenant_id):
        return False


class ModelService:
    def __init__(self):
        self.calls = []

    def get_model_by_id(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        return {
            "id": model_id,
            "type": "KnowledgeQA",
            "status": "active",
            "parameters": {"supports_vision": True},
        }

    def list_models(self, tenant_id):
        return []


class TargetBuilder:
    def __init__(self):
        self.calls = []

    def build(self, retrieval_tenant_id, kb_ids, knowledge_ids, tag_scopes):
        self.calls.append((retrieval_tenant_id, tuple(kb_ids), tuple(knowledge_ids), tuple(tag_scopes)))
        return ()


def _dependencies():
    models = ModelService()
    targets = TargetBuilder()
    dependencies = KnowledgeQASetupDependencies(
        scope_access=ScopeAccess(),
        model_access=ModelAccess(),
        model_service=models,
        target_builder=targets,
        resolve_rerank_model=lambda current, _config: current or "tenant-rerank",
        resolve_default_web_search_provider=lambda tenant_id: f"provider-{tenant_id}",
    )
    return dependencies, models, targets


def test_retrieval_tenant_precedence_matches_agent_context_session_order():
    assert resolve_retrieval_tenant_id(3, 8, 9) == 8
    assert resolve_retrieval_tenant_id(3, 0, 9) == 9
    assert resolve_retrieval_tenant_id(3, 0, 0) == 3


def test_factory_resolves_scope_model_targets_and_chat_state_in_order():
    dependencies, models, targets = _dependencies()
    settings = KnowledgeQASetupSettings(
        max_rounds=6,
        vector_threshold=0.2,
        keyword_threshold=0.1,
        embedding_top_k=15,
        rerank_top_k=7,
        rerank_threshold=0.4,
        fallback_response="workspace fallback",
        summary_config={"prompt": "workspace prompt", "temperature": 0.3},
        tenant_web_search_config={"max_results": 12},
    )
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(
            knowledge_base_ids=("kb-1",),
            session_tenant_id=4,
        ),
        model_policy=ChatModelRequestPolicy(request_model_id="chat-model"),
        session_id="session-1",
        session_tenant_id=4,
        effective_tenant_id=9,
        model_tenant_id=9,
        session_owner_id="owner-1",
        query="question",
        assistant_message_id="assistant-1",
        user_message_id="user-message-1",
        image_urls=("https://image",),
        image_description="image text",
        quoted_context="quote",
        attachments=({"name": "context.txt"},),
        web_search_requested=True,
        language="English",
    )

    result = build_knowledge_qa_chat_manage(request, settings, dependencies)
    chat = result.chat_manage

    assert chat.knowledge_base_ids == ["kb-1"]
    assert chat.chat_model_id == "chat-model"
    assert chat.chat_model_tenant_id == 9
    assert chat.chat_model_supports_vision
    assert chat.tenant_id == 9
    assert chat.memory_scope == MemoryScope(4, "owner-1")
    assert targets.calls == [(9, ("kb-1",), (), ())]
    assert models.calls == [(9, "chat-model"), (9, "chat-model")]
    assert chat.max_rounds == 6
    assert chat.fallback_strategy == "fixed"
    assert chat.rerank_model_id == "tenant-rerank"
    assert chat.web_search_enabled
    assert chat.web_search_provider_id == "provider-9"
    assert chat.web_search_max_results == 12
    assert chat.rewrite_query == "question"
    assert chat.image_description == "image text"
    assert chat.quoted_context == "quote"
    assert chat.images == ["https://image"]
    assert chat.attachments == [{"name": "context.txt"}]
    assert chat.event_bus is None
    assert chat.message_id == "assistant-1"
    assert chat.user_message_id == "user-message-1"
    assert chat.language == "English"
    assert settings.summary_config == {"prompt": "workspace prompt", "temperature": 0.3}
    assert chat.summary_config is not settings.summary_config


def test_agent_overrides_and_request_reasoning_effort_follow_go_precedence():
    dependencies, _, targets = _dependencies()
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(),
        model_policy=ChatModelRequestPolicy(
            agent_id="custom-1", agent_model_id="agent-model"
        ),
        session_id="s",
        session_tenant_id=2,
        model_tenant_id=2,
        session_owner_id="u",
        query="q",
        summary_reasoning_effort="high",
        agent={
            "tenant_id": 20,
            "config": {
                "temperature": 0.7,
                "model_id": "agent-model",
                "system_prompt": "saved prompt",
                "multi_turn_enabled": True,
                "history_turns": 4,
                "web_search_enabled": True,
                "web_search_max_results": 3,
                "web_fetch_enabled": True,
                "web_fetch_top_n": 2,
                "embedding_top_k": 25,
                "keyword_threshold": 0.6,
                "vector_threshold": 0.7,
                "rerank_top_k": 8,
                "rerank_threshold": 0.9,
                "rerank_model_id": "agent-rerank",
                "enable_rewrite": True,
                "enable_query_expansion": True,
                "rewrite_prompt_system": "rewrite system",
                "query_understand_model_id": "understand-model",
                "fallback_strategy": "model",
                "fallback_prompt": "agent fallback prompt",
                "faq_priority_enabled": True,
                "faq_direct_answer_threshold": 0.8,
                "faq_score_boost": 1.5,
                "data_analysis_enabled": True,
                "intent_prompts": {"greeting": "hello"},
                "citation_enabled": False,
                "thinking": False,
                "reasoning_effort": "off",
                "memory_enabled": False,
                "web_search_provider_id": "agent-provider",
            },
        },
    )
    settings = KnowledgeQASetupSettings(
        max_rounds=9,
        summary_config={"prompt": "base", "thinking": True, "reasoning_effort": "auto"},
    )
    dependencies = KnowledgeQASetupDependencies(
        dependencies.scope_access,
        dependencies.model_access,
        dependencies.model_service,
        targets,
        resolve_rerank_model=lambda current, _config: current or "tenant-rerank",
        resolve_agent_prompts=lambda _agent: ("resolved prompt", "resolved context"),
    )

    result = build_knowledge_qa_chat_manage(request, settings, dependencies)
    chat = result.chat_manage

    assert chat.tenant_id == 20
    assert chat.max_rounds == 4
    assert chat.summary_config["prompt"] == "resolved prompt"
    assert chat.summary_config["context_template"] == "resolved context"
    assert chat.summary_config["thinking"] is True
    assert chat.summary_config["reasoning_effort"] == "high"
    assert chat.citation_enabled is False
    assert chat.embedding_top_k == 25
    assert chat.vector_threshold == 0.7
    assert chat.keyword_threshold == 0.6
    assert chat.rerank_top_k == 8
    assert chat.rerank_threshold == 0.9
    assert chat.rerank_model_id == "agent-rerank"
    assert chat.enable_rewrite and chat.enable_query_expansion
    assert chat.query_understand_model_id == "understand-model"
    assert chat.fallback_strategy == "model"
    assert chat.fallback_prompt == "agent fallback prompt"
    assert chat.web_search_provider_id == "agent-provider"
    assert chat.web_search_max_results == 3
    assert chat.web_fetch_enabled and chat.web_fetch_top_n == 2
    assert chat.faq_priority_enabled
    assert chat.faq_direct_answer_threshold == 0.8
    assert chat.faq_score_boost == 1.5
    assert chat.data_analysis_enabled
    assert chat.intent_prompt_overrides == {"greeting": "hello"}
    assert result.memory_enabled is False


def test_shared_agent_cannot_turn_on_web_search_disabled_by_agent():
    dependencies, _, _ = _dependencies()
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(),
        model_policy=ChatModelRequestPolicy(request_model_id="chat-model"),
        session_id="s",
        session_tenant_id=1,
        model_tenant_id=1,
        session_owner_id="u",
        query="q",
        web_search_requested=True,
        agent={"tenant_id": 1, "config": {"web_search_enabled": False}},
    )
    result = build_knowledge_qa_chat_manage(
        request,
        KnowledgeQASetupSettings(),
        dependencies,
    )
    assert result.chat_manage.web_search_enabled is False
    assert result.chat_manage.web_search_provider_id == "provider-1"


def test_agent_creation_defaults_are_materialized_before_chat_overrides():
    dependencies, _, _ = _dependencies()
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(),
        model_policy=ChatModelRequestPolicy(request_model_id="chat-model"),
        session_id="s",
        session_tenant_id=2,
        model_tenant_id=2,
        session_owner_id="u",
        query="q",
        agent={"tenant_id": 2, "config": {"agent_mode": "smart-reasoning", "temperature": -1}},
    )
    result = build_knowledge_qa_chat_manage(
        request,
        KnowledgeQASetupSettings(max_rounds=9, summary_config={"temperature": 0.25}),
        dependencies,
    )
    chat = result.chat_manage

    assert chat.summary_config["temperature"] == 0.7
    assert chat.summary_config["thinking"] is False
    assert chat.citation_enabled is True
    assert chat.max_rounds == 5
    assert chat.embedding_top_k == 10
    assert chat.keyword_threshold == 0.3
    assert chat.vector_threshold == 0.5
    assert chat.rerank_top_k == 5
    assert chat.fallback_strategy == "model"
    assert chat.web_search_max_results == 5
