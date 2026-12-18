import pytest

from rag_agentic.application.knowledge_search_access import TenantAPIKeySearchScope
from rag_agentic.application.knowledge_scope_resolution import (
    AgentKnowledgeScope,
    KnowledgeScopeRequest,
    KnowledgeTargetNotAllowedError,
    TagKnowledgeScope,
    resolve_knowledge_scope,
)


class ScopeAccess:
    def __init__(self, agent_kb_ids=(), knowledge_rows=(), *, knowledge_error=None):
        self.agent_kb_ids = tuple(agent_kb_ids)
        self.knowledge_rows = list(knowledge_rows)
        self.knowledge_error = knowledge_error
        self.agent_calls = []
        self.knowledge_calls = []

    def resolve_agent_knowledge_base_ids(self, agent, session_tenant_id):
        self.agent_calls.append((agent, session_tenant_id))
        return self.agent_kb_ids

    def get_knowledge_batch(self, tenant_id, knowledge_ids):
        self.knowledge_calls.append((tenant_id, tuple(knowledge_ids)))
        if self.knowledge_error is not None:
            raise self.knowledge_error
        return self.knowledge_rows


def test_explicit_request_targets_take_precedence_without_an_agent():
    access = ScopeAccess()
    request = KnowledgeScopeRequest(
        knowledge_base_ids=("kb-1",),
        knowledge_ids=("doc-1",),
        tag_scopes=(TagKnowledgeScope("kb-1", ("tag-1",)),),
    )

    resolved = resolve_knowledge_scope(request, access=access)

    assert resolved.knowledge_base_ids == ("kb-1",)
    assert resolved.knowledge_ids == ("doc-1",)
    assert resolved.tag_scopes == (TagKnowledgeScope("kb-1", ("tag-1",)),)
    assert access.agent_calls == []


def test_shared_agent_restricts_kb_document_and_tag_mentions_to_agent_scope():
    agent = AgentKnowledgeScope(
        tenant_id=20,
        selection_mode="selected",
        knowledge_base_ids=("kb-allowed",),
    )
    access = ScopeAccess(
        agent_kb_ids=("kb-allowed",),
        knowledge_rows=[
            {"id": "doc-allowed", "knowledge_base_id": "kb-allowed"},
            {"id": "doc-outside", "knowledge_base_id": "kb-outside"},
        ],
    )

    resolved = resolve_knowledge_scope(
        KnowledgeScopeRequest(
            knowledge_base_ids=("kb-allowed", "kb-outside"),
            knowledge_ids=("doc-allowed", "doc-outside"),
            tag_scopes=(
                TagKnowledgeScope("kb-allowed", ("tag-a",)),
                TagKnowledgeScope("kb-outside", ("tag-b",)),
            ),
            agent=agent,
            session_tenant_id=10,
        ),
        access=access,
    )

    assert resolved.knowledge_base_ids == ("kb-allowed",)
    assert resolved.knowledge_ids == ("doc-allowed",)
    assert resolved.tag_scopes == (TagKnowledgeScope("kb-allowed", ("tag-a",)),)
    assert access.agent_calls == [(agent, 10)]
    assert access.knowledge_calls == [(20, ("doc-allowed", "doc-outside"))]


def test_failed_shared_document_validation_blocks_all_document_mentions():
    agent = AgentKnowledgeScope(tenant_id=20)
    access = ScopeAccess(
        agent_kb_ids=("kb-allowed",), knowledge_error=RuntimeError("database offline")
    )

    resolved = resolve_knowledge_scope(
        KnowledgeScopeRequest(
            knowledge_ids=("doc-1", "doc-2"),
            agent=agent,
            session_tenant_id=10,
        ),
        access=access,
    )

    assert resolved.knowledge_ids == ()
    assert resolved.knowledge_base_ids == ()


def test_tag_only_mention_is_explicit_and_does_not_add_agent_default_kbs():
    agent = AgentKnowledgeScope(tenant_id=20)
    access = ScopeAccess(agent_kb_ids=("kb-default", "kb-tagged"))

    resolved = resolve_knowledge_scope(
        KnowledgeScopeRequest(
            tag_scopes=(TagKnowledgeScope("kb-tagged", ("tag-1",)),),
            agent=agent,
            session_tenant_id=10,
        ),
        access=access,
    )

    assert resolved.knowledge_base_ids == ()
    assert resolved.tag_scopes == (TagKnowledgeScope("kb-tagged", ("tag-1",)),)
    assert access.agent_calls == [(agent, 10)]


def test_retrieve_only_when_mentioned_uses_only_an_allowed_question_origin():
    agent = AgentKnowledgeScope(tenant_id=20, retrieve_only_when_mentioned=True)
    access = ScopeAccess(agent_kb_ids=("kb-allowed",))

    selected = resolve_knowledge_scope(
        KnowledgeScopeRequest(
            agent=agent,
            session_tenant_id=10,
            question_origin_knowledge_base_id=" kb-allowed ",
        ),
        access=access,
    )
    denied = resolve_knowledge_scope(
        KnowledgeScopeRequest(
            agent=agent,
            session_tenant_id=10,
            question_origin_knowledge_base_id="kb-outside",
        ),
        access=access,
    )

    assert selected.knowledge_base_ids == ("kb-allowed",)
    assert denied.knowledge_base_ids == ()
    assert access.agent_calls == [(agent, 10), (agent, 10)]


def test_agent_default_selection_delegates_resolved_mode_and_tenant_scope():
    agent = AgentKnowledgeScope(
        tenant_id=20,
        selection_mode="all",
        agent_mode="quick-answer",
        allowed_tools=("wiki_search",),
    )
    access = ScopeAccess(agent_kb_ids=("kb-vector", "kb-wiki"))

    resolved = resolve_knowledge_scope(
        KnowledgeScopeRequest(agent=agent, session_tenant_id=10),
        access=access,
    )

    assert resolved.knowledge_base_ids == ("kb-vector", "kb-wiki")
    assert access.agent_calls == [(agent, 10)]


def test_api_key_rejects_explicit_kb_ids_outside_its_allow_list():
    with pytest.raises(KnowledgeTargetNotAllowedError, match="one or more knowledge bases"):
        resolve_knowledge_scope(
            KnowledgeScopeRequest(knowledge_base_ids=("kb-allowed", "kb-other")),
            access=ScopeAccess(),
            api_key_scope=TenantAPIKeySearchScope(("kb-allowed",)),
        )


def test_api_key_rejects_document_ids_without_a_verified_kb_binding():
    with pytest.raises(KnowledgeTargetNotAllowedError, match="knowledge_ids"):
        resolve_knowledge_scope(
            KnowledgeScopeRequest(knowledge_ids=("doc-1",)),
            access=ScopeAccess(),
            api_key_scope=TenantAPIKeySearchScope(("kb-allowed",)),
        )


def test_api_key_intersects_implicit_agent_defaults_but_preserves_allowed_mentions():
    agent = AgentKnowledgeScope(tenant_id=20)
    api_scope = TenantAPIKeySearchScope(("kb-allowed",))
    access = ScopeAccess(agent_kb_ids=("kb-allowed", "kb-other"))

    implicit = resolve_knowledge_scope(
        KnowledgeScopeRequest(agent=agent, session_tenant_id=20),
        access=access,
        api_key_scope=api_scope,
    )
    explicit = resolve_knowledge_scope(
        KnowledgeScopeRequest(knowledge_base_ids=("kb-allowed",)),
        access=access,
        api_key_scope=api_scope,
    )

    assert implicit.knowledge_base_ids == ("kb-allowed",)
    assert explicit.knowledge_base_ids == ("kb-allowed",)


def test_question_origin_requires_a_resolved_session_context():
    agent = AgentKnowledgeScope(tenant_id=20, retrieve_only_when_mentioned=True)
    access = ScopeAccess(agent_kb_ids=("kb-origin",))

    resolved = resolve_knowledge_scope(
        KnowledgeScopeRequest(
            agent=agent,
            question_origin_knowledge_base_id="kb-origin",
        ),
        access=access,
    )

    assert resolved.knowledge_base_ids == ()
    assert access.agent_calls == []
