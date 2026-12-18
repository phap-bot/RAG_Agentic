import pytest

from rag_agentic.application.chat_model_selection import (
    ChatModelRequestPolicy,
    NoChatModelAvailableError,
    resolve_chat_model_for_knowledge_qa,
    select_chat_model_for_scope,
)


class SelectionAccess:
    def __init__(self, knowledge_bases=None, knowledge_rows=(), readable=()):
        self.knowledge_bases = knowledge_bases or {}
        self.knowledge_rows = list(knowledge_rows)
        self.readable = set(readable)
        self.knowledge_batch_calls = []
        self.kb_calls = []
        self.permission_calls = []

    def get_knowledge_batch_with_shared_access(self, tenant_id, knowledge_ids):
        self.knowledge_batch_calls.append((tenant_id, tuple(knowledge_ids)))
        return self.knowledge_rows

    def get_knowledge_base_by_id(self, knowledge_base_id):
        self.kb_calls.append(knowledge_base_id)
        return self.knowledge_bases.get(knowledge_base_id)

    def can_read_knowledge_base(self, knowledge_base_id, owner_tenant_id):
        self.permission_calls.append((knowledge_base_id, owner_tenant_id))
        return knowledge_base_id in self.readable


class SelectionModels:
    def __init__(self, models_by_tenant=None, tenant_models=()):
        self.models_by_tenant = models_by_tenant or {}
        self.tenant_models = list(tenant_models)
        self.model_calls = []
        self.list_calls = []

    def get_model_by_id(self, tenant_id, model_id):
        self.model_calls.append((tenant_id, model_id))
        model = self.models_by_tenant.get((tenant_id, model_id))
        if model is None:
            raise LookupError(model_id)
        return model

    def list_models(self, tenant_id):
        self.list_calls.append(tenant_id)
        return self.tenant_models


def _kb(kb_id, tenant_id, summary_model_id=""):
    return {
        "id": kb_id,
        "tenant_id": tenant_id,
        "summary_model_id": summary_model_id,
    }


def test_prefers_first_readable_kb_with_remote_chat_model():
    access = SelectionAccess(
        knowledge_bases={
            "kb-local": _kb("kb-local", 8, "local-chat"),
            "kb-remote": _kb("kb-remote", 9, "remote-chat"),
        },
        readable={"kb-local", "kb-remote"},
    )
    models = SelectionModels(
        models_by_tenant={
            (8, "local-chat"): {"id": "local-chat", "source": "ollama"},
            (9, "remote-chat"): {"id": "remote-chat", "source": "remote"},
        }
    )

    selected = select_chat_model_for_scope(
        3,
        ["kb-local", "kb-remote"],
        [],
        access=access,
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("remote-chat", 9)
    assert models.model_calls == [(8, "local-chat"), (9, "remote-chat")]
    assert models.list_calls == []


def test_document_only_scope_derives_and_deduplicates_knowledge_bases():
    access = SelectionAccess(
        knowledge_bases={"kb-owner": _kb("kb-owner", 12, "owner-chat")},
        knowledge_rows=[
            {"knowledge_base_id": "kb-owner"},
            {"knowledge_base_id": "kb-owner"},
            {"knowledge_base_id": ""},
        ],
        readable={"kb-owner"},
    )
    models = SelectionModels(
        models_by_tenant={(12, "owner-chat"): {"source": "remote"}}
    )

    selected = select_chat_model_for_scope(
        3,
        [],
        ["doc-1", "doc-2"],
        access=access,
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("owner-chat", 12)
    assert access.knowledge_batch_calls == [(3, ("doc-1", "doc-2"))]
    assert access.kb_calls == ["kb-owner"]


def test_first_readable_kb_model_is_fallback_when_remote_models_are_unavailable():
    access = SelectionAccess(
        knowledge_bases={
            "kb-first": _kb("kb-first", 5, "local-model"),
            "kb-second": _kb("kb-second", 6, "remote-but-missing"),
        },
        readable={"kb-first", "kb-second"},
    )
    models = SelectionModels(
        models_by_tenant={(5, "local-model"): {"source": "local"}}
    )

    selected = select_chat_model_for_scope(
        3,
        ["kb-first", "kb-second"],
        [],
        access=access,
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("local-model", 5)


def test_unreadable_kb_cannot_select_its_model_and_workspace_default_is_used():
    access = SelectionAccess(
        knowledge_bases={"kb-private": _kb("kb-private", 99, "private-chat")},
        readable=set(),
    )
    models = SelectionModels(
        tenant_models=[
            {"id": "embedding", "type": "Embedding", "status": "active"},
            {
                "id": "workspace-chat",
                "type": "KnowledgeQA",
                "status": "active",
                "is_default": True,
            },
        ]
    )

    selected = select_chat_model_for_scope(
        3,
        ["kb-private"],
        [],
        access=access,
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("workspace-chat", 3)
    assert models.model_calls == []
    assert models.list_calls == [3]


def test_selector_raises_when_workspace_has_no_chat_model():
    with pytest.raises(NoChatModelAvailableError, match="no chat model ID available"):
        select_chat_model_for_scope(
            3,
            [],
            [],
            access=SelectionAccess(),
            model_service=SelectionModels(
                tenant_models=[
                    {"id": "embedding", "type": "Embedding", "status": "active"}
                ]
            ),
        )


def test_valid_request_override_wins_after_configured_agent_model_is_validated():
    access = SelectionAccess()
    models = SelectionModels(
        models_by_tenant={
            (3, "agent-chat"): {"id": "agent-chat", "type": "KnowledgeQA"},
            (3, "request-chat"): {"id": "request-chat", "type": "KnowledgeQA"},
        }
    )

    selected = resolve_chat_model_for_knowledge_qa(
        3,
        [],
        [],
        ChatModelRequestPolicy(
            request_model_id=" request-chat ",
            agent_id="agent-1",
            agent_model_id=" agent-chat ",
        ),
        access=access,
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("request-chat", 3)
    assert models.model_calls == [(3, "agent-chat"), (3, "request-chat")]


def test_invalid_request_override_falls_back_to_valid_agent_model():
    models = SelectionModels(
        models_by_tenant={(3, "agent-chat"): {"type": "KnowledgeQA"}}
    )

    selected = resolve_chat_model_for_knowledge_qa(
        3,
        [],
        [],
        ChatModelRequestPolicy(
            request_model_id="stale-request-model",
            agent_id="agent-1",
            agent_model_id="agent-chat",
        ),
        access=SelectionAccess(),
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("agent-chat", 3)
    assert models.model_calls == [
        (3, "agent-chat"),
        (3, "stale-request-model"),
    ]


def test_shared_read_only_agent_ignores_request_model_override():
    models = SelectionModels(
        models_by_tenant={(3, "agent-chat"): {"type": "KnowledgeQA"}}
    )

    selected = resolve_chat_model_for_knowledge_qa(
        3,
        [],
        [],
        ChatModelRequestPolicy(
            request_model_id="caller-model",
            agent_id="shared-agent",
            agent_model_id="agent-chat",
            shared_agent_read_only=True,
        ),
        access=SelectionAccess(),
        model_service=models,
    )

    assert (selected.model_id, selected.tenant_id) == ("agent-chat", 3)
    assert models.model_calls == [(3, "agent-chat")]


def test_invalid_agent_model_is_rejected_before_a_valid_request_override():
    models = SelectionModels(
        models_by_tenant={
            (3, "agent-rerank"): {"type": "Rerank"},
            (3, "request-chat"): {"type": "KnowledgeQA"},
        }
    )

    with pytest.raises(ValueError, match="unavailable for agent agent-1"):
        resolve_chat_model_for_knowledge_qa(
            3,
            [],
            [],
            ChatModelRequestPolicy(
                request_model_id="request-chat",
                agent_id="agent-1",
                agent_model_id="agent-rerank",
            ),
            access=SelectionAccess(),
            model_service=models,
        )
    assert models.model_calls == [(3, "agent-rerank")]


def test_only_designated_builtin_agents_may_fall_back_without_model_id():
    for is_builtin, expected_error in ((False, True), (True, False)):
        policy = ChatModelRequestPolicy(
            agent_id="builtin-wiki-fixer",
            agent_is_builtin=is_builtin,
        )
        access = SelectionAccess(
            knowledge_bases={"kb-owner": _kb("kb-owner", 8, "owner-chat")},
            readable={"kb-owner"},
        )
        models = SelectionModels(
            models_by_tenant={(8, "owner-chat"): {"source": "remote"}}
        )

        if expected_error:
            with pytest.raises(ValueError, match="chat model is not configured"):
                resolve_chat_model_for_knowledge_qa(
                    3,
                    ["kb-owner"],
                    [],
                    policy,
                    access=access,
                    model_service=models,
                )
            assert access.kb_calls == []
        else:
            selected = resolve_chat_model_for_knowledge_qa(
                3,
                ["kb-owner"],
                [],
                policy,
                access=access,
                model_service=models,
            )
            assert (selected.model_id, selected.tenant_id) == ("owner-chat", 8)
