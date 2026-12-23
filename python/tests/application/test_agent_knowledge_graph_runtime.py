from rag_agentic.agent.knowledge_graph_tool import TOOL_QUERY_KNOWLEDGE_GRAPH
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.application.agent_knowledge_graph_runtime import (
    bind_knowledge_graph_for_agent_turn,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
)


class KnowledgeBaseRepository:
    def __init__(self, rows=(), error=None):
        self.rows = {row["id"]: row for row in rows}
        self.error = error
        self.calls = []

    def get_knowledge_base(self, knowledge_base_id):
        self.calls.append(knowledge_base_id)
        if self.error is not None:
            raise self.error
        return self.rows.get(knowledge_base_id)


def _graph_kb(knowledge_base_id, tenant_id):
    return {
        "id": knowledge_base_id,
        "tenant_id": tenant_id,
        "indexing_strategy": {"graph_enabled": True},
        "extract_config": {"enabled": True},
    }


def _bind(repository, targets, allowed=(TOOL_QUERY_KNOWLEDGE_GRAPH,)):
    return bind_knowledge_graph_for_agent_turn(
        repository,
        None,
        None,
        None,
        KnowledgeSearchAuthorizationContext(SearchCaller(tenant_id=5, user_id="user-5")),
        allowed_tool_names=allowed,
        search_targets=targets,
    )


def test_graph_runtime_requires_allowlist_and_graph_capability():
    repository = KnowledgeBaseRepository(
        [
            _graph_kb("graph-kb", 9),
            {
                "id": "text-kb",
                "tenant_id": 5,
                "indexing_strategy": {"vector_enabled": True},
                "extract_config": {"enabled": False},
            },
        ]
    )

    not_selected = _bind(repository, [KnowledgeSearchTarget("graph-kb", 9)], allowed=())
    no_graph_capability = _bind(repository, [KnowledgeSearchTarget("text-kb", 5)])

    assert not_selected is None
    assert no_graph_capability is None
    assert repository.calls == ["text-kb"]


def test_graph_runtime_binds_only_targets_with_verified_owner_and_capability():
    repository = KnowledgeBaseRepository(
        [
            _graph_kb("shared-graph", 9),
            _graph_kb("owned-graph", 5),
            _graph_kb("empty-document", 5),
            {
                "id": "text-kb",
                "tenant_id": 5,
                "indexing_strategy": {"vector_enabled": True},
                "extract_config": {"enabled": False},
            },
        ]
    )
    targets = [
        KnowledgeSearchTarget("shared-graph", 9),
        KnowledgeSearchTarget("owned-graph", 4),
        KnowledgeSearchTarget("text-kb", 5),
        KnowledgeSearchTarget("empty-document", 5, target_type="knowledge"),
        KnowledgeSearchTarget("missing-kb", 5),
        None,
    ]

    tool_set = _bind(repository, targets)

    assert tool_set is not None
    assert [tool.function.name for tool in tool_set.definitions] == [TOOL_QUERY_KNOWLEDGE_GRAPH]
    result = tool_set.handlers[TOOL_QUERY_KNOWLEDGE_GRAPH].execute_with_context(
        {"knowledge_base_ids": ["owned-graph"], "query": "Acme"},
        ToolCallContext(tool_call_id="graph-call", iteration=1),
    )
    assert not result.success
    assert "outside the authorized search scope" in result.error
    assert repository.calls == ["shared-graph", "owned-graph", "text-kb", "missing-kb"]


def test_graph_runtime_fails_closed_when_capability_lookup_raises():
    repository = KnowledgeBaseRepository(error=RuntimeError("repository unavailable"))

    tool_set = _bind(repository, [KnowledgeSearchTarget("graph-kb", 5)])

    assert tool_set is None
