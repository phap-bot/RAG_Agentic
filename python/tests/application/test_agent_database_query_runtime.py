from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from rag_agentic.agent.database_query_tool import TOOL_DATABASE_QUERY
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.application.agent_database_query_runtime import (
    bind_database_query_for_agent_turn,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget


class KnowledgeBaseRepository:
    def __init__(self, rows=(), error=None):
        self.rows = list(rows)
        self.error = error
        self.calls = []

    def get_knowledge_bases_by_ids_only(self, knowledge_base_ids):
        self.calls.append(tuple(knowledge_base_ids))
        if self.error is not None:
            raise self.error
        selected = set(knowledge_base_ids)
        return [row for row in self.rows if row.get("id") in selected]


def test_database_query_runtime_requires_allowlist_and_vector_or_keyword_capability():
    repository = KnowledgeBaseRepository(
        [{"id": "kb-wiki", "tenant_id": 4, "capabilities": {"wiki": True}}]
    )
    target = KnowledgeSearchTarget("kb-wiki", 4)

    not_selected = bind_database_query_for_agent_turn(
        None, repository, tenant_id=4, allowed_tool_names=(), search_targets=[target]
    )
    no_retrieval_capability = bind_database_query_for_agent_turn(
        None,
        repository,
        tenant_id=4,
        allowed_tool_names=[TOOL_DATABASE_QUERY],
        search_targets=[target],
    )

    assert not_selected is None
    assert no_retrieval_capability is None
    assert repository.calls == [("kb-wiki",)]


def test_database_query_runtime_fails_closed_on_lookup_errors_or_missing_targets():
    target = KnowledgeSearchTarget("kb-1", 4)
    repository = KnowledgeBaseRepository(error=RuntimeError("unavailable"))

    failed_lookup = bind_database_query_for_agent_turn(
        None,
        repository,
        tenant_id=4,
        allowed_tool_names=[TOOL_DATABASE_QUERY],
        search_targets=[target],
    )
    empty_scope = bind_database_query_for_agent_turn(
        None,
        KnowledgeBaseRepository(),
        tenant_id=4,
        allowed_tool_names=[TOOL_DATABASE_QUERY],
        search_targets=[None, KnowledgeSearchTarget("empty-doc", 4, target_type="knowledge")],
    )

    assert failed_lookup is None
    assert empty_scope is None


def test_database_query_runtime_binds_only_targets_with_verified_owner():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    sessions = sessionmaker(engine)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE chunks (id TEXT, tenant_id INTEGER, knowledge_base_id TEXT, "
            "knowledge_id TEXT, is_enabled BOOLEAN, deleted_at TEXT)"
        )
        connection.exec_driver_sql(
            "INSERT INTO chunks VALUES "
            "('shared', 9, 'shared-kb', 'shared-doc', 1, NULL), "
            "('own', 4, 'own-kb', 'own-doc', 1, NULL)"
        )
    repository = KnowledgeBaseRepository(
        [
            {"id": "shared-kb", "tenant_id": 9, "capabilities": {"vector": True}},
            {"id": "own-kb", "tenant_id": 4, "capabilities": {"keyword": True}},
        ]
    )
    targets = [KnowledgeSearchTarget("shared-kb", 9), KnowledgeSearchTarget("own-kb", 5)]

    tool_set = bind_database_query_for_agent_turn(
        sessions,
        repository,
        tenant_id=4,
        allowed_tool_names=[TOOL_DATABASE_QUERY],
        search_targets=targets,
    )

    assert tool_set is not None
    assert [tool.function.name for tool in tool_set.definitions] == [TOOL_DATABASE_QUERY]
    result = tool_set.handlers[TOOL_DATABASE_QUERY].execute_with_context(
        {"sql": "SELECT c.id FROM chunks c ORDER BY c.id"},
        ToolCallContext(tool_call_id="call-1", iteration=1),
    )
    assert result.success
    assert [row["id"] for row in result.data["rows"]] == ["shared"]
