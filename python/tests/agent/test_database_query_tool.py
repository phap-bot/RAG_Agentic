from threading import Event, Thread

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from rag_agentic.agent.database_query_tool import (
    DatabaseQueryTool,
    DatabaseQueryToolSet,
    DatabaseQueryValidationError,
    TOOL_DATABASE_QUERY,
    _execute_cancellable,
    format_query_results,
    validate_and_secure_sql,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget


def _scope(*targets):
    return [KnowledgeSearchTarget(*target) for target in targets]


def test_database_query_injects_tenant_soft_delete_visibility_and_enabled_filters():
    secured = validate_and_secure_sql(
        "SELECT kb.name, k.title, c.content FROM knowledge_bases kb "
        "JOIN knowledges k ON k.knowledge_base_id = kb.id "
        "JOIN chunks c ON c.knowledge_id = k.id",
        tenant_id=1,
        search_targets=_scope(("kb-1", 1)),
    )

    assert "kb.id = 'kb-1'" in secured
    assert "kb.is_temporary = FALSE" in secured
    assert "kb.deleted_at IS NULL" in secured
    assert "k.knowledge_base_id = 'kb-1'" in secured
    assert "k.deleted_at IS NULL" in secured
    assert "c.knowledge_base_id = 'kb-1'" in secured
    assert "c.deleted_at IS NULL" in secured
    assert "c.is_enabled = TRUE" in secured
    aggregate = validate_and_secure_sql(
        "SELECT COUNT(*) FROM chunks", tenant_id=1, search_targets=_scope(("kb-1", 1))
    )
    assert "COUNT(*)" in aggregate
    catalog_aggregate = validate_and_secure_sql(
        "SELECT pg_catalog.count(*) FROM chunks",
        tenant_id=1,
        search_targets=_scope(("kb-1", 1)),
    )
    assert "pg_catalog.count(*)" in catalog_aggregate
    cast_query = validate_and_secure_sql(
        "SELECT c.id::text FROM chunks c",
        tenant_id=1,
        search_targets=_scope(("kb-1", 1)),
    )
    assert "CAST(c.id AS TEXT)" in cast_query


def test_database_query_shared_tenant_scope_executes_only_authorized_rows():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    sessions = sessionmaker(engine)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE chunks (id TEXT, tenant_id INTEGER, knowledge_base_id TEXT, "
            "knowledge_id TEXT, is_enabled BOOLEAN, deleted_at TEXT)"
        )
        connection.exec_driver_sql(
            "INSERT INTO chunks VALUES "
            "('shared', 2, 'shared-kb', 'shared-doc', 1, NULL), "
            "('own', 1, 'own-kb', 'own-doc', 1, NULL), "
            "('unshared', 2, 'private-kb', 'private-doc', 1, NULL), "
            "('wrong-owner', 3, 'shared-kb', 'shared-doc', 1, NULL), "
            "('swapped-owner', 2, 'own-kb', 'own-doc', 1, NULL), "
            "('disabled', 2, 'shared-kb', 'shared-doc', 0, NULL), "
            "('deleted', 2, 'shared-kb', 'shared-doc', 1, 'deleted')"
        )
    tool = DatabaseQueryTool(
        sessions,
        tenant_id=1,
        search_targets=_scope(("shared-kb", 2), ("own-kb", 1)),
    )

    result = tool.execute({"sql": "SELECT c.id FROM chunks c ORDER BY c.id"})

    assert result.success
    assert result.data["columns"] == ["id"]
    assert [row["id"] for row in result.data["rows"]] == ["own", "shared"]
    assert "Returned 2 rows" in result.output


def test_database_query_document_and_tag_scopes_intersect_and_escape_literals():
    target = KnowledgeSearchTarget(
        "kb'1", 4, "knowledge", knowledge_ids=("doc-1", "doc-2"), tag_ids=("ignored",)
    )
    secured = validate_and_secure_sql(
        "SELECT c.id FROM chunks c", tenant_id=1, search_targets=[target]
    )
    assert "'kb''1'" in secured
    assert "c.knowledge_id IN ('doc-1', 'doc-2')" in secured
    assert "ignored" not in secured
    assert "c.tenant_id = 4" in secured

    tag_target = KnowledgeSearchTarget("kb-tag", 2, tag_ids=("tag-a",))
    tag_sql = validate_and_secure_sql(
        "SELECT k.id FROM knowledges k", tenant_id=1, search_targets=[tag_target]
    )
    assert "EXISTS(SELECT 1 FROM knowledge_tag_relations AS ktr" in tag_sql
    assert "ktr.tag_id IN ('tag-a')" in tag_sql


def test_database_query_rejects_empty_scope_and_unsafe_sql():
    for targets in (
        (),
        (None,),
        (KnowledgeSearchTarget("", 1),),
        (KnowledgeSearchTarget("kb", 1, "knowledge"),),
    ):
        try:
            validate_and_secure_sql("SELECT id FROM chunks", tenant_id=1, search_targets=targets)
        except DatabaseQueryValidationError as exc:
            assert "scope" in str(exc)
        else:
            raise AssertionError("empty effective scope must not produce executable SQL")

    safe_scope = _scope(("kb-1", 1))
    invalid_queries = (
        "UPDATE chunks SET content = 'x'",
        "SELECT id FROM chunks; SELECT id FROM chunks",
        "SELECT id FROM private_table",
        "SELECT id FROM chunks TABLESAMPLE SYSTEM (5)",
        "SELECT ctid FROM chunks",
        "SELECT pg_read_file('/etc/passwd') FROM chunks",
        "SELECT public.lower(id) FROM chunks",
        "SELECT id FROM chunks WHERE 1 = 1",
        "SELECT id FROM chunks WHERE id IN (SELECT id FROM chunks)",
        "WITH recent AS (SELECT id FROM chunks) SELECT id FROM recent",
        "SELECT id FROM chunks UNION SELECT id FROM chunks",
    )
    for query in invalid_queries:
        try:
            validate_and_secure_sql(query, tenant_id=1, search_targets=safe_scope)
        except DatabaseQueryValidationError:
            pass
        else:
            raise AssertionError(f"unsafe SQL was accepted: {query}")


def test_database_query_formats_empty_null_and_scalar_values():
    assert format_query_results(["id"], []) == (
        "=== Query Results ===\n\nReturned 0 rows\n\nNo matching records found.\n"
    )
    output = format_query_results(["name", "count", "missing"], [{"name": "chunk", "count": 2, "missing": None}])
    assert "  name: chunk\n" in output
    assert "  count: 2\n" in output
    assert "  missing: <NULL>\n" in output
    json_output = format_query_results(["metadata"], [{"metadata": {"value": "<chunk>"}}])
    assert '  metadata: {"value":"\\u003cchunk\\u003e"}\n' in json_output


def test_database_query_tool_set_only_exposes_tool_with_effective_scope():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    sessions = sessionmaker(engine)
    enabled = DatabaseQueryToolSet(
        sessions,
        tenant_id=1,
        search_targets=_scope(("kb-1", 1)),
    )
    disabled = DatabaseQueryToolSet(sessions, tenant_id=1, search_targets=[])

    assert [tool.function.name for tool in enabled.definitions] == [TOOL_DATABASE_QUERY]
    assert set(enabled.handlers) == {TOOL_DATABASE_QUERY}
    assert disabled.definitions == []
    assert disabled.handlers == {}


def test_database_query_forwards_cancellation_to_the_dbapi_connection():
    cancelled = Event()
    query_started = Event()

    class Driver:
        def cancel(self):
            cancelled.set()

    class ConnectionProxy:
        driver_connection = Driver()

    class Connection:
        connection = ConnectionProxy()

    class Result:
        pass

    class Session:
        def connection(self):
            return Connection()

        def execute(self, _query):
            query_started.set()
            assert cancelled.wait(1)
            return Result()

    cancellation_event = Event()
    session = Session()
    cancellation = Thread(target=lambda: (query_started.wait(1), cancellation_event.set()))
    cancellation.start()
    result = _execute_cancellable(session, "SELECT 1", cancellation_event)
    cancellation.join(timeout=1)

    assert isinstance(result, Result)
    assert cancelled.is_set()
