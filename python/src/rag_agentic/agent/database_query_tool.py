"""Tenant and search-scope limited read-only SQL tool for the agent.

Ports ``internal/agent/tools/database_query.go`` and the SQL security boundary
it uses. SQL is parsed and rewritten as an AST so user text is never spliced
into tenant, soft-delete, visibility, or knowledge-scope predicates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, time
from decimal import Decimal
import json
import logging
import re
from threading import Event, Thread
from typing import Any, Protocol

from sqlalchemy import text
from sqlglot import exp, parse
from sqlglot.errors import ParseError

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


logger = logging.getLogger(__name__)

TOOL_DATABASE_QUERY = "database_query"
_ALLOWED_TABLES = frozenset({"knowledge_bases", "knowledges", "chunks"})
_SAFE_FUNCTIONS = frozenset(
    {
        "count", "sum", "avg", "min", "max", "array_agg", "string_agg",
        "bool_and", "bool_or", "json_agg", "jsonb_agg", "json_object_agg",
        "jsonb_object_agg", "coalesce", "nullif", "greatest", "least", "abs",
        "ceil", "floor", "round", "length", "lower", "upper", "trim", "ltrim",
        "rtrim", "substring", "concat", "concat_ws", "replace", "left", "right",
        "now", "current_date", "current_timestamp", "date_trunc", "extract",
        "to_char", "to_date", "to_timestamp", "date_part", "age",
    }
)
_SYSTEM_COLUMNS = frozenset({"xmin", "xmax", "cmin", "cmax", "ctid", "tableoid"})
_ALWAYS_TRUE = re.compile(
    r"(^|\s|\()(1\s*=\s*1|'1'\s*=\s*'1'|\"1\"\s*=\s*\"1\")(\s|\)|$|and|or)"
    r"|(^|\s|\()(0\s*=\s*0|'0'\s*=\s*'0'|\"0\"\s*=\s*\"0\")(\s|\)|$|and|or)"
    r"|(^|\s|\()(true)(\s|\)|$|and|or)"
    r"|(^|\s|\()('\s*'\s*=\s*'\s*'|\"\s*\"\s*=\s*\"\s*\")(\s|\)|$|and|or)",
)
_ALWAYS_FALSE = re.compile(
    r"(^|\s|\()(1\s*=\s*0|0\s*=\s*1|'1'\s*=\s*'0'|\"1\"\s*=\s*\"0\")(\s|\)|$|and|or)"
    r"|(^|\s|\()(false)(\s|\)|$|and|or)"
)
_OR_ALWAYS_TRUE = re.compile(r"or\s+(1\s*=\s*1|'1'\s*=\s*'1'|true)")

_DESCRIPTION = """Execute SQL queries to retrieve information from the database.

## Security Features
- Automatic tenant_id injection: all queries are filtered to the logged-in user's authorized tenant or shared knowledge base owner.
- Automatic knowledge scope filtering: only knowledge bases and documents authorized for this agent are visible.
- Automatic soft-delete filtering: records with deleted_at set are excluded.
- Automatic hidden knowledge base filtering: temporary/system knowledge bases are excluded.
- Automatic enabled chunk filtering: disabled chunks are excluded.
- Read-only queries: only a single SELECT statement is allowed.
- Safe tables: only knowledge_bases, knowledges, and chunks.

## Available Tables and Columns
- knowledge_bases: id, name, description, tenant_id, embedding_model_id, summary_model_id, rerank_model_id, vlm_config, created_at, updated_at, deleted_at, is_temporary
- knowledges (documents): id, tenant_id, knowledge_base_id, type, title, description, source, parse_status, enable_status, file_name, file_type, file_size, storage_size, created_at, updated_at, processed_at, deleted_at
- chunks: id, tenant_id, knowledge_base_id, knowledge_id, content, chunk_index, is_enabled, chunk_type, created_at, updated_at, deleted_at

## Usage Examples

Query knowledge base information:
{"sql":"SELECT id, name, description FROM knowledge_bases ORDER BY created_at DESC LIMIT 10"}

Count documents by status:
{"sql":"SELECT parse_status, COUNT(*) AS count FROM knowledges GROUP BY parse_status"}

Get storage usage:
{"sql":"SELECT SUM(storage_size) AS total_storage FROM knowledges"}

Join knowledge bases and documents:
{"sql":"SELECT kb.name AS kb_name, COUNT(k.id) AS doc_count FROM knowledge_bases kb LEFT JOIN knowledges k ON kb.id = k.knowledge_base_id GROUP BY kb.id, kb.name"}

## Important Notes
- Do not add a tenant_id condition; ownership restrictions are injected automatically.
- Do not add deleted_at filters unless the question specifically requires that field.
- Only SELECT queries are allowed.
- Limit results with LIMIT clause for better performance.
- Use appropriate JOINs when querying across tables.
- All timestamps are in UTC with time zone."""
_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sql": {
            "type": "string",
            "description": "The SELECT SQL query to execute. Do not include a tenant_id condition; it is injected for security.",
            "minLength": 1,
        }
    },
    "required": ["sql"],
    "additionalProperties": False,
}


class SessionFactory(Protocol):
    def __call__(self) -> Any: ...


class DatabaseQueryValidationError(ValueError):
    """SQL is malformed, unsafe, or outside the caller's authorized scope."""


def _deduplicate(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _scope_targets(
    targets: Sequence[KnowledgeSearchTarget | None] | None,
) -> tuple[KnowledgeSearchTarget, ...]:
    scopes: list[KnowledgeSearchTarget] = []
    for target in targets or ():
        if target is None or not target.knowledge_base_id:
            continue
        knowledge_ids = _deduplicate(target.knowledge_ids)
        tags = () if knowledge_ids else _deduplicate((*target.tag_ids, *target.scope_tag_ids))
        whole_kb = target.target_type == "knowledge_base" and not knowledge_ids and not tags
        if whole_kb or knowledge_ids or tags:
            scopes.append(
                KnowledgeSearchTarget(
                    knowledge_base_id=target.knowledge_base_id,
                    tenant_id=target.tenant_id,
                    target_type=target.target_type,
                    knowledge_ids=knowledge_ids,
                    tag_ids=tags,
                )
            )
    return tuple(scopes)


def _column(alias: exp.Identifier, name: str) -> exp.Column:
    return exp.Column(this=exp.Identifier(this=name), table=alias.copy())


def _equal(column: exp.Column, value: str | int | bool) -> exp.Expression:
    if isinstance(value, str):
        literal: exp.Expression = exp.Literal.string(value)
    elif isinstance(value, bool):
        literal = exp.Boolean(this=value)
    else:
        literal = exp.Literal.number(value)
    return exp.EQ(this=column, expression=literal)


def _and_all(conditions: Sequence[exp.Expression]) -> exp.Expression:
    result = conditions[0]
    for condition in conditions[1:]:
        result = exp.and_(result, condition, copy=False)
    return result


def _or_all(conditions: Sequence[exp.Expression]) -> exp.Expression:
    if not conditions:
        return exp.Boolean(this=False)
    result = conditions[0]
    for condition in conditions[1:]:
        result = exp.or_(result, condition, copy=False)
    return result


def _in_values(column: exp.Column, values: Sequence[str]) -> exp.Expression:
    return exp.In(this=column, expressions=[exp.Literal.string(value) for value in values])


def _tag_condition(alias: exp.Identifier, knowledge_id_column: str, tag_ids: Sequence[str]) -> exp.Expression:
    relation_alias = exp.Identifier(this="ktr")
    relation = exp.Table(
        this=exp.Identifier(this="knowledge_tag_relations"),
        alias=exp.TableAlias(this=relation_alias.copy()),
    )
    subquery = exp.select(exp.Literal.number(1)).from_(relation)
    subquery.where(
        _and_all(
            (
                exp.EQ(
                    this=_column(relation_alias, "knowledge_id"),
                    expression=_column(alias, knowledge_id_column),
                ),
                _in_values(_column(relation_alias, "tag_id"), tag_ids),
            )
        ),
        copy=False,
    )
    return exp.Exists(this=subquery)


def _scope_predicate(
    table_name: str,
    alias: exp.Identifier,
    scopes: Sequence[KnowledgeSearchTarget],
    tenant_id: int,
) -> exp.Expression:
    clauses: list[exp.Expression] = []
    id_column = "id" if table_name == "knowledges" else "knowledge_id"
    for scope in scopes:
        conditions: list[exp.Expression] = []
        if table_name == "knowledge_bases":
            conditions.append(_equal(_column(alias, "id"), scope.knowledge_base_id))
        else:
            conditions.append(_equal(_column(alias, "knowledge_base_id"), scope.knowledge_base_id))
            if scope.knowledge_ids:
                conditions.append(_in_values(_column(alias, id_column), scope.knowledge_ids))
            elif scope.tag_ids:
                conditions.append(_tag_condition(alias, id_column, scope.tag_ids))
        scope_tenant = scope.tenant_id or tenant_id
        if scope_tenant:
            conditions.append(_equal(_column(alias, "tenant_id"), scope_tenant))
        clauses.append(_and_all(conditions))
    return _or_all(clauses)


def _table_alias(table: exp.Table) -> exp.Identifier:
    alias = table.args.get("alias")
    if alias is not None and isinstance(alias.this, exp.Identifier):
        return alias.this.copy()
    if isinstance(table.this, exp.Identifier):
        return table.this.copy()
    raise DatabaseQueryValidationError("functions in FROM clauses are not allowed")


def _direct_from_tables(statement: exp.Select) -> list[exp.Table]:
    from_clause = statement.args.get("from_")
    if from_clause is None:
        return []
    sources = []
    if from_clause.this is not None:
        sources.append(from_clause.this)
    sources.extend(from_clause.expressions or ())
    sources.extend(join.this for join in statement.args.get("joins") or () if join.this is not None)
    tables: list[exp.Table] = []
    for source in sources:
        if not isinstance(source, exp.Table) or not isinstance(source.this, exp.Identifier):
            raise DatabaseQueryValidationError("functions in FROM clause are not allowed")
        if source.args.get("sample") is not None:
            raise DatabaseQueryValidationError("unsupported FROM item")
        tables.append(source)
    return tables


def _function_name(function: exp.Func) -> str:
    if isinstance(function, exp.Anonymous):
        name = function.name
    else:
        name = function.sql_name()
    return name.casefold().rsplit(".", 1)[-1]


def validate_and_secure_sql(
    sql: str,
    *,
    tenant_id: int,
    search_targets: Sequence[KnowledgeSearchTarget | None] | None,
) -> str:
    """Validate one PostgreSQL SELECT and inject all authorized row filters."""
    if "\x00" in sql:
        raise DatabaseQueryValidationError("invalid character in SQL query")
    sql_length = len(sql.encode("utf-8"))
    if sql_length < 6:
        raise DatabaseQueryValidationError("SQL query too short (min 6 characters)")
    if sql_length > 4096:
        raise DatabaseQueryValidationError("SQL query too long (max 4096 characters)")
    scopes = _scope_targets(search_targets)
    if not scopes:
        raise DatabaseQueryValidationError("no effective Agent knowledge scope is available")
    try:
        statements = parse(sql, read="postgres")
    except ParseError as exc:
        raise DatabaseQueryValidationError(f"Failed to parse SQL: {exc}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise DatabaseQueryValidationError("Multiple statements are not allowed")
    statement = statements[0]
    if not isinstance(statement, exp.Select):
        raise DatabaseQueryValidationError("Only SELECT queries are allowed")
    if statement.args.get("with") is not None:
        raise DatabaseQueryValidationError("WITH clause (CTEs) is not allowed")
    if statement.find(exp.Subquery) or any(
        isinstance(node, exp.Select) and node is not statement for node in statement.walk()
    ):
        raise DatabaseQueryValidationError("subqueries are not allowed")
    if any(statement.find_all((exp.Union, exp.Intersect, exp.Except))):
        raise DatabaseQueryValidationError("compound queries (UNION/INTERSECT/EXCEPT) are not allowed")
    if statement.args.get("into") is not None:
        raise DatabaseQueryValidationError("SELECT INTO is not allowed")
    if statement.args.get("locks"):
        raise DatabaseQueryValidationError("locking clauses (FOR UPDATE, etc.) are not allowed")

    tables = _direct_from_tables(statement)
    all_tables = list(statement.find_all(exp.Table))
    if len(tables) != len(all_tables):
        raise DatabaseQueryValidationError("unsupported FROM item")
    for column in statement.find_all(exp.Column):
        col_name = column.name.casefold()
        if col_name in _SYSTEM_COLUMNS or col_name.startswith("pg_"):
            raise DatabaseQueryValidationError(f"access to system column '{col_name}' is not allowed")
    for table in tables:
        name = table.name if table.this.args.get("quoted") else table.name.lower()
        if table.catalog or (table.db and table.db.casefold() != "public"):
            raise DatabaseQueryValidationError("qualified table access is not allowed")
        if name not in _ALLOWED_TABLES:
            raise DatabaseQueryValidationError(f"Table '{name}' is not in the allowed list")

    for function in statement.find_all(exp.Func):
        if isinstance(function, (exp.Cast, exp.TryCast)):
            continue
        name = _function_name(function)
        if name.startswith(("pg_", "lo_", "dblink", "file_", "copy_", "binary_")):
            raise DatabaseQueryValidationError(f"function '{name}' is not allowed (dangerous prefix)")
        if name not in _SAFE_FUNCTIONS:
            raise DatabaseQueryValidationError(f"function not allowed: {name}")
        function_parent = function.parent
        if isinstance(function_parent, exp.Dot) and function_parent.expression is function:
            schema = function_parent.this
            schema_name = schema.name.casefold() if isinstance(schema, exp.Identifier) else ""
            if schema_name != "pg_catalog":
                raise DatabaseQueryValidationError(
                    f"schema-qualified function calls are not allowed: {schema_name}"
                )

    where = statement.args.get("where")
    if where is not None:
        normalized = re.sub(r"\s+", " ", where.this.sql(dialect="postgres").lower().strip())
        if _ALWAYS_TRUE.search(normalized) or _ALWAYS_FALSE.search(normalized) or _OR_ALWAYS_TRUE.search(normalized):
            raise DatabaseQueryValidationError("Potential SQL injection risk detected")

    for table in tables:
        name = table.name if table.this.args.get("quoted") else table.name.lower()
        alias = _table_alias(table)
        conditions: list[exp.Expression] = []
        if name in {"knowledge_bases", "knowledges", "chunks"}:
            conditions.append(_scope_predicate(name, alias, scopes, tenant_id))
            conditions.append(
                exp.Is(this=_column(alias, "deleted_at"), expression=exp.Null())
            )
        if name == "knowledge_bases":
            conditions.append(_equal(_column(alias, "is_temporary"), False))
        elif name == "chunks":
            conditions.append(_equal(_column(alias, "is_enabled"), True))
        predicate = _and_all(conditions)
        statement.where(predicate, append=True, copy=False)
    return statement.sql(dialect="postgres")


def _database_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (datetime, date, time)):
        rendered = value.isoformat()
        if isinstance(value, datetime) and value.tzinfo is not None and rendered.endswith("+00:00"):
            rendered = rendered.removesuffix("+00:00") + "Z"
        return rendered
    if isinstance(value, Decimal):
        return str(value)
    return value


def _database_json(value: Any) -> str:
    return (
        json.dumps(_database_value(value), ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def format_query_results(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    output = f"=== Query Results ===\n\nReturned {len(rows)} rows\n\n"
    if not rows:
        return output + "No matching records found.\n"
    output += "=== Data Details ===\n\n"
    for index, row in enumerate(rows, start=1):
        output += f"--- Record #{index} ---\n"
        for column in columns:
            value = row.get(column)
            if value is None:
                rendered = "<NULL>"
            elif isinstance(value, str):
                rendered = value
            else:
                rendered = _database_json(value)
            output += f"  {column}: {rendered}\n"
        output += "\n"
    if len(rows) > 10:
        output += (
            f"Note: Showing {len(rows)} records out of {len(rows)} total. "
            "Consider using a LIMIT clause to restrict the result count.\n"
        )
    return output


class DatabaseQueryTool:
    def __init__(
        self,
        session_factory: SessionFactory,
        *,
        tenant_id: int,
        search_targets: Sequence[KnowledgeSearchTarget | None] | None,
    ) -> None:
        self._sessions = session_factory
        self._tenant_id = tenant_id
        self._search_targets = tuple(search_targets or ())

    def execute(self, arguments: Mapping[str, Any], cancellation_event: Any = None) -> ToolResult:
        sql = arguments.get("sql")
        if not isinstance(sql, str) or not sql:
            return ToolResult(success=False, error="Missing or invalid 'sql' parameter")
        try:
            secured_sql = validate_and_secure_sql(
                sql,
                tenant_id=self._tenant_id,
                search_targets=self._search_targets,
            )
        except DatabaseQueryValidationError as exc:
            return ToolResult(success=False, error=f"SQL validation failed: {exc}")
        if cancellation_event is not None and cancellation_event.is_set():
            return ToolResult(success=False, error="database query cancelled")
        try:
            with self._sessions() as session:
                result = _execute_cancellable(session, secured_sql, cancellation_event)
                columns = list(result.keys())
                rows = [
                    {column: _database_value(value) for column, value in row.items()}
                    for row in result.mappings()
                ]
        except Exception as exc:  # noqa: BLE001 - return database failures as tool results
            if cancellation_event is not None and cancellation_event.is_set():
                return ToolResult(success=False, error="database query cancelled")
            logger.exception("database query execution failed")
            return ToolResult(success=False, error=f"Query execution failed: {exc}")
        return ToolResult(
            success=True,
            output=format_query_results(columns, rows),
            data={"columns": columns, "rows": rows, "row_count": len(rows), "display_type": TOOL_DATABASE_QUERY},
        )


def _execute_cancellable(session: Any, sql: str, cancellation_event: Any) -> Any:
    """Use the active DBAPI driver's cancellation hook while a query runs."""
    if cancellation_event is None:
        return session.execute(text(sql))
    raw_connection = session.connection().connection.driver_connection
    cancel = getattr(raw_connection, "cancel", None) or getattr(raw_connection, "interrupt", None)
    if cancel is None:
        return session.execute(text(sql))

    stop_monitor = Event()

    def monitor() -> None:
        while not stop_monitor.wait(0.05):
            if cancellation_event.is_set():
                try:
                    cancel()
                except Exception:  # noqa: BLE001 - cancellation races with query completion
                    logger.debug("database query cancellation hook failed", exc_info=True)
                return

    thread = Thread(target=monitor, name="database-query-cancellation", daemon=True)
    thread.start()
    try:
        return session.execute(text(sql))
    finally:
        stop_monitor.set()
        thread.join(timeout=0.1)


class _DatabaseQueryHandler:
    def __init__(self, tool: DatabaseQueryTool) -> None:
        self._tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any], context: ToolCallContext) -> ToolResult:
        return self._tool.execute(arguments, context.cancellation_event)


class DatabaseQueryToolSet:
    """Bind database execution to one tenant's server-built knowledge scope."""

    def __init__(
        self,
        session_factory: SessionFactory,
        *,
        tenant_id: int,
        search_targets: Sequence[KnowledgeSearchTarget | None] | None,
    ) -> None:
        tool = DatabaseQueryTool(
            session_factory, tenant_id=tenant_id, search_targets=search_targets
        )
        self.definitions = [
            Tool(type="function", function=FunctionDef(TOOL_DATABASE_QUERY, _DESCRIPTION, _PARAMETERS))
        ] if search_targets else []
        self.handlers = (
            {TOOL_DATABASE_QUERY: _DatabaseQueryHandler(tool)} if self.definitions else {}
        )
