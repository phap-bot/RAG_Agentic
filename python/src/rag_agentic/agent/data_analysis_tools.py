"""Model-facing data analysis tool contract and per-turn binding."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from rag_agentic.agent.data_analysis_consistency import check_query_result_consistency
from rag_agentic.agent.data_analysis_session import AnalysisSchema, DataAnalysisSession
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool

TOOL_DATA_ANALYSIS = "data_analysis"
_DESCRIPTION = (
    "Use this tool when the knowledge is a CSV or Excel file. It loads the selected "
    "document into DuckDB and executes a read-only SQL query. The selected document "
    "is exposed as the single table dataset; write SQL against that name and pass "
    "the document only through knowledge_id. Excel sheets are combined by column "
    "name and include a __sheet_name column."
)
_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_id": {
            "type": "string",
            "description": "doc://N document handle to query.",
            "minLength": 1,
        },
        "sql": {
            "type": "string",
            "description": 'Read-only SELECT. Query the document as table "dataset".',
            "minLength": 1,
        },
    },
    "required": ["knowledge_id", "sql"],
    "additionalProperties": False,
}
_IDENTIFIER_NORMALIZATION = str.maketrans("", "", " \u3000")
_MISSING_COLUMN = re.compile(r'Referenced column "([^"]+)" not found')
_DOLLAR_QUOTE = re.compile(r"\$(?:[a-zA-Z_][a-zA-Z_0-9]*)?\$")


def data_analysis_tool_definitions() -> list[Tool]:
    return [
        Tool(
            type="function",
            function=FunctionDef(TOOL_DATA_ANALYSIS, _DESCRIPTION, _PARAMETERS),
        )
    ]


class DataAnalysisToolSet:
    """Bind one session engine to the agent's per-turn tool contract."""

    def __init__(self, session: DataAnalysisSession) -> None:
        self.session = session
        self.definitions = data_analysis_tool_definitions()
        self.handlers = {TOOL_DATA_ANALYSIS: _DataAnalysisHandler(self)}

    def cleanup(self) -> None:
        self.session.cleanup()


class _DataAnalysisHandler:
    def __init__(self, tool_set: DataAnalysisToolSet) -> None:
        self._tool_set = tool_set

    def execute_with_context(
        self,
        arguments: Mapping[str, Any] | str | bytes,
        context: ToolCallContext,
    ) -> ToolResult:
        schema: AnalysisSchema | None = None
        try:
            params = _decode_arguments(arguments)
            knowledge_id = _required_string(params, "knowledge_id")
            sql = _required_string(params, "sql")
            if (
                context.cancellation_event is not None
                and context.cancellation_event.is_set()
            ):
                raise InterruptedError("data analysis cancelled")

            schema = self._tool_set.session.load_document(
                knowledge_id, context.cancellation_event
            )
            sql, _ = reconcile_sql_columns_with_schema(sql, schema)
            rows = self._tool_set.session.query(
                knowledge_id, sql, context.cancellation_event
            )
            warnings = check_query_result_consistency(sql, rows)
            output = format_query_results(rows, sql, warnings)
            data: dict[str, Any] = {
                "rows": rows,
                "row_count": len(rows),
                "query": sql,
                "display_type": TOOL_DATA_ANALYSIS,
                "session_id": self._tool_set.session.session_id,
            }
            if warnings:
                data["warnings"] = warnings
            return ToolResult(
                success=True,
                output=output,
                data=data,
            )
        except (
            TypeError,
            ValueError,
            LookupError,
            PermissionError,
            InterruptedError,
        ) as exc:
            return ToolResult(success=False, error=str(exc))
        except Exception as exc:  # noqa: BLE001 - translate backend failures to a tool result
            suggestion = _missing_column_suggestion(str(exc), schema)
            detail = f"Query execution failed: {exc}"
            if suggestion:
                detail += ". " + suggestion
            return ToolResult(success=False, error=detail)


def reconcile_sql_columns_with_schema(
    sql: str, schema: AnalysisSchema
) -> tuple[str, list[str]]:
    """Canonicalize quoted schema names while leaving literals/comments intact."""
    if not schema.columns:
        return sql, []
    canonical_by_key: dict[str, str] = {}
    for column in schema.columns:
        key = _normalize_identifier(column.name)
        if key:
            canonical_by_key.setdefault(key, column.name)
    replacements: list[tuple[int, int, str, str]] = []
    i = 0
    while i < len(sql):
        if sql.startswith("--", i):
            newline = sql.find("\n", i + 2)
            i = len(sql) if newline < 0 else newline + 1
            continue
        if sql.startswith("/*", i):
            end = _skip_block_comment(sql, i)
            if end is None:
                return sql, []
            i = end
            continue
        if (
            sql[i] in "eE"
            and i + 1 < len(sql)
            and sql[i + 1] == "'"
            and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_"))
        ):
            end = _skip_quoted(sql, i + 1, "'", backslash_escapes=True)
            if end is None:
                return sql, []
            i = end
            continue
        if sql[i] == "'":
            end = _skip_quoted(sql, i, "'")
            if end is None:
                return sql, []
            i = end
            continue
        if sql[i] == "$":
            match = _DOLLAR_QUOTE.match(sql, i)
            if match is not None:
                delimiter = match.group(0)
                close = sql.find(delimiter, match.end())
                if close < 0:
                    return sql, []
                i = close + len(delimiter)
                continue
        if sql[i] == '"':
            end = _skip_quoted(sql, i, '"')
            if end is None:
                return sql, []
            raw = sql[i:end]
            identifier = raw[1:-1].replace('""', '"')
            canonical = canonical_by_key.get(_normalize_identifier(identifier))
            if canonical is not None and canonical != identifier:
                quoted = '"' + canonical.replace('"', '""') + '"'
                replacements.append(
                    (i, end, quoted, f"{identifier!r} -> {canonical!r}")
                )
            i = end
            continue
        i += 1

    rewritten = sql
    for start, end, replacement, _ in reversed(replacements):
        rewritten = rewritten[:start] + replacement + rewritten[end:]
    return rewritten, [fix for _, _, _, fix in replacements]


def _skip_quoted(
    sql: str, start: int, quote: str, *, backslash_escapes: bool = False
) -> int | None:
    i = start + 1
    while i < len(sql):
        if backslash_escapes and sql[i] == "\\":
            i += 2
            continue
        if sql[i] == quote:
            if i + 1 < len(sql) and sql[i + 1] == quote:
                i += 2
                continue
            return i + 1
        i += 1
    return None


def _skip_block_comment(sql: str, start: int) -> int | None:
    depth = 1
    i = start + 2
    while i < len(sql):
        if sql.startswith("/*", i):
            depth += 1
            i += 2
        elif sql.startswith("*/", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return None


def format_query_results(
    rows: list[dict[str, str]], query: str, warnings: list[str] | None = None
) -> str:
    output = [
        "=== DuckDB Query Results ===",
        "",
        f"Executed SQL: {query}",
        "",
        f"Returned {len(rows)} rows",
        "",
    ]
    if not rows:
        output.append("No matching records found.")
        return "\n".join(output) + "\n"
    output.extend(("=== Data Details ===", ""))
    if len(rows) > 10:
        output.extend(
            (
                f"Showing all {len(rows)} records. Consider using a LIMIT clause to restrict the result count for better performance.",
                "",
            )
        )
    output.extend(
        f"record {index}: {json.dumps(row, ensure_ascii=False, separators=(',', ':'))}"
        for index, row in enumerate(rows, start=1)
    )
    if warnings:
        output.extend(("", "=== Consistency Warnings ===", ""))
        output.extend(f"- {warning}" for warning in warnings)
    return "\n".join(output) + "\n"


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise TypeError("parameters must be an object")
    return arguments


def _required_string(arguments: Mapping[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value.strip()


def _normalize_identifier(value: str) -> str:
    return value.strip().lower().translate(_IDENTIFIER_NORMALIZATION)


def _missing_column_suggestion(error: str, schema: AnalysisSchema | None) -> str:
    if schema is None:
        return ""
    match = _MISSING_COLUMN.search(error)
    if match is None:
        return ""
    missing = _normalize_identifier(match.group(1))
    for column in schema.columns:
        if _normalize_identifier(column.name) == missing:
            return (
                f'Column "{match.group(1)}" does not exist. Did you mean '
                f'"{column.name}"? Please use the exact column name from schema.'
            )
    return ""


__all__ = [
    "TOOL_DATA_ANALYSIS",
    "DataAnalysisToolSet",
    "data_analysis_tool_definitions",
    "format_query_results",
    "reconcile_sql_columns_with_schema",
]
