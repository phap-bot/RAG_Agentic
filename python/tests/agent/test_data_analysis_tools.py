from __future__ import annotations

import json
from io import BytesIO
from threading import Event

import pytest

from rag_agentic.agent.data_analysis_session import (
    AnalysisColumn,
    AnalysisSchema,
    DataAnalysisSession,
)
from rag_agentic.agent.data_analysis_tools import (
    TOOL_DATA_ANALYSIS,
    DataAnalysisToolSet,
    format_query_results,
    reconcile_sql_columns_with_schema,
)
from rag_agentic.agent.round_runner import ToolCallContext


class _Knowledge:
    def get_knowledge_by_id_only(self, knowledge_id: str):
        if knowledge_id != "doc-1":
            return None
        return {
            "id": knowledge_id,
            "knowledge_base_id": "kb-1",
            "file_path": "local://orders.csv",
            "file_type": "csv",
        }


class _Files:
    def __init__(
        self,
        content: bytes = b'Order Status,note\npaid,"\\"orderstatus\\""\n',
    ) -> None:
        self.content = content

    def get_file(self, _reference: str):
        return BytesIO(self.content)


def _tools(content: bytes | None = None) -> DataAnalysisToolSet:
    session = DataAnalysisSession(
        _Knowledge(),
        lambda _: _Files() if content is None else _Files(content),
        session_id="turn-7",
    )
    return DataAnalysisToolSet(session)


def test_tool_definition_and_handler_return_go_compatible_result_shape() -> None:
    tools = _tools()
    try:
        assert len(tools.definitions) == 1
        assert tools.definitions[0].function.name == TOOL_DATA_ANALYSIS
        handler = tools.handlers[TOOL_DATA_ANALYSIS]
        result = handler.execute_with_context(
            json.dumps(
                {
                    "knowledge_id": "doc-1",
                    "sql": 'SELECT "orderstatus" AS status FROM dataset',
                }
            ),
            ToolCallContext("call-1", 0),
        )
        assert result.success
        assert result.data == {
            "rows": [{"status": "paid"}],
            "row_count": 1,
            "query": 'SELECT "Order Status" AS status FROM dataset',
            "display_type": "data_analysis",
            "session_id": "turn-7",
        }
        assert 'record 1: {"status":"paid"}' in result.output
    finally:
        tools.cleanup()


def test_handler_rejects_malformed_arguments_and_cancelled_calls() -> None:
    tools = _tools()
    try:
        handler = tools.handlers[TOOL_DATA_ANALYSIS]
        malformed = handler.execute_with_context("[]", ToolCallContext("call-1", 0))
        assert not malformed.success
        assert malformed.error == "parameters must be an object"

        cancelled = Event()
        cancelled.set()
        result = handler.execute_with_context(
            {"knowledge_id": "doc-1", "sql": "SELECT * FROM dataset"},
            ToolCallContext("call-2", 0, cancellation_event=cancelled),
        )
        assert not result.success
        assert result.error == "data analysis cancelled"
    finally:
        tools.cleanup()


def test_handler_suggests_canonical_column_name_on_duckdb_binding_error() -> None:
    tools = _tools()
    try:
        result = tools.handlers[TOOL_DATA_ANALYSIS].execute_with_context(
            {"knowledge_id": "doc-1", "sql": "SELECT OrderStatus FROM dataset"},
            ToolCallContext("call-3", 0),
        )
        assert not result.success
        assert 'Did you mean "Order Status"?' in result.error
    finally:
        tools.cleanup()


def test_handler_returns_consistency_warnings_in_data_and_output() -> None:
    tools = _tools(b"region,share\nEast,0.50\nSouth,0.35\n")
    try:
        result = tools.handlers[TOOL_DATA_ANALYSIS].execute_with_context(
            {"knowledge_id": "doc-1", "sql": "SELECT region, share FROM dataset"},
            ToolCallContext("call-4", 0),
        )
        assert result.success
        assert result.data is not None
        warnings = result.data["warnings"]
        assert len(warnings) == 1
        assert 'Column "share"' in warnings[0]
        assert "=== Consistency Warnings ===" in result.output
    finally:
        tools.cleanup()


def test_reconcile_only_rewrites_quoted_identifiers() -> None:
    tools = _tools()
    try:
        schema = tools.session.load_csv("doc-1")
        query = (
            'SELECT "orderstatus" FROM dataset WHERE note = '
            "'customer''s \"orderstatus\"' -- \"orderstatus\"\n"
        )
        rewritten, fixes = reconcile_sql_columns_with_schema(query, schema)
        assert rewritten == (
            'SELECT "Order Status" FROM dataset WHERE note = '
            "'customer''s \"orderstatus\"' -- \"orderstatus\"\n"
        )
        assert fixes == ["'orderstatus' -> 'Order Status'"]
    finally:
        tools.cleanup()


def test_reconcile_handles_escaped_quotes_and_full_width_spaces() -> None:
    schema = AnalysisSchema(
        physical_table="physical",
        columns=(
            AnalysisColumn('Order "Status"', "VARCHAR", "YES"),
            AnalysisColumn("订单 状态", "VARCHAR", "YES"),
        ),
        row_count=0,
    )
    rewritten, fixes = reconcile_sql_columns_with_schema(
        'SELECT "order""status""", "订单\u3000状态" FROM dataset', schema
    )
    assert rewritten == 'SELECT "Order ""Status""", "订单 状态" FROM dataset'
    assert len(fixes) == 2


@pytest.mark.parametrize(
    "literal_or_comment",
    [
        r"""'customer''s "orderstatus"'""",
        r"""$$"orderstatus"$$""",
        r"""$value$"orderstatus"$value$""",
        r"""E'customer\'s "orderstatus"'""",
        '-- "orderstatus"\n',
        '/* "orderstatus" */',
    ],
)
def test_reconcile_preserves_strings_and_comments(literal_or_comment: str) -> None:
    schema = AnalysisSchema(
        "physical", (AnalysisColumn("Order Status", "VARCHAR", "YES"),), 1
    )
    query = 'SELECT "orderstatus" FROM dataset WHERE note = ' + literal_or_comment
    rewritten, fixes = reconcile_sql_columns_with_schema(query, schema)
    assert rewritten == query.replace(
        'SELECT "orderstatus"', 'SELECT "Order Status"', 1
    )
    assert fixes == ["'orderstatus' -> 'Order Status'"]


def test_format_query_results_handles_empty_and_large_results() -> None:
    assert "No matching records found." in format_query_results(
        [], "SELECT * FROM dataset"
    )
    rows = [{"n": str(index)} for index in range(11)]
    output = format_query_results(rows, "SELECT n FROM dataset")
    assert "Showing all 11 records" in output
    assert 'record 11: {"n":"10"}' in output


def test_format_query_results_includes_advisory_warnings() -> None:
    output = format_query_results(
        [{"share": "0.85"}],
        "SELECT share FROM dataset",
        ['Column "share": values sum to 0.85.'],
    )
    assert "=== Consistency Warnings ===" in output
    assert '- Column "share": values sum to 0.85.' in output


@pytest.mark.parametrize(
    "arguments",
    [
        {"knowledge_id": "", "sql": "SELECT 1"},
        {"knowledge_id": "doc-1", "sql": ""},
        {"knowledge_id": "doc-1", "sql": "DELETE FROM dataset"},
    ],
)
def test_handler_reports_invalid_inputs(arguments: dict[str, str]) -> None:
    tools = _tools()
    try:
        result = tools.handlers[TOOL_DATA_ANALYSIS].execute_with_context(
            arguments, ToolCallContext("call-1", 0)
        )
        assert not result.success
    finally:
        tools.cleanup()
