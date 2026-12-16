import json

from rag_agentic.agent.operations_tools import FindOperationsToolSet, TOOL_FIND_OPERATIONS
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.api import Tool
from rag_agentic.operations import Access, Catalog, Field, Operation, Param, Result, Target


def read_operation(operation_id: str, summary: str, *, route: str = "/api/v1/knowledge") -> Operation:
    return Operation(
        operation_id,
        "GET",
        route,
        summary=summary,
        risk="read",
        result=Result(root="data", fields=[Field("title")]),
    )


def run_find(tool_set: FindOperationsToolSet, arguments: dict) -> dict:
    handler = tool_set.handlers[TOOL_FIND_OPERATIONS]
    result = handler.execute_with_context(arguments, ToolCallContext("call-1", 1))
    assert result.success
    return json.loads(result.output)


def test_find_operations_returns_descriptions_params_and_filters_terms_and_domain() -> None:
    listing = read_operation("knowledge.list", "List knowledge")
    listing.params = [
        Param("page_size", "query", "integer", required=True, description="Page size", minimum=1, maximum=50),
        Param("status", "query", "string", description="Parse status", enum=["ok", "failed"]),
    ]
    get = read_operation("knowledge.get", "Get knowledge")
    tool_set = FindOperationsToolSet(Catalog([listing, get]), Access("confirm"))

    payload = run_find(tool_set, {"query": "LIST knowledge", "domain": " knowledge "})
    assert [operation["id"] for operation in payload["operations"]] == ["knowledge.list"]
    assert payload["operations"][0]["params"] == [
        {"name": "page_size", "type": "integer", "description": "Page size", "required": True, "minimum": 1, "maximum": 50},
        {"name": "status", "type": "string", "description": "Parse status", "enum": ["ok", "failed"]},
    ]


def test_find_operations_lists_withheld_reasons_without_exposing_params() -> None:
    get = read_operation("knowledge.get", "Get knowledge")
    delete = Operation(
        "knowledge.delete",
        "DELETE",
        "/api/v1/knowledge/:id",
        [Param("knowledge_id", "path", "string", key="id", required=True, description="ID")],
        summary="Delete knowledge",
        risk="destructive",
        target=Target("knowledge.get", "title"),
    )
    tool_set = FindOperationsToolSet(Catalog([get, delete]), Access("read_only"))
    payload = run_find(tool_set, {"query": "delete"})
    assert payload["operations"] == []
    assert payload["unavailable"][0]["id"] == "knowledge.delete"
    assert "read-only" in payload["unavailable"][0]["reason"]
    assert "Every match is unavailable" in payload["hint"]


def test_find_operations_explains_role_and_platform_admin_withholding() -> None:
    write_target = read_operation("knowledge.get", "Get knowledge")
    write = Operation(
        "knowledge.rename", "PATCH", "/api/v1/knowledge/:id",
        [Param("knowledge_id", "path", "string", key="id", required=True, description="ID")],
        summary="Rename knowledge", risk="write", target=Target("knowledge.get", "title"),
    )
    platform = read_operation(
        "system_admin.list_users", "List platform users", route="/api/v1/system/admin/users"
    )
    platform.role = "admin"
    platform.system_admin = True
    tool_set = FindOperationsToolSet(Catalog([write_target, write, platform]), Access("confirm", role="viewer", enforce_role=True))
    payload = run_find(tool_set, {})
    withheld = {entry["id"]: entry["reason"] for entry in payload["unavailable"]}
    assert "contributor workspace role" in withheld["knowledge.rename"]
    assert "system administrator permission" in withheld["system_admin.list_users"]


def test_find_operations_summarizes_broad_results_and_reports_no_match() -> None:
    operations = [read_operation(f"knowledge.read_{letter}", f"Read topic {letter}") for letter in "abcdefghijklm"]
    tool_set = FindOperationsToolSet(Catalog(operations), Access("confirm"))
    broad = run_find(tool_set, {})
    assert len(broad["operations"]) == 13
    assert "params" not in broad["operations"][0]
    assert "Too many matches" in broad["hint"]

    empty = run_find(tool_set, {"query": "no-such-operation"})
    assert empty["operations"] == []
    assert "No operation matched" in empty["hint"]


def test_find_operations_rejects_non_string_filters_and_exposes_runtime_tool_shape() -> None:
    tool_set = FindOperationsToolSet(Catalog([read_operation("knowledge.list", "List knowledge")]), Access("confirm"))
    assert len(tool_set.definitions) == 1
    definition = tool_set.definitions[0]
    assert isinstance(definition, Tool)
    assert definition.function.name == TOOL_FIND_OPERATIONS
    handler = tool_set.handlers[TOOL_FIND_OPERATIONS]
    error = handler.execute_with_context({"query": False}, ToolCallContext("call", 1))
    assert not error.success and "must be strings" in error.error
