"""Update the status of an issue after resolving its Wiki scope."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_issue_tools import WikiIssueService, WikiReadIssueTool
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_UPDATE_ISSUE = "wiki_update_issue"
ISSUE_STATUSES = ("resolved", "ignored", "pending")
_DESCRIPTION = "Update the status of a Wiki issue after reviewing it."
_PARAMETERS = {
    "type": "object",
    "properties": {
        "issue_id": {"type": "string", "description": "Issue ID from wiki_read_issue."},
        "status": {"type": "string", "enum": list(ISSUE_STATUSES)},
    },
    "required": ["issue_id", "status"],
    "additionalProperties": False,
}


class WikiUpdateIssueService(WikiIssueService, Protocol):
    def update_issue_status(self, knowledge_base_id: str, issue_id: str, status: str) -> Any: ...


class WikiUpdateIssueTool:
    def __init__(self, service: WikiUpdateIssueService, scopes: Sequence[WikiScope]) -> None:
        self._service = service
        self._resolver = WikiReadIssueTool(service, scopes)
        self._knowledge_base_ids = tuple(dict.fromkeys(
            scope.knowledge_base_id for scope in scopes if scope.knowledge_base_id
        ))

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
            issue_id = _required_string(params, "issue_id").strip()
            status = _required_string(params, "status").strip()
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Invalid parameters: {exc}")
        if status not in ISSUE_STATUSES:
            return ToolResult(
                success=False,
                error="status must be one of: " + ", ".join(ISSUE_STATUSES),
            )
        if not self._knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available")

        issue, error = self._resolver.resolve_issue(issue_id)
        if error:
            return ToolResult(success=False, error=error)
        issue_kb_id = _field(issue, "knowledge_base_id")
        if not issue_kb_id or issue_kb_id not in self._knowledge_base_ids:
            return ToolResult(success=False, error=f"issue_id {issue_id} is not within the current Wiki scope")
        try:
            self._service.update_issue_status(issue_kb_id, issue_id, status)
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to update issue status: {exc}")
        return ToolResult(
            success=True,
            output=f"Successfully updated issue {issue_id} to status '{status}'",
            data={
                "data_change": {
                    "operation": "wiki.update_issue",
                    "area": "wiki",
                    "ids": {"knowledge_base_id": [issue_kb_id]},
                }
            },
        )


class WikiUpdateIssueToolSet:
    def __init__(self, service: WikiUpdateIssueService, scopes: Sequence[WikiScope]) -> None:
        self.tool = WikiUpdateIssueTool(service, scopes)
        if scopes:
            self.definitions = [Tool(type="function", function=FunctionDef(TOOL_WIKI_UPDATE_ISSUE, _DESCRIPTION, _PARAMETERS))]
            self.handlers = {TOOL_WIKI_UPDATE_ISSUE: _WikiUpdateIssueHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiUpdateIssueHandler:
    def __init__(self, tool: WikiUpdateIssueTool) -> None:
        self.tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki issue update cancelled")
        return self.tool.execute(arguments)


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("parameters must be an object")
    return arguments


def _required_string(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value


def _field(value: Any, name: str) -> str:
    if isinstance(value, Mapping):
        item = value.get(name)
    else:
        item = getattr(value, name, "")
    return item if isinstance(item, str) else ""


def wiki_update_issue_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_UPDATE_ISSUE, _DESCRIPTION, _PARAMETERS))]


__all__ = [
    "ISSUE_STATUSES",
    "TOOL_WIKI_UPDATE_ISSUE",
    "WikiUpdateIssueService",
    "WikiUpdateIssueTool",
    "WikiUpdateIssueToolSet",
    "wiki_update_issue_tool_definitions",
]
