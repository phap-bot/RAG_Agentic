"""Scoped wiki issue reading for model turns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
import json
from typing import Any, Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_WIKI_READ_ISSUE = "wiki_read_issue"
_DESCRIPTION = "Read one Wiki issue by issue_id, or list pending issues for a page slug."
_PARAMETERS = {
    "type": "object",
    "properties": {
        "issue_id": {"type": "string", "description": "Issue ID from a previous wiki_read_issue result."},
        "slug": {"type": "string", "description": "Wiki page slug whose pending issues should be listed."},
    },
    "additionalProperties": False,
}


class WikiIssueService(Protocol):
    def list_issues(
        self, knowledge_base_id: str, slug: str, status: str
    ) -> Sequence[Mapping[str, Any] | Any] | None: ...


class WikiReadIssueTool:
    """Resolve issue IDs only inside Wiki KBs already authorized for this turn."""

    def __init__(self, wiki_service: WikiIssueService, scopes: Sequence[WikiScope]) -> None:
        self._wiki_service = wiki_service
        self._knowledge_base_ids = tuple(dict.fromkeys(
            scope.knowledge_base_id for scope in scopes if scope.knowledge_base_id
        ))

    def execute(self, arguments: Mapping[str, Any] | str | bytes) -> ToolResult:
        try:
            params = _decode_arguments(arguments)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Invalid parameters: {exc}")
        issue_id = _string(params.get("issue_id")).strip()
        slug = _string(params.get("slug")).strip()
        if not issue_id and not slug:
            return ToolResult(success=False, error="Either issue_id or slug is required")
        if not self._knowledge_base_ids:
            return ToolResult(success=False, error="No knowledge bases available")

        if issue_id:
            issue, error = self._resolve_issue(issue_id)
            if error:
                return ToolResult(success=False, error=error)
            return ToolResult(success=True, output=_pretty_json(issue))

        issues: list[Any] = []
        for kb_id in self._knowledge_base_ids:
            try:
                kb_issues = self._wiki_service.list_issues(kb_id, slug, "pending") or ()
            except Exception as exc:
                return ToolResult(success=False, error=f"Failed to list issues: {exc}")
            for issue in kb_issues:
                issue_kb_id = _field(issue, "knowledge_base_id")
                if issue_kb_id and issue_kb_id != kb_id:
                    return ToolResult(
                        success=False,
                        error=(
                            f"Issue result returned knowledge base {issue_kb_id} "
                            f"while resolving allowed scope {kb_id}"
                        ),
                    )
                issues.append(issue)
        if not issues:
            return ToolResult(success=True, output=f"No pending issues found for slug: {slug}")
        return ToolResult(success=True, output=_pretty_json(issues))

    def _resolve_issue(self, issue_id: str) -> tuple[Any | None, str]:
        match = None
        for kb_id in self._knowledge_base_ids:
            try:
                issues = self._wiki_service.list_issues(kb_id, "", "") or ()
            except Exception as exc:
                return None, f"failed to list issues in knowledge base {kb_id}: {exc}"
            for issue in issues:
                if _field(issue, "id") != issue_id:
                    continue
                issue_kb_id = _field(issue, "knowledge_base_id")
                if issue_kb_id and issue_kb_id != kb_id:
                    return None, (
                        f"issue_id {issue_id} returned knowledge base {issue_kb_id} "
                        f"while resolving allowed scope {kb_id}"
                    )
                if match is not None:
                    return None, f"issue_id {issue_id} is ambiguous across current Wiki scopes"
                match = issue
        if match is None:
            return None, f"issue_id {issue_id} is not within the current Wiki scope"
        return match, ""


def wiki_read_issue_tool_definitions() -> list[Tool]:
    return [Tool(type="function", function=FunctionDef(TOOL_WIKI_READ_ISSUE, _DESCRIPTION, _PARAMETERS))]


class WikiReadIssueToolSet:
    def __init__(self, wiki_service: WikiIssueService, scopes: Sequence[WikiScope]) -> None:
        self.tool = WikiReadIssueTool(wiki_service, scopes)
        if scopes:
            self.definitions = wiki_read_issue_tool_definitions()
            self.handlers = {TOOL_WIKI_READ_ISSUE: _WikiReadIssueHandler(self.tool)}
        else:
            self.definitions = []
            self.handlers = {}


class _WikiReadIssueHandler:
    def __init__(self, tool: WikiReadIssueTool) -> None:
        self.tool = tool

    def execute_with_context(
        self, arguments: Mapping[str, Any] | str | bytes, context: ToolCallContext
    ) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="wiki issue read cancelled")
        return self.tool.execute(arguments)


def _decode_arguments(arguments: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("parameters must be an object")
    return arguments


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _field(value: Any, name: str) -> str:
    if isinstance(value, Mapping):
        return _string(value.get(name))
    return _string(getattr(value, name, ""))


def _pretty_json(value: Any) -> str:
    return json.dumps(_to_wire(value), ensure_ascii=False, indent=2)


def _to_wire(value: Any) -> Any:
    if hasattr(value, "to_wire"):
        return _to_wire(value.to_wire())
    if is_dataclass(value) and not isinstance(value, type):
        return _to_wire(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_wire(item) for item in value]
    return value


__all__ = [
    "TOOL_WIKI_READ_ISSUE",
    "WikiIssueService",
    "WikiReadIssueTool",
    "WikiReadIssueToolSet",
    "wiki_read_issue_tool_definitions",
]
