"""Discover safe backend operations from the active Python agent turn.

Ported from Tencent/WeKnora's ``internal/agent/tools/operations.go``; see
the repository LICENSE. This tool only describes operations: execution stays
behind a separate handler that validates access and parameters again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool
from rag_agentic.operations import Access, Catalog, Operation, Withholding


TOOL_FIND_OPERATIONS = "find_operations"
MAX_DESCRIBED_OPERATIONS = 12
MAX_PROBES_PER_RUN = 10

_DESCRIPTION = (
    "Find backend operations available to help with the user's request, including knowledge bases and "
    "documents, parsing, Wiki, agents, models, MCP services, skills, data sources, automations, FAQ, "
    "workspace information, and authorized platform diagnostics. Returns operation ids, risk, and "
    "parameters. Call with no arguments to browse all operations, or narrow with query words matched "
    "against ids and summaries or with a domain. Use only ids returned here; never guess an id. "
    "Operations unavailable to this user are listed with the reason; explain that reason instead of "
    "searching again."
)
_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Optional words to match, e.g. failed parse or delete."},
        "domain": {"type": "string", "description": "Optional operation domain filter."},
    },
    "additionalProperties": False,
}


@dataclass
class FindOperationsToolSet:
    """Per-turn tool definitions bound to the operation catalog and access."""

    catalog: Catalog
    access: Access
    definitions: list[Tool] = field(init=False)
    handlers: Mapping[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        description = _DESCRIPTION + _approval_policy(self.access.level)
        domains = self.catalog.domains()
        if domains:
            description += " Domains: " + ", ".join(domains) + "."
        self.definitions = [
            Tool(type="function", function=FunctionDef(TOOL_FIND_OPERATIONS, description, _SCHEMA))
        ]
        self.handlers = {TOOL_FIND_OPERATIONS: _FindOperationsHandler(self)}


class _FindOperationsHandler:
    def __init__(self, tool_set: FindOperationsToolSet) -> None:
        self.tool_set = tool_set

    def execute_with_context(self, arguments: Mapping[str, Any], _context: ToolCallContext) -> ToolResult:
        if not isinstance(arguments, Mapping):
            return ToolResult(success=False, error="Invalid arguments: expected an object")
        query = arguments.get("query", "")
        domain = arguments.get("domain", "")
        if not isinstance(query, str) or not isinstance(domain, str):
            return ToolResult(success=False, error="Invalid arguments: query and domain must be strings")

        matched: list[Operation] = []
        unavailable: list[dict[str, str]] = []
        for operation in self.tool_set.catalog.find(query, domain):
            reason = self.tool_set.catalog.withheld(self.tool_set.access, operation)
            if reason is not None:
                unavailable.append(_unavailable_view(operation, reason, self.tool_set.access))
            else:
                matched.append(operation)

        describe = len(matched) <= MAX_DESCRIBED_OPERATIONS
        operation_views = []
        for operation in matched:
            view: dict[str, Any] = {
                "id": operation.id,
                "risk": operation.risk,
                "summary": operation.summary,
            }
            if describe:
                view["description"] = operation.description
                view["params"] = _describe_params(operation)
            operation_views.append(view)

        result: dict[str, Any] = {"operations": operation_views}
        if unavailable:
            result["unavailable"] = unavailable
        if not matched and unavailable:
            result["hint"] = (
                "Every match is unavailable to this user. If one of them is what they asked for, "
                "tell them the reason instead of searching again."
            )
        elif not matched:
            result["hint"] = "No operation matched. Call find_operations with no arguments to list all of them."
        elif not describe:
            result["hint"] = "Too many matches to show parameters; narrow with query or domain."
        output = json.dumps(result, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
        return ToolResult(success=True, output=output)


def _describe_params(operation: Operation) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    for param in operation.params:
        view: dict[str, Any] = {"name": param.name, "type": param.type, "description": param.description}
        if param.required:
            view["required"] = True
        if param.enum:
            view["enum"] = param.enum
        if param.maximum > 0:
            view["minimum"] = param.minimum
            view["maximum"] = param.maximum
        views.append(view)
    return views


def _unavailable_view(operation: Operation, reason: Withholding, access: Access) -> dict[str, str]:
    if reason.read_only:
        explanation = (
            "The user set the assistant to read-only; they can allow changes with the execution permission "
            "selector below the chat input."
        )
    elif reason.system_admin:
        explanation = "Requires system administrator permission; workspace owner/admin roles do not grant it."
    elif reason.role:
        explanation = f"Needs the {reason.role} workspace role or above; the user is {access.role}. A workspace admin can change their role."
    else:
        explanation = "Not available in this workspace."
    return {
        "id": operation.id,
        "risk": operation.risk,
        "summary": operation.summary,
        "reason": explanation,
    }


def _approval_policy(level: str) -> str:
    probe = (
        f" Operations with risk probe change nothing and run right away, but each does real work, "
        f"so a run may make at most {MAX_PROBES_PER_RUN}; use them to check a setup, not to poll."
    )
    if level == "read_only":
        return (
            " The user set the assistant to read-only, so only read and probe operations can run. If they "
            "ask for a change, say it is off and they can allow changes with the execution permission selector."
            + probe
        )
    if level == "auto_write":
        return " Write operations run right away, except those marked always-confirm; destructive operations ask first." + probe
    return (
        " Write and destructive operations ask for confirmation first. A user may allow the same write on "
        "the same knowledge base or agent for the rest of the conversation; destructive changes and "
        "always-confirm operations always ask."
        + probe
    )
