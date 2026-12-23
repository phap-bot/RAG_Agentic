"""Stateful sequential-thinking tool exposed to the agent for one turn.

This ports ``internal/agent/tools/sequentialthinking.go``. The tool records
steps and branch membership for the lifetime of its tool set and returns the
same progress fields consumed by the Go agent UI.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_THINKING = "thinking"

_DESCRIPTION = """A detailed tool for dynamic and reflective problem-solving through thoughts.

Use it to break down complex problems, plan with room for revision, explore
alternative approaches, and verify a solution hypothesis. Each thought can
build on, question, or revise earlier insights. Adjust total_thoughts as the
problem changes. When thinking is complete, provide the final answer as a
normal reply without another tool call; never put the final answer in thought."""

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {
            "type": "string",
            "description": (
                "Your current thinking step in natural, user-friendly language. "
                "Describe what you are trying to find and why, without mentioning tool names."
            ),
        },
        "next_thought_needed": {"type": "boolean", "description": "Whether another thought step is needed"},
        "thought_number": {"type": "integer", "minimum": 1},
        "total_thoughts": {"type": "integer", "minimum": 1},
        "is_revision": {"type": "boolean"},
        "revises_thought": {"type": "integer", "minimum": 1},
        "branch_from_thought": {"type": "integer", "minimum": 1},
        "branch_id": {"type": "string"},
        "needs_more_thoughts": {"type": "boolean"},
    },
    "required": ["thought", "next_thought_needed", "thought_number", "total_thoughts"],
}


@dataclass(frozen=True, slots=True)
class SequentialThinkingInput:
    thought: str
    next_thought_needed: bool
    thought_number: int
    total_thoughts: int
    is_revision: bool = False
    revises_thought: int | None = None
    branch_from_thought: int | None = None
    branch_id: str = ""
    needs_more_thoughts: bool = False

    @classmethod
    def from_arguments(cls, arguments: Mapping[str, Any]) -> SequentialThinkingInput:
        return cls(
            thought=arguments.get("thought", "") if isinstance(arguments.get("thought", ""), str) else "",
            next_thought_needed=arguments.get("next_thought_needed", False),
            thought_number=arguments.get("thought_number", 0),
            total_thoughts=arguments.get("total_thoughts", 0),
            is_revision=arguments.get("is_revision", False),
            revises_thought=arguments.get("revises_thought"),
            branch_from_thought=arguments.get("branch_from_thought"),
            branch_id=arguments.get("branch_id", "") if isinstance(arguments.get("branch_id", ""), str) else "",
            needs_more_thoughts=arguments.get("needs_more_thoughts", False),
        )

    def to_wire(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "thought": self.thought,
            "next_thought_needed": self.next_thought_needed,
            "thought_number": self.thought_number,
            "total_thoughts": self.total_thoughts,
        }
        for key in ("is_revision", "revises_thought", "branch_from_thought", "branch_id", "needs_more_thoughts"):
            item = getattr(self, key)
            if item not in (None, "", False):
                value[key] = item
        return value


class SequentialThinkingTool:
    """Record ordered thoughts and optional named branches."""

    def __init__(self) -> None:
        self.thought_history: list[SequentialThinkingInput] = []
        self.branches: dict[str, list[SequentialThinkingInput]] = {}

    def validate_arguments(self, arguments: Mapping[str, Any]) -> str:
        try:
            input_data = SequentialThinkingInput.from_arguments(arguments)
        except (TypeError, ValueError):
            return "invalid thinking arguments"
        if not input_data.thought:
            return "invalid thought: must be a non-empty string"
        if type(input_data.next_thought_needed) is not bool:
            return "next_thought_needed must be a boolean"
        if type(input_data.thought_number) is not int or input_data.thought_number < 1:
            return "invalid thoughtNumber: must be >= 1"
        if type(input_data.total_thoughts) is not int or input_data.total_thoughts < 1:
            return "invalid totalThoughts: must be >= 1"
        for field_name in ("is_revision", "needs_more_thoughts"):
            if type(getattr(input_data, field_name)) is not bool:
                return f"{field_name} must be a boolean"
        for field_name in ("revises_thought", "branch_from_thought"):
            value = getattr(input_data, field_name)
            if value is not None and (type(value) is not int or value < 1):
                return f"{field_name} must be an integer >= 1"
        if not isinstance(arguments.get("branch_id", ""), str):
            return "branch_id must be a string"
        return ""

    def execute(self, arguments: Mapping[str, Any]) -> ToolResult:
        validation_error = self.validate_arguments(arguments)
        if validation_error:
            return ToolResult(success=False, error="Validation failed: " + validation_error)

        input_data = SequentialThinkingInput.from_arguments(arguments)
        if input_data.thought_number > input_data.total_thoughts:
            input_data = replace(input_data, total_thoughts=input_data.thought_number)
        self.thought_history.append(input_data)
        if input_data.branch_from_thought is not None and input_data.branch_id:
            self.branches.setdefault(input_data.branch_id, []).append(input_data)

        incomplete = (
            input_data.next_thought_needed
            or input_data.needs_more_thoughts
            or input_data.thought_number < input_data.total_thoughts
        )
        return ToolResult(
            success=True,
            output=(
                "Thought process recorded - unfinished steps remain, continue exploring and calling tools"
                if incomplete
                else "Thought process recorded"
            ),
            data={
                "thought_number": input_data.thought_number,
                "total_thoughts": input_data.total_thoughts,
                "next_thought_needed": input_data.next_thought_needed,
                "branches": list(self.branches),
                "thought_history_length": len(self.thought_history),
                "display_type": "thinking",
                "thought": input_data.thought,
                "incomplete_steps": incomplete,
            },
        )


class _SequentialThinkingHandler:
    def __init__(self, tool: SequentialThinkingTool) -> None:
        self.tool = tool

    def __call__(self, arguments: Mapping[str, Any]) -> ToolResult:
        return self.tool.execute(arguments)


class SequentialThinkingToolSet:
    """Bind a fresh thinking history to one agent turn."""

    def __init__(self) -> None:
        self._tool = SequentialThinkingTool()
        self.definitions = [Tool(type="function", function=FunctionDef(TOOL_THINKING, _DESCRIPTION, _PARAMETERS))]
        self.handlers = {TOOL_THINKING: _SequentialThinkingHandler(self._tool)}
