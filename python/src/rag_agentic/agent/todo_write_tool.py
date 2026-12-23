"""Structured retrieval-plan tool ported from the Go agent tool."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


TOOL_TODO_WRITE = "todo_write"
_STATUSES = frozenset({"pending", "in_progress", "completed", "skipped"})

_DESCRIPTION = """Use this tool to create and manage a structured task list for retrieval and research tasks. This helps you track progress, organize complex retrieval operations, and demonstrate thoroughness to the user.

**CRITICAL - Focus on Retrieval Tasks Only**:
- This tool is for tracking RETRIEVAL and RESEARCH tasks (e.g., searching knowledge bases, retrieving documents, gathering information)
- DO NOT include summary or synthesis tasks in todo_write - those are handled by the thinking tool
- Examples of appropriate tasks: "Search for X in knowledge base", "Retrieve information about Y", "Compare A and B"
- Examples of tasks to EXCLUDE: "Summarize findings", "Generate final answer", "Synthesize results" - these are for thinking tool

## When to Use This Tool
Use this tool proactively in these scenarios:

1. Complex multi-step tasks - When a task requires 3 or more distinct steps or actions
2. Non-trivial and complex tasks - Tasks that require careful planning or multiple operations
3. User explicitly requests todo list - When the user directly asks you to use the todo list
4. User provides multiple tasks - When users provide a list of things to be done (numbered or comma-separated)
5. After receiving new instructions - Immediately capture user requirements as todos
6. When you start working on a task - Mark it as in_progress BEFORE beginning work. Ideally you should only have one todo as in_progress at a time
7. After completing a task - Mark it as completed and add any new follow-up tasks discovered during implementation

## When NOT to Use This Tool

Skip using this tool when:
1. There is only a single, straightforward task
2. The task is trivial and tracking it provides no organizational benefit
3. The task is purely conversational or informational

## Task States and Management

1. **Task States**: Use these states:
  - pending: Task not yet started
  - in_progress: Currently working on (limit to ONE task at a time)
  - completed: Task finished successfully
  - skipped: Task deliberately not completed; account for it in the final response

2. Mark tasks in_progress before starting, update them as work proceeds, and mark them completed immediately after finishing.
3. Only mark a task completed when it is fully accomplished. Keep failed or unfinished work in progress.
4. Keep the task list focused on retrieval and research. Thinking and synthesis belong in the thinking tool."""

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task": {
            "type": "string",
            "description": "The complex task or question you need to create a plan for",
        },
        "steps": {
            "type": "array",
            "description": "Array of research plan steps with status tracking",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Unique identifier for this step (e.g., 'step1', 'step2')"},
                    "description": {"type": "string", "description": "Clear description of what to investigate or accomplish in this step"},
                    "status": {"type": "string", "description": "Status: pending, in_progress, completed, or skipped"},
                },
                "required": ["id", "description", "status"],
            },
        },
    },
    "required": ["steps"],
}


def _go_json(value: Any) -> str:
    """Match encoding/json compact output and its HTML-safe escaping."""
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _step_wire(step: Mapping[str, Any]) -> dict[str, str]:
    return {
        "id": step.get("id", ""),
        "description": step.get("description", ""),
        "status": step.get("status", ""),
    }


def generate_plan_output(task: str, steps: Sequence[Mapping[str, str]] | None) -> str:
    """Format plan progress using the Go tool's output contract."""
    output = f"Plan created\n\n**Task**: {task}\n\n"
    if not steps:
        output += (
            "Note: No specific steps provided. It is recommended to create 3-7 retrieval tasks for systematic research.\n\n"
            "Suggested retrieval workflow (focused on retrieval tasks, excluding summarization):\n"
            "1. Use search_knowledge to locate the relevant documents and passages\n"
            "2. Use read_document to read the key documents in full\n"
            "3. Use web_search to get supplementary information (if needed)\n"
            "\nNote: Summarization and synthesis are handled by the thinking tool. Do not add summarization tasks here.\n"
        )
        return output

    counts = {status: sum(step["status"] == status for step in steps) for status in _STATUSES}
    remaining = counts["pending"] + counts["in_progress"]
    output += "**Plan Steps**:\n\n"
    status_emoji = {"pending": "⏳", "in_progress": "🔄", "completed": "✅", "skipped": "⏭️"}
    for index, step in enumerate(steps, start=1):
        status = step["status"]
        output += f"  {index}. {status_emoji[status]} [{status}] {step['description']}\n"

    output += "\n=== Task Progress ===\n"
    output += f"Total: {len(steps)} tasks\n"
    output += f"✅ Completed: {counts['completed']}\n"
    output += f"🔄 In Progress: {counts['in_progress']}\n"
    output += f"⏳ Pending: {counts['pending']}\n"
    if counts["skipped"] > 0:
        output += f"⏭️ Skipped: {counts['skipped']}\n"

    output += "\n=== ⚠️ Important Reminder ===\n"
    if remaining > 0:
        output += f"**{remaining} tasks remaining!**\n\n"
        output += "**All remaining tasks must be completed before summarizing or drawing conclusions.**\n\n"
        output += "Next steps:\n"
        if counts["in_progress"] > 0:
            output += "- Continue completing tasks currently in progress\n"
        if counts["pending"] > 0:
            output += f"- Start processing {counts['pending']} pending tasks\n"
            output += "- Complete each task in order, do not skip\n"
        output += "- After completing each task, update todo_write to mark it as completed\n"
        output += "- Only generate the final summary after all remaining tasks are completed\n"
    elif counts["skipped"] > 0:
        output += "No tasks remain pending or in progress; skipped tasks were not completed.\n\n"
        output += "Account for the skipped tasks when synthesizing the findings.\n"
    else:
        output += "✅ **All tasks completed!**\n\n"
        output += "You can now:\n"
        output += "- Synthesize findings from all tasks\n"
        output += "- Generate a complete final answer or report\n"
        output += "- Ensure all aspects have been thoroughly researched\n"
    return output


class TodoWriteTool:
    def execute(self, arguments: Mapping[str, Any]) -> ToolResult:
        steps = arguments.get("steps")
        if steps is not None and not isinstance(steps, list):
            return ToolResult(success=False, error="Failed to parse args: steps must be an array")
        if steps is not None:
            for index, step in enumerate(steps, start=1):
                if not isinstance(step, Mapping):
                    return ToolResult(success=False, error=f"Failed to parse args: step {index} must be an object")
                for field_name in ("id", "description", "status"):
                    if field_name in step and not isinstance(step[field_name], str):
                        return ToolResult(
                            success=False,
                            error=f"Failed to parse args: step {index} {field_name} must be a string",
                        )
                status = step.get("status", "")
                if status not in _STATUSES:
                    return ToolResult(
                        success=False,
                        error=(
                            f'Invalid status "{status}" for step {index}; use '
                            "pending, in_progress, completed, or skipped"
                        ),
                    )

        task = arguments.get("task", "")
        if not isinstance(task, str):
            return ToolResult(success=False, error="Failed to parse args: task must be a string")
        task = task or "No task description provided"
        plan_steps = None if steps is None else [_step_wire(step) for step in steps]
        return ToolResult(
            success=True,
            output=generate_plan_output(task, plan_steps),
            data={
                "task": task,
                "steps": plan_steps,
                "steps_json": _go_json(plan_steps),
                "total_steps": len(plan_steps or []),
                "plan_created": True,
                "display_type": "plan",
            },
        )


class _TodoWriteHandler:
    def __init__(self, tool: TodoWriteTool) -> None:
        self._tool = tool

    def __call__(self, arguments: Mapping[str, Any]) -> ToolResult:
        return self._tool.execute(arguments)


class TodoWriteToolSet:
    """Expose todo_write only when selected by the agent's tool allowlist."""

    def __init__(self) -> None:
        self._tool = TodoWriteTool()
        self.definitions = [Tool(type="function", function=FunctionDef(TOOL_TODO_WRITE, _DESCRIPTION, _PARAMETERS))]
        self.handlers = {TOOL_TODO_WRITE: _TodoWriteHandler(self._tool)}
