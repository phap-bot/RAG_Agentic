"""Model-facing tools for parent-controlled child-agent collaboration."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any

from rag_agentic.agent.collaboration_runtime import (
    CollaborationChildBinding,
    CollaborationParentBinding,
)
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


_TOOL_SPECS: tuple[tuple[str, str, dict[str, Any], tuple[str, ...]], ...] = (
    (
        "spawn_agent",
        "Start a child task asynchronously. Omit agent_id to inherit this agent's effective model, instructions, tools, and authorized scope. Supply agent_id to use an existing authorized reasoning-agent template. Children have separate conversations and receive only the self-contained assignment. Limits are enforced by the runtime.",
        {
            "agent_id": {"type": "string", "description": "Optional reasoning-agent template ID."},
            "task_name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,47}$"},
            "message": {"type": "string", "description": "Self-contained task and required context; maximum 16000 UTF-8 bytes."},
        },
        ("task_name", "message"),
    ),
    (
        "list_agents",
        "Read child instances and their current run status. This does not consume messages or include transcripts and final answers.",
        {"path_prefix": {"type": "string", "description": "Omit or /root for all children; task_name or /root/task_name selects one child."}},
        (),
    ),
    (
        "send_message",
        "Queue guidance for a child without starting an idle turn. Success means queued, not processed. Use expected_run_id from list_agents to reject stale commands.",
        {
            "target": {"type": "string", "description": "Child member_id, task_name, or /root/task_name."},
            "message": {"type": "string", "description": "Guidance or progress report; maximum 16000 UTF-8 bytes."},
            "expected_run_id": {"type": "string", "description": "Optional current run ID from list_agents."},
        },
        ("target", "message"),
    ),
    (
        "followup_task",
        "Give an existing child a follow-up task. Idle completed children start another run; queued, running, or waiting children receive guidance. Use expected_run_id to reject stale commands.",
        {
            "target": {"type": "string", "description": "Existing child member_id, task_name, or /root/task_name."},
            "message": {"type": "string", "description": "Next task or active-task guidance; maximum 16000 UTF-8 bytes."},
            "expected_run_id": {"type": "string", "description": "Optional current run ID from list_agents."},
        },
        ("target", "message"),
    ),
    (
        "interrupt_agent",
        "Request cancellation of a child's current turn while retaining the instance for later followup_task. Check list_agents to confirm terminal status. Committed effects cannot be undone.",
        {
            "target": {"type": "string", "description": "Child member_id, task_name, or /root/task_name."},
            "expected_run_id": {"type": "string", "description": "Optional current run ID, protecting a newer turn from stale cancellation."},
        },
        ("target",),
    ),
    (
        "wait_agent",
        "Wait for a child message/outcome, approval or input state change, user steer, cancellation, or timeout. This waits on the shared mailbox and returns flags only; event bodies are injected into the next model request. Default 30000 ms, range 1000–60000 ms.",
        {"timeout_ms": {"type": "integer", "minimum": 1000, "maximum": 60000, "description": "Maximum wait in milliseconds; defaults to 30000."}},
        (),
    ),
)
_CHILD_TOOL_SPECS: tuple[tuple[str, str, dict[str, Any], tuple[str, ...]], ...] = (
    (
        "send_message",
        "Queue a message to your parent assistant at /root. The runtime wakes a pending "
        "parent wait and delivers it before the next model call. Success acknowledges "
        "queuing, not a reply or completion; your turn continues. Cancelled or "
        "superseded runs cannot send messages. This does not resolve approval/input requests.",
        {
            "target": {"type": "string", "enum": ["/root"], "description": "Your parent assistant. Always /root."},
            "message": {"type": "string", "description": "Progress, finding or blocker; maximum 16000 UTF-8 bytes."},
        },
        ("target", "message"),
    ),
)


class CollaborationToolHandler:
    """Execute one scoped collaboration operation with a call-stable request key."""

    def __init__(
        self,
        name: str,
        binding: CollaborationParentBinding | CollaborationChildBinding,
        resolve_agent: Callable[[str], str] | None,
    ) -> None:
        self.name = name
        self.binding = binding
        self.resolve_agent = resolve_agent
        self.specs = _CHILD_TOOL_SPECS if isinstance(binding, CollaborationChildBinding) else _TOOL_SPECS

    def execute_with_context(
        self, arguments: Mapping[str, Any], context: ToolCallContext,
    ) -> ToolResult:
        try:
            self._validate_arguments(arguments)
            key = self._request_key(context)
            if isinstance(self.binding, CollaborationChildBinding):
                if self.name != "send_message" or self._string(arguments, "target") != "/root":
                    raise ValueError("child agents may only send messages to /root")
                content = self._string(arguments, "message")
                self.binding.message_parent(key, content)
                return self._success({"queued": True})
            if self.name == "spawn_agent":
                return self._spawn(key, arguments)
            if self.name == "list_agents":
                prefix = self._string(arguments, "path_prefix", required=False)
                return self._success(self.binding.list_agents(prefix))
            if self.name in {"send_message", "followup_task"}:
                target = self._string(arguments, "target")
                if target == "/root":
                    raise ValueError("parent agents cannot send messages to /root")
                run_id = self.binding.runtime.send(
                    self.binding.scope,
                    key,
                    target,
                    self._string(arguments, "message"),
                    self._string(arguments, "expected_run_id", required=False),
                    followup=self.name == "followup_task",
                    parent_owner=self.binding.owner,
                )
                return self._success({"run_id": run_id})
            if self.name == "interrupt_agent":
                self.binding.runtime.interrupt(
                    self.binding.scope,
                    self._string(arguments, "target"),
                    self._string(arguments, "expected_run_id", required=False),
                    parent_owner=self.binding.owner,
                )
                return self._success({"cancellation_requested": True})
            if self.name == "wait_agent":
                timeout_ms = arguments.get("timeout_ms", 30000)
                if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 1000 <= timeout_ms <= 60000:
                    raise ValueError("timeout_ms must be between 1000 and 60000")
                if context.snapshot_bytes is None:
                    raise ValueError("safe collaboration wait checkpoint is unavailable")
                self.binding.save_wait_for(context.snapshot_bytes, timedelta(milliseconds=timeout_ms))
                updated, interrupted = self.binding.wait_for_update(
                    max(self.binding.wait_cursor, self.binding.seen),
                    timeout_ms / 1000,
                    context.cancellation_event,
                )
                self.binding.clear_wait()
                return self._success({
                    "updated": updated,
                    "timed_out": not updated and not interrupted,
                    "interrupted": interrupted,
                })
            return ToolResult(success=False, error=f"unknown collaboration tool: {self.name}")
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))

    def _spawn(self, key: str, arguments: Mapping[str, Any]) -> ToolResult:
        if self.resolve_agent is None:
            raise RuntimeError("agent resolver unavailable")
        agent_id = self._string(arguments, "agent_id", required=False)
        config = self.resolve_agent(agent_id)
        task_name = self._string(arguments, "task_name")
        member_id = self.binding.runtime.spawn(
            self.binding.scope,
            key,
            task_name,
            agent_id,
            config,
            self._string(arguments, "message"),
            parent_owner=self.binding.owner,
        )
        return self._success({
            "member_id": member_id,
            "task_name": task_name,
            "agent_path": "/root/" + task_name,
        })

    def _request_key(self, context: ToolCallContext) -> str:
        call_id = context.tool_call_id.strip()
        fallback_message_id = (
            self.binding.scope.id
            if isinstance(self.binding, CollaborationParentBinding)
            else self.binding.work.run.message_id
        )
        message_id = context.message_id.strip() or fallback_message_id
        if not call_id:
            raise ValueError("collaboration tool call is missing its stable call ID")
        return f"{message_id}:{context.iteration}:{call_id}:{self.name}"

    def _validate_arguments(self, arguments: Mapping[str, Any]) -> None:
        spec = next((item for item in self.specs if item[0] == self.name), None)
        if spec is None:
            raise ValueError(f"unknown collaboration tool: {self.name}")
        _, _, properties, required = spec
        unknown = set(arguments) - set(properties)
        if unknown:
            raise ValueError("unsupported arguments: " + ", ".join(sorted(unknown)))
        missing = [name for name in required if name not in arguments]
        if missing:
            raise ValueError("missing required arguments: " + ", ".join(missing))
        for name, value in arguments.items():
            expected_type = properties[name]["type"]
            if expected_type == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{name} must be an integer")
            elif not isinstance(value, str):
                raise ValueError(f"{name} must be a string")

    @staticmethod
    def _string(arguments: Mapping[str, Any], name: str, *, required: bool = True) -> str:
        value = arguments.get(name, "")
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string")
        if required and not value.strip():
            raise ValueError(f"{name} is required")
        return value

    @staticmethod
    def _success(value: Any) -> ToolResult:
        return ToolResult(
            success=True,
            output=json.dumps(value, ensure_ascii=False, separators=(",", ":")),
            data=value if isinstance(value, dict) else None,
        )


class CollaborationToolSet:
    """Definitions and per-turn handlers for parent collaboration tools."""

    def __init__(
        self,
        binding: CollaborationParentBinding | CollaborationChildBinding,
        resolve_agent: Callable[[str], str] | None = None,
    ) -> None:
        specs = _CHILD_TOOL_SPECS if isinstance(binding, CollaborationChildBinding) else _TOOL_SPECS
        self.handlers = {
            name: CollaborationToolHandler(name, binding, resolve_agent)
            for name, *_ in specs
        }
        self.definitions = [
            Tool(
                type="function",
                function=FunctionDef(
                    name=name,
                    description=description,
                    parameters={
                        "type": "object",
                        "properties": properties,
                        "required": list(required),
                        "additionalProperties": False,
                    },
                ),
            )
            for name, description, properties, required in specs
        ]
