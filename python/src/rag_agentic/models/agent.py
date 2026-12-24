"""Agent transcript and execution state contracts.

Ported from Tencent/WeKnora's ``internal/types/agent.go`` and the related
prompt and chat usage contracts (see the repository LICENSE). ``to_wire``
methods preserve the Go JSON names, zero values, ``omitempty`` behavior, and
runtime-only exclusions used by persisted agent steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from rag_agentic.models.api import TokenUsage


def _time_to_wire(value: datetime) -> str:
    """Render a timestamp in the RFC 3339 form used by Go's time JSON codec."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    rendered = value.isoformat()
    if value.utcoffset() == timezone.utc.utcoffset(value):
        rendered = rendered.removesuffix("+00:00") + "Z"
    return rendered


def _token_usage_to_wire(value: TokenUsage) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "prompt_tokens": value.prompt_tokens,
        "completion_tokens": value.completion_tokens,
        "total_tokens": value.total_tokens,
        "cache_reported": value.cache_reported,
    }
    for name in ("cached_tokens", "cache_read_tokens", "cache_write_tokens", "cache_miss_tokens"):
        count = getattr(value, name)
        if count:
            wire[name] = count
    if value.cache_status:
        wire["cache_status"] = value.cache_status
    if value.context_token_scale:
        wire["context_token_scale"] = value.context_token_scale
    return wire


def _items_to_wire(values: list[Any]) -> list[Any]:
    return [item.to_wire() if hasattr(item, "to_wire") else item for item in values]


@dataclass
class ToolResult:
    """Tool outcome; live-only image, file, and suspension data is excluded."""

    success: bool = False
    output: str = ""
    data: Mapping[str, Any] | None = None
    error: str = ""
    images: list[str] = field(default_factory=list)
    output_files: list[str] | None = field(default=None, repr=False)
    image_descriptions: list[str] = field(default_factory=list, repr=False)
    image_detail: str = field(default="", repr=False)
    image_focus: str = field(default="", repr=False)
    # Runtime-only observations used by the tool-loop progress detector.
    # Keep them out of snapshots and model-visible tool result JSON.
    shell_output_digest: bytes | None = field(default=None, repr=False)
    wait_pending: bool = field(default=False, repr=False)
    poll_pending: bool = field(default=False, repr=False)
    suspend: Any = field(default=None, repr=False)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"success": self.success, "output": self.output}
        if self.data is not None:
            wire["data"] = dict(self.data)
        if self.error:
            wire["error"] = self.error
        if self.images:
            wire["images"] = list(self.images)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> ToolResult:
        return cls(
            success=bool(value.get("success", False)),
            output=str(value.get("output", "")),
            data=value.get("data"),
            error=str(value.get("error", "")),
            images=list(value.get("images") or []),
        )


@dataclass
class ToolCallTarget:
    """Resolved invocation target without rewriting the model's original call."""

    name: str = ""
    args: Mapping[str, Any] = field(default_factory=dict)
    service_name: str = ""
    tool_name: str = ""

    def to_wire(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "args": dict(self.args),
            "service_name": self.service_name,
            "tool_name": self.tool_name,
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> ToolCallTarget:
        return cls(
            name=str(value.get("name", "")),
            args=value.get("args") or {},
            service_name=str(value.get("service_name", "")),
            tool_name=str(value.get("tool_name", "")),
        )


@dataclass
class AgentToolCall:
    """Executed tool call persisted on one agent step."""

    id: str = ""
    name: str = ""
    args: Mapping[str, Any] | None = None
    result: ToolResult | None = None
    duration: int = 0
    target: ToolCallTarget | None = None
    reflection: str = ""
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)
    # Exact decoded/repaired JSON sent by the assistant. The live loop guard
    # uses it like Go's tool-loop detector; persistence keeps normalized args.
    raw_arguments: str | None = field(default=None, repr=False, compare=False)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "args": dict(self.args) if self.args is not None else None,
            "result": self.result.to_wire() if self.result is not None else None,
            "duration": self.duration,
        }
        if self.target is not None:
            wire["target"] = self.target.to_wire()
        if self.reflection:
            wire["reflection"] = self.reflection
        if self.provider_metadata:
            wire["provider_metadata"] = dict(self.provider_metadata)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AgentToolCall:
        raw_result = value.get("result")
        raw_target = value.get("target")
        return cls(
            id=str(value.get("id", "")),
            name=str(value.get("name", "")),
            args=value.get("args"),
            result=ToolResult.from_wire(raw_result) if isinstance(raw_result, Mapping) else None,
            duration=int(value.get("duration", 0)),
            target=ToolCallTarget.from_wire(raw_target) if isinstance(raw_target, Mapping) else None,
            reflection=str(value.get("reflection", "")),
            provider_metadata=value.get("provider_metadata") or {},
        )


@dataclass(frozen=True, slots=True)
class SelectedDocumentInfo:
    """Prompt-safe metadata for a user-selected document mention."""

    knowledge_id: str
    knowledge_base_id: str = ""
    title: str = ""
    file_name: str = ""
    file_type: str = ""


@dataclass
class BackgroundInjection:
    """Background-work message delivered before an agent response."""

    content: str = ""
    ack_ids: list[str] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"content": self.content}
        if self.ack_ids:
            wire["ack_ids"] = list(self.ack_ids)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> BackgroundInjection:
        return cls(
            content=str(value.get("content", "")),
            ack_ids=list(value.get("ack_ids") or []),
        )


@dataclass
class HostApprovalSnapshot:
    """Host action details attached to a persisted approval decision."""

    reason: str = ""
    allow_session: bool = False
    command: str = ""
    cwd: str = ""
    grant_path: str = ""
    grant_access: str = ""
    denial_snippet: str = ""
    first_attempt_ran: bool = False
    session_rules: list[str] = field(default_factory=list)
    reviewer: str = ""
    risk_level: str = ""
    tool: str = ""
    file_path: str = ""
    write_mode: str = ""
    write_bytes: int = 0

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"reason": self.reason, "allow_session": self.allow_session}
        for name in (
            "command", "cwd", "grant_path", "grant_access", "denial_snippet",
            "reviewer", "risk_level", "tool", "file_path", "write_mode",
        ):
            value = getattr(self, name)
            if value:
                wire[name] = value
        if self.first_attempt_ran:
            wire["first_attempt_ran"] = True
        if self.session_rules:
            wire["session_rules"] = list(self.session_rules)
        if self.write_bytes:
            wire["write_bytes"] = self.write_bytes
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> HostApprovalSnapshot:
        return cls(
            reason=str(value.get("reason", "")),
            allow_session=bool(value.get("allow_session", False)),
            command=str(value.get("command", "")),
            cwd=str(value.get("cwd", "")),
            grant_path=str(value.get("grant_path", "")),
            grant_access=str(value.get("grant_access", "")),
            denial_snippet=str(value.get("denial_snippet", "")),
            first_attempt_ran=bool(value.get("first_attempt_ran", False)),
            session_rules=list(value.get("session_rules") or []),
            reviewer=str(value.get("reviewer", "")),
            risk_level=str(value.get("risk_level", "")),
            tool=str(value.get("tool", "")),
            file_path=str(value.get("file_path", "")),
            write_mode=str(value.get("write_mode", "")),
            write_bytes=int(value.get("write_bytes", 0)),
        )


@dataclass
class ToolApprovalRecord:
    """One user decision for a tool call, persisted with its agent step."""

    pending_id: str = ""
    tool_call_id: str = ""
    kind: str = ""
    service_name: str = ""
    mcp_tool_name: str = ""
    description: str = ""
    args_json: str = ""
    timeout_seconds: int = 0
    requested_at: int = 0
    host: HostApprovalSnapshot | None = None
    resolved: bool = False
    approved: bool = False
    reason: str = ""
    timed_out: bool = False
    canceled: bool = False
    scope: str = ""
    risk_level: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"pending_id": self.pending_id}
        for name in (
            "tool_call_id", "kind", "service_name", "mcp_tool_name", "description",
            "args_json", "reason", "scope", "risk_level",
        ):
            value = getattr(self, name)
            if value:
                wire[name] = value
        if self.timeout_seconds:
            wire["timeout_seconds"] = self.timeout_seconds
        if self.requested_at:
            wire["requested_at"] = self.requested_at
        if self.host is not None:
            wire["host"] = self.host.to_wire()
        for name in ("resolved", "approved", "timed_out", "canceled"):
            if getattr(self, name):
                wire[name] = True
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> ToolApprovalRecord:
        raw_host = value.get("host")
        return cls(
            pending_id=str(value.get("pending_id", "")),
            tool_call_id=str(value.get("tool_call_id", "")),
            kind=str(value.get("kind", "")),
            service_name=str(value.get("service_name", "")),
            mcp_tool_name=str(value.get("mcp_tool_name", "")),
            description=str(value.get("description", "")),
            args_json=str(value.get("args_json", "")),
            timeout_seconds=int(value.get("timeout_seconds", 0)),
            requested_at=int(value.get("requested_at", 0)),
            host=HostApprovalSnapshot.from_wire(raw_host) if isinstance(raw_host, Mapping) else None,
            resolved=bool(value.get("resolved", False)),
            approved=bool(value.get("approved", False)),
            reason=str(value.get("reason", "")),
            timed_out=bool(value.get("timed_out", False)),
            canceled=bool(value.get("canceled", False)),
            scope=str(value.get("scope", "")),
            risk_level=str(value.get("risk_level", "")),
        )


@dataclass
class AgentStep:
    """One iteration of the ReAct loop and the replay data it produced."""

    iteration: int = 0
    thought: str = ""
    tool_calls: list[AgentToolCall] = field(default_factory=list)
    timestamp: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    progress: str = ""
    progress_event_id: str = ""
    user_messages_before: list[str] = field(default_factory=list)
    background_injections: list[BackgroundInjection] = field(default_factory=list)
    background_seen_ids: list[str] = field(default_factory=list)
    intermediate_answer: bool = False
    reasoning_content: str = ""
    reasoning_signature: str = ""
    reasoning_metadata: Mapping[str, Any] = field(default_factory=dict)
    approvals: list[ToolApprovalRecord] = field(default_factory=list)
    truncated: bool = False
    # Runtime-only route issuer; omitted from persisted agent snapshots.
    replay_model_key: str = field(default="", repr=False, compare=False)

    def get_observations(self) -> list[str]:
        """Collect non-empty tool output and reflection notes in call order."""
        observations: list[str] = []
        for call in self.tool_calls:
            if call.result is not None and call.result.output:
                observations.append(call.result.output)
            if call.reflection:
                observations.append("Reflection: " + call.reflection)
        return observations

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AgentStep:
        timestamp_value = value.get("timestamp")
        if isinstance(timestamp_value, datetime):
            timestamp = timestamp_value
        elif isinstance(timestamp_value, str) and timestamp_value:
            timestamp = datetime.fromisoformat(
                timestamp_value[:-1] + "+00:00" if timestamp_value.endswith("Z") else timestamp_value
            )
        else:
            timestamp = datetime.min.replace(tzinfo=timezone.utc)

        def records(name: str, constructor):
            return [
                constructor.from_wire(item)
                for item in value.get(name, []) or []
                if isinstance(item, Mapping)
            ]

        return cls(
            iteration=int(value.get("iteration", 0)),
            thought=str(value.get("thought", "")),
            tool_calls=records("tool_calls", AgentToolCall),
            timestamp=timestamp,
            progress=str(value.get("progress", "")),
            progress_event_id=str(value.get("progress_event_id", "")),
            user_messages_before=list(value.get("user_messages_before") or []),
            background_injections=records("background_injections", BackgroundInjection),
            background_seen_ids=list(value.get("background_seen_ids") or []),
            intermediate_answer=bool(value.get("intermediate_answer", False)),
            reasoning_content=str(value.get("reasoning_content", "")),
            reasoning_signature=str(value.get("reasoning_signature", "")),
            reasoning_metadata=value.get("reasoning_metadata") or {},
            approvals=records("approvals", ToolApprovalRecord),
            truncated=bool(value.get("truncated", False)),
        )

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "iteration": self.iteration,
            "thought": self.thought,
            "tool_calls": [call.to_wire() for call in self.tool_calls],
            "timestamp": _time_to_wire(self.timestamp),
        }
        optional_strings = {
            "progress": self.progress,
            "progress_event_id": self.progress_event_id,
            "reasoning_content": self.reasoning_content,
            "reasoning_signature": self.reasoning_signature,
        }
        wire.update({name: value for name, value in optional_strings.items() if value})
        optional_lists = {
            "user_messages_before": self.user_messages_before,
            "background_injections": self.background_injections,
            "background_seen_ids": self.background_seen_ids,
            "approvals": self.approvals,
        }
        for name, values in optional_lists.items():
            if values:
                wire[name] = _items_to_wire(values)
        if self.intermediate_answer:
            wire["intermediate_answer"] = True
        if self.reasoning_metadata:
            wire["reasoning_metadata"] = dict(self.reasoning_metadata)
        if self.truncated:
            wire["truncated"] = True
        return wire


@dataclass
class AgentState:
    """Mutable state for one agent turn; runtime-only fields stay off the wire."""

    current_round: int = 0
    round_steps: list[AgentStep] = field(default_factory=list)
    is_complete: bool = False
    final_answer: str = ""
    knowledge_refs: list[Any] = field(default_factory=list)
    turn_usage: TokenUsage = field(default_factory=TokenUsage)
    pending_steer_messages: list[str] = field(default_factory=list, repr=False)
    pending_background: list[BackgroundInjection] = field(default_factory=list, repr=False)
    user_messages: dict[str, str] = field(default_factory=dict, repr=False)
    turn_query: str = field(default="", repr=False)
    turn_image_urls: list[str] = field(default_factory=list, repr=False)
    suspended: Any = field(default=None, repr=False)
    suspended_step: AgentStep | None = field(default=None, repr=False)
    suspension_snapshot: Any = field(default=None, repr=False)
    # Mirrors Go's json:"-" stop reason for final synthesis and telemetry.
    tool_loop_stop: str = field(default="", repr=False)

    def to_wire(self) -> dict[str, Any]:
        """Serialize durable turn state, excluding in-flight runtime details."""
        refs = [
            ref.to_wire() if hasattr(ref, "to_wire") else ref
            for ref in self.knowledge_refs
        ]
        return {
            "current_round": self.current_round,
            "round_steps": [step.to_wire() for step in self.round_steps],
            "is_complete": self.is_complete,
            "final_answer": self.final_answer,
            "knowledge_refs": refs,
            "turn_usage": _token_usage_to_wire(self.turn_usage),
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AgentState:
        raw_usage = value.get("turn_usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
            cached_tokens=int(raw_usage.get("cached_tokens", 0)),
            cache_read_tokens=int(raw_usage.get("cache_read_tokens", 0)),
            cache_write_tokens=int(raw_usage.get("cache_write_tokens", 0)),
            cache_miss_tokens=int(raw_usage.get("cache_miss_tokens", 0)),
            cache_reported=bool(raw_usage.get("cache_reported", False)),
            cache_status=str(raw_usage.get("cache_status", "")),
            context_token_scale=float(raw_usage.get("context_token_scale", 0.0)),
        )
        steps = [
            AgentStep.from_wire(step)
            for step in value.get("round_steps", []) or []
            if isinstance(step, Mapping)
        ]
        return cls(
            current_round=int(value.get("current_round", 0)),
            round_steps=steps,
            is_complete=bool(value.get("is_complete", False)),
            final_answer=str(value.get("final_answer", "")),
            knowledge_refs=list(value.get("knowledge_refs") or []),
            turn_usage=usage,
        )
