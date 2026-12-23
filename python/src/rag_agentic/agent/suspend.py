"""Durable state for an agent run paused while a tool waits for user input.

The wire field names and version match ``internal/agent/suspend.go``. The
snapshot contains durable model inputs only; request-local model context
handles are regenerated when a run resumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from typing import Any, Mapping

from rag_agentic.models.agent import AgentStep, AgentToolCall, TokenUsage, ToolResult


RUN_SNAPSHOT_VERSION = 1
_JSON_NUL_ESCAPE = b"\\u0000"


def strip_json_nul(data: bytes) -> bytes:
    """Remove escaped NULs rejected by PostgreSQL jsonb without changing literals.

    Copy escaped byte pairs as a unit so a literal backslash followed by the
    characters ``u0000`` remains intact, matching Go's snapshot encoder.
    """
    if _JSON_NUL_ESCAPE not in data:
        return data
    result = bytearray()
    index = 0
    while index < len(data):
        if data[index] != ord("\\") or index + 1 >= len(data):
            result.append(data[index])
            index += 1
        elif data.startswith(_JSON_NUL_ESCAPE, index):
            index += len(_JSON_NUL_ESCAPE)
        else:
            result.extend(data[index : index + 2])
            index += 2
    return bytes(result)


def encode_run_snapshot(snapshot: RunSnapshot) -> bytes:
    """Encode durable snapshot JSON after removing PostgreSQL-invalid NULs."""
    encoded = json.dumps(snapshot.to_wire(), ensure_ascii=False, separators=(",", ":"))
    return strip_json_nul(encoded.encode("utf-8"))


def _mapping_items(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _token_usage_to_wire(usage: TokenUsage) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cache_reported": usage.cache_reported,
    }
    for name in ("cached_tokens", "cache_read_tokens", "cache_write_tokens", "cache_miss_tokens"):
        value = getattr(usage, name)
        if value:
            wire[name] = value
    if usage.cache_status:
        wire["cache_status"] = usage.cache_status
    if usage.context_token_scale:
        wire["context_token_scale"] = usage.context_token_scale
    return wire


def _token_usage_from_wire(value: Any) -> TokenUsage:
    raw = value if isinstance(value, Mapping) else {}
    return TokenUsage(
        prompt_tokens=int(raw.get("prompt_tokens", 0)),
        completion_tokens=int(raw.get("completion_tokens", 0)),
        total_tokens=int(raw.get("total_tokens", 0)),
        cached_tokens=int(raw.get("cached_tokens", 0)),
        cache_read_tokens=int(raw.get("cache_read_tokens", 0)),
        cache_write_tokens=int(raw.get("cache_write_tokens", 0)),
        cache_miss_tokens=int(raw.get("cache_miss_tokens", 0)),
        cache_reported=bool(raw.get("cache_reported", False)),
        cache_status=str(raw.get("cache_status", "")),
        context_token_scale=float(raw.get("context_token_scale", 0.0)),
    )


@dataclass
class CollaborationDelivery:
    """Collaboration input's exact position in the model transcript."""

    before_step: int = 0
    before_users: bool = False
    events: list[Mapping[str, Any]] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "before_step": self.before_step,
            "events": [dict(event) for event in self.events],
        }
        if self.before_users:
            wire["before_users"] = True
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> CollaborationDelivery:
        return cls(
            before_step=int(value.get("before_step", 0)),
            before_users=bool(value.get("before_users", False)),
            events=_mapping_items(value.get("events")),
        )


@dataclass
class PendingCall:
    """One model tool call captured before it executes or while it is blocked."""

    id: str = ""
    name: str = ""
    arguments: str = ""
    unresolved_handles: list[str] = field(default_factory=list)
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"id": self.id, "name": self.name, "arguments": self.arguments}
        if self.unresolved_handles:
            wire["unresolved_handles"] = list(self.unresolved_handles)
        if self.provider_metadata:
            wire["provider_metadata"] = dict(self.provider_metadata)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> PendingCall:
        return cls(
            id=str(value.get("id", "")),
            name=str(value.get("name", "")),
            arguments=str(value.get("arguments", "")),
            unresolved_handles=list(value.get("unresolved_handles") or []),
            provider_metadata=value.get("provider_metadata") or {},
        )


@dataclass
class PendingRound:
    """The interrupted round plus tool calls in original model order."""

    step: AgentStep = field(default_factory=AgentStep)
    calls: list[PendingCall] = field(default_factory=list)
    blocked_index: int = 0

    def to_wire(self) -> dict[str, Any]:
        return {
            "step": self.step.to_wire(),
            "calls": [call.to_wire() for call in self.calls],
            "blocked_index": self.blocked_index,
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> PendingRound:
        raw_step = value.get("step")
        return cls(
            step=AgentStep.from_wire(raw_step) if isinstance(raw_step, Mapping) else AgentStep(),
            calls=[PendingCall.from_wire(item) for item in _mapping_items(value.get("calls"))],
            blocked_index=int(value.get("blocked_index", 0)),
        )


@dataclass
class RunSnapshot:
    """Versioned, JSON-safe state needed to resume or close an agent run."""

    query: str = ""
    pending_round: PendingRound = field(default_factory=PendingRound)
    completed_steps: list[AgentStep] = field(default_factory=list)
    current_round: int = 0
    turn_usage: TokenUsage = field(default_factory=TokenUsage)
    version: int = RUN_SNAPSHOT_VERSION
    collaboration_deliveries: list[CollaborationDelivery] = field(default_factory=list)
    collaboration_cursor: int | None = None
    mcp_tool_refs: list[str] = field(default_factory=list)
    collaboration_wait: bool = False
    between_rounds: bool = False
    request: Any = None
    image_urls: list[str] = field(default_factory=list)
    user_messages: Mapping[str, str] = field(default_factory=dict)
    knowledge_refs: list[Any] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "version": self.version,
            "query": self.query,
            "completed_steps": [step.to_wire() for step in self.completed_steps],
            "current_round": self.current_round,
            "turn_usage": _token_usage_to_wire(self.turn_usage),
            "pending_round": self.pending_round.to_wire(),
        }
        if self.collaboration_deliveries:
            wire["collaboration_deliveries"] = [item.to_wire() for item in self.collaboration_deliveries]
        if self.collaboration_cursor is not None:
            wire["collaboration_cursor"] = self.collaboration_cursor
        if self.mcp_tool_refs:
            wire["mcp_tool_refs"] = list(self.mcp_tool_refs)
        if self.collaboration_wait:
            wire["collaboration_wait"] = True
        if self.between_rounds:
            wire["between_rounds"] = True
        if self.request is not None:
            wire["request"] = self.request
        if self.image_urls:
            wire["image_urls"] = list(self.image_urls)
        if self.user_messages:
            wire["user_messages"] = dict(self.user_messages)
        if self.knowledge_refs:
            wire["knowledge_refs"] = [
                ref.to_wire() if hasattr(ref, "to_wire") else ref for ref in self.knowledge_refs
            ]
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> RunSnapshot:
        raw_pending = value.get("pending_round")
        return cls(
            query=str(value.get("query", "")),
            pending_round=PendingRound.from_wire(raw_pending) if isinstance(raw_pending, Mapping) else PendingRound(),
            completed_steps=[AgentStep.from_wire(item) for item in _mapping_items(value.get("completed_steps"))],
            current_round=int(value.get("current_round", 0)),
            turn_usage=_token_usage_from_wire(value.get("turn_usage")),
            version=int(value.get("version", 0)),
            collaboration_deliveries=[
                CollaborationDelivery.from_wire(item)
                for item in _mapping_items(value.get("collaboration_deliveries"))
            ],
            collaboration_cursor=(
                int(value["collaboration_cursor"]) if value.get("collaboration_cursor") is not None else None
            ),
            mcp_tool_refs=list(value.get("mcp_tool_refs") or []),
            collaboration_wait=bool(value.get("collaboration_wait", False)),
            between_rounds=bool(value.get("between_rounds", False)),
            request=value.get("request"),
            image_urls=list(value.get("image_urls") or []),
            user_messages=value.get("user_messages") or {},
            knowledge_refs=list(value.get("knowledge_refs") or []),
        )

    def display_steps(self) -> list[AgentStep]:
        """Return completed steps plus meaningful in-flight reasoning for UI."""
        steps = list(self.completed_steps)
        step = self.pending_round.step
        if step.thought or step.tool_calls or step.reasoning_content or step.user_messages_before:
            steps.append(step)
        return steps

    def closed_steps(self, reason: str) -> list[AgentStep]:
        """Close every tool invocation in an abandoned pending round."""
        steps = list(self.completed_steps)
        pending = self.pending_round
        step = replace(pending.step, tool_calls=list(pending.step.tool_calls))
        for call in pending.calls[len(step.tool_calls):]:
            try:
                args = json.loads(call.arguments)
                if not isinstance(args, dict):
                    raise ValueError("tool arguments are not an object")
            except (json.JSONDecodeError, TypeError, ValueError):
                args = {"_raw": call.arguments}
            step.tool_calls.append(
                AgentToolCall(
                    id=call.id,
                    name=call.name,
                    args=args,
                    result=ToolResult(success=False, error=reason),
                    provider_metadata=call.provider_metadata,
                )
            )
        steps.append(step)
        return steps


def decode_run_snapshot(data: bytes | str | Mapping[str, Any]) -> RunSnapshot:
    """Decode a snapshot, preserving Go's malformed JSON and version errors."""
    try:
        value = json.loads(data) if isinstance(data, (bytes, str)) else data
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError(f"decode run snapshot: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("decode run snapshot: expected a JSON object")
    snapshot = RunSnapshot.from_wire(value)
    if snapshot.version != RUN_SNAPSHOT_VERSION:
        raise ValueError(f"unsupported run snapshot version {snapshot.version}")
    return snapshot
