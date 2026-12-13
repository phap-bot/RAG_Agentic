"""Durable human-in-the-loop prompt contracts used by agent runs.

Field names, lifecycle values, and table names mirror
``internal/types/agent_prompt.go``. Persistence adapters can depend on these
contracts without importing agent execution code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import uuid4


PROMPT_KIND_TOOL_APPROVAL = "tool_approval"
PROMPT_KIND_MCP_OAUTH = "mcp_oauth"
PROMPT_KIND_ASK_USER = "ask_user"
PROMPT_KIND_PAGE_ACTION = "page_action"
PROMPT_KIND_SECURE_FORM = "secure_form"

PROMPT_PENDING = "pending"
PROMPT_SUSPENDED = "suspended"
PROMPT_ANSWERED = "answered"
PROMPT_EXECUTING = "executing"
PROMPT_DONE = "done"
PROMPT_FAILED = "failed"
PROMPT_CANCELED = "canceled"
PROMPT_EXPIRED = "expired"
PROMPT_SUPERSEDED = "superseded"

PROMPT_HISTORY_STATUSES = (
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    PROMPT_ANSWERED,
    PROMPT_EXECUTING,
    PROMPT_DONE,
    PROMPT_FAILED,
    PROMPT_CANCELED,
    PROMPT_EXPIRED,
    PROMPT_SUPERSEDED,
)


def _timestamp_to_wire(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    rendered = value.isoformat()
    if value.utcoffset() == timezone.utc.utcoffset(value):
        rendered = rendered.removesuffix("+00:00") + "Z"
    return rendered


def _timestamp_from_wire(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)


def _wire_value(value: Mapping[str, Any], name: str, expected: type, default: Any) -> Any:
    item = value.get(name, default)
    if type(item) is not expected:
        raise ValueError(f"{name} must be {expected.__name__}")
    return item


def _optional_timestamp(wire: dict[str, Any], name: str, value: datetime | None) -> None:
    if value is not None:
        wire[name] = _timestamp_to_wire(value)


@dataclass
class AgentPrompt:
    """One prompt row; the database remains authoritative for its response."""

    id: str = ""
    tenant_id: int = 0
    user_id: str = ""
    session_id: str = ""
    assistant_message_id: str = ""
    request_id: str = ""
    kind: str = ""
    tool_call_id: str = ""
    suspendable: bool = False
    request: Any = None
    response: Any = None
    status: str = ""
    close_reason: str = ""
    resolved_by: str = ""
    resolved_at: datetime | None = None
    owner_instance: str = ""
    lease_until: datetime | None = None
    expires_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))

    @staticmethod
    def table_name() -> str:
        return "agent_prompts"

    def assign_id(self) -> None:
        """Match the Go create hook: assign a UUID only when the ID is empty."""
        if not self.id:
            self.id = str(uuid4())

    def is_open(self) -> bool:
        return self.status in {PROMPT_PENDING, PROMPT_SUSPENDED}

    def timeline_view(self) -> PendingPromptView:
        return PendingPromptView(
            id=self.id,
            kind=self.kind,
            tool_call_id=self.tool_call_id,
            request=self.request,
            response=self.response,
            status=self.status,
            close_reason=self.close_reason,
            expires_at=self.expires_at,
            created_at=self.created_at,
        )

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "id": self.id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "assistant_message_id": self.assistant_message_id,
            "request_id": self.request_id,
            "kind": self.kind,
            "tool_call_id": self.tool_call_id,
            "suspendable": self.suspendable,
            "status": self.status,
            "close_reason": self.close_reason,
            "resolved_by": self.resolved_by,
            "owner_instance": self.owner_instance,
            "created_at": _timestamp_to_wire(self.created_at),
            "updated_at": _timestamp_to_wire(self.updated_at),
        }
        if self.request is not None:
            wire["request"] = self.request
        if self.response is not None:
            wire["response"] = self.response
        _optional_timestamp(wire, "resolved_at", self.resolved_at)
        _optional_timestamp(wire, "lease_until", self.lease_until)
        _optional_timestamp(wire, "expires_at", self.expires_at)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AgentPrompt:
        tenant_id = _wire_value(value, "tenant_id", int, 0)
        if tenant_id < 0 or tenant_id > (1 << 64) - 1:
            raise ValueError("tenant_id is outside uint64 range")
        return cls(
            id=_wire_value(value, "id", str, ""),
            tenant_id=tenant_id,
            user_id=_wire_value(value, "user_id", str, ""),
            session_id=_wire_value(value, "session_id", str, ""),
            assistant_message_id=_wire_value(value, "assistant_message_id", str, ""),
            request_id=_wire_value(value, "request_id", str, ""),
            kind=_wire_value(value, "kind", str, ""),
            tool_call_id=_wire_value(value, "tool_call_id", str, ""),
            suspendable=_wire_value(value, "suspendable", bool, False),
            request=value.get("request"),
            response=value.get("response"),
            status=_wire_value(value, "status", str, ""),
            close_reason=_wire_value(value, "close_reason", str, ""),
            resolved_by=_wire_value(value, "resolved_by", str, ""),
            resolved_at=_timestamp_from_wire(value.get("resolved_at")),
            owner_instance=_wire_value(value, "owner_instance", str, ""),
            lease_until=_timestamp_from_wire(value.get("lease_until")),
            expires_at=_timestamp_from_wire(value.get("expires_at")),
            created_at=_timestamp_from_wire(value.get("created_at"))
            or datetime.min.replace(tzinfo=timezone.utc),
            updated_at=_timestamp_from_wire(value.get("updated_at"))
            or datetime.min.replace(tzinfo=timezone.utc),
        )


@dataclass
class AgentPromptTransition:
    """Compare-and-set fields for one prompt status transition."""

    from_statuses: list[str] = field(default_factory=list)
    to_status: str = ""
    response: Any = None
    close_reason: str | None = None
    resolved_by: str | None = None
    resolved_at: datetime | None = None
    expires_at: datetime | None = None
    owner: str | None = None
    lease_until: datetime | None = None
    unexpired_at: datetime | None = None
    expected_owner: str | None = None
    lease_before: datetime | None = None

    def validate(self) -> None:
        if not self.from_statuses or not self.to_status:
            raise ValueError("transition requires from and to states")


@dataclass
class AgentRunSuspension:
    """Persisted snapshot of a run waiting on a prompt."""

    assistant_message_id: str = ""
    tenant_id: int = 0
    session_id: str = ""
    prompt_id: str = ""
    snapshot_version: int = 0
    snapshot: Any = None
    created_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))

    @staticmethod
    def table_name() -> str:
        return "agent_run_suspensions"

    def to_wire(self) -> dict[str, Any]:
        return {
            "assistant_message_id": self.assistant_message_id,
            "tenant_id": self.tenant_id,
            "session_id": self.session_id,
            "prompt_id": self.prompt_id,
            "snapshot_version": self.snapshot_version,
            "snapshot": self.snapshot,
            "created_at": _timestamp_to_wire(self.created_at),
            "updated_at": _timestamp_to_wire(self.updated_at),
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AgentRunSuspension:
        tenant_id = _wire_value(value, "tenant_id", int, 0)
        if tenant_id < 0 or tenant_id > (1 << 64) - 1:
            raise ValueError("tenant_id is outside uint64 range")
        return cls(
            assistant_message_id=_wire_value(value, "assistant_message_id", str, ""),
            tenant_id=tenant_id,
            session_id=_wire_value(value, "session_id", str, ""),
            prompt_id=_wire_value(value, "prompt_id", str, ""),
            snapshot_version=_wire_value(value, "snapshot_version", int, 0),
            snapshot=value.get("snapshot"),
            created_at=_timestamp_from_wire(value.get("created_at"))
            or datetime.min.replace(tzinfo=timezone.utc),
            updated_at=_timestamp_from_wire(value.get("updated_at"))
            or datetime.min.replace(tzinfo=timezone.utc),
        )


@dataclass
class PromptSuspension:
    """Runtime suspension marker; ``detached`` is deliberately not persisted."""

    prompt_id: str = ""
    kind: str = ""
    expires_at: datetime | None = None
    detached: bool = field(default=False, repr=False)

    def to_wire(self) -> dict[str, Any]:
        wire = {"pending_id": self.prompt_id, "kind": self.kind}
        _optional_timestamp(wire, "expires_at", self.expires_at)
        return wire


@dataclass
class PendingPromptView:
    """Prompt fields needed to restore open or resolved timeline cards."""

    id: str = ""
    kind: str = ""
    tool_call_id: str = ""
    status: str = ""
    response: Any = None
    close_reason: str = ""
    delegated_task: str = ""
    request: Any = None
    expires_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "tool_call_id": self.tool_call_id,
            "created_at": _timestamp_to_wire(self.created_at),
        }
        for name in ("status", "close_reason", "delegated_task"):
            value = getattr(self, name)
            if value:
                wire[name] = value
        if self.response is not None:
            wire["response"] = self.response
        if self.request is not None:
            wire["request"] = self.request
        _optional_timestamp(wire, "expires_at", self.expires_at)
        return wire
