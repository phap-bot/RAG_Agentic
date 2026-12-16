"""Durable child-agent collaboration contracts from ``internal/agent/collaboration``.

Stored field names intentionally follow Go's JSON tags, including its default
capitalized names for the untagged aggregate fields. These records are internal
coordination state; callers should use the public status projection instead.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping


def _time_wire(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    rendered = value.isoformat()
    if "." in rendered:
        head, tail = rendered.split(".", 1)
        fraction, suffix = tail[:6], tail[6:]
        rendered = head + ("." + fraction.rstrip("0") if fraction.rstrip("0") else "") + suffix
    if value.utcoffset() == timezone.utc.utcoffset(value):
        rendered = rendered.removesuffix("+00:00") + "Z"
    return rendered


def _time_from_wire(value: Any) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


@dataclass
class CollaborationScope:
    tenant_id: int = 0
    user_id: str = ""
    session_id: str = ""
    id: str = ""

    def to_storage_wire(self) -> dict[str, Any]:
        return {"TenantID": self.tenant_id, "UserID": self.user_id, "SessionID": self.session_id, "ID": self.id}

    @classmethod
    def from_storage_wire(cls, value: Any) -> CollaborationScope:
        wire = _object(value, "scope")
        return cls(
            tenant_id=int(wire.get("TenantID", 0)), user_id=str(wire.get("UserID", "")),
            session_id=str(wire.get("SessionID", "")), id=str(wire.get("ID", "")),
        )


@dataclass
class CollaborationPromptState:
    id: str = ""
    kind: str = ""
    status: str = ""
    tool_call_id: str = ""
    service: str = ""
    tool: str = ""
    decision: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire = {"id": self.id}
        for name in ("kind", "status", "tool_call_id", "service", "tool", "decision"):
            value = getattr(self, name)
            if value:
                wire[name] = value
        return wire

    @classmethod
    def from_wire(cls, value: Any) -> CollaborationPromptState:
        wire = _object(value, "prompt")
        return cls(**{name: str(wire.get(name, "")) for name in (
            "id", "kind", "status", "tool_call_id", "service", "tool", "decision",
        )})


@dataclass
class CollaborationProgress:
    phase: str = ""
    tool_name: str = ""
    tool_call_id: str = ""
    iteration: int = 0
    updated_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"phase": self.phase, "updated_at": _time_wire(self.updated_at)}
        if self.tool_name:
            wire["tool_name"] = self.tool_name
        if self.tool_call_id:
            wire["tool_call_id"] = self.tool_call_id
        if self.iteration:
            wire["iteration"] = self.iteration
        return wire

    @classmethod
    def from_wire(cls, value: Any) -> CollaborationProgress:
        wire = _object(value, "progress")
        return cls(
            phase=str(wire.get("phase", "")), tool_name=str(wire.get("tool_name", "")),
            tool_call_id=str(wire.get("tool_call_id", "")), iteration=int(wire.get("iteration", 0)),
            updated_at=_time_from_wire(wire.get("updated_at")),
        )


@dataclass
class CollaborationResult:
    artifacts: list[Mapping[str, Any]] = field(default_factory=list)
    truncated: bool = False
    evidence: str = ""
    answer: str = ""
    error: str = ""
    message_id: str = ""
    consumed_sequence: int = 0
    suspended: bool = False

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {}
        if self.artifacts:
            wire["artifacts"] = [dict(item) for item in self.artifacts]
        for name in ("truncated", "evidence", "answer", "error", "message_id", "consumed_sequence", "suspended"):
            value = getattr(self, name)
            if value:
                wire[name] = value
        return wire

    @classmethod
    def from_wire(cls, value: Any) -> CollaborationResult:
        wire = _object(value, "result")
        artifacts = wire.get("artifacts", [])
        if not isinstance(artifacts, list) or any(not isinstance(item, Mapping) for item in artifacts):
            raise ValueError("result.artifacts must be a list of objects")
        return cls(
            artifacts=list(artifacts), truncated=bool(wire.get("truncated", False)),
            evidence=str(wire.get("evidence", "")), answer=str(wire.get("answer", "")),
            error=str(wire.get("error", "")), message_id=str(wire.get("message_id", "")),
            consumed_sequence=int(wire.get("consumed_sequence", 0)),
            suspended=bool(wire.get("suspended", False)),
        )


@dataclass(frozen=True)
class DelegatedTranscript:
    """Persistent IDs for a delegated run's user and assistant messages."""

    session_id: str
    user_message_id: str
    assistant_message_id: str


@dataclass
class CollaborationEvent:
    sequence: int = 0
    from_name: str = ""
    run_id: str = ""
    kind: str = ""
    content: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire = {"sequence": self.sequence, "from": self.from_name, "kind": self.kind, "content": self.content}
        if self.run_id:
            wire["run_id"] = self.run_id
        return wire

    @classmethod
    def from_wire(cls, value: Any) -> CollaborationEvent:
        wire = _object(value, "event")
        return cls(
            sequence=int(wire.get("sequence", 0)), from_name=str(wire.get("from", "")),
            run_id=str(wire.get("run_id", "")), kind=str(wire.get("kind", "")),
            content=str(wire.get("content", "")),
        )


@dataclass
class CollaborationRun:
    id: str = ""
    state: str = ""
    query: str = ""
    owner: str = ""
    lease: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    attempt: int = 0
    cancel_requested: bool = False
    result: CollaborationResult = field(default_factory=CollaborationResult)
    inherited: bool = False
    prompt: CollaborationPromptState | None = None
    progress: CollaborationProgress | None = None
    delivered_sequence: int = 0
    prompt_id: str = ""
    message_id: str = ""
    user_message_id: str = ""

    def to_storage_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {}
        if self.inherited:
            wire["inherited"] = True
        if self.prompt is not None:
            wire["prompt"] = self.prompt.to_wire()
        if self.progress is not None:
            wire["progress"] = self.progress.to_wire()
        wire.update({
            "run_id": self.id, "status": self.state, "query": self.query,
            "lease_until": _time_wire(self.lease), "attempt": self.attempt,
            "cancel_requested": self.cancel_requested, "result": self.result.to_wire(),
        })
        if self.delivered_sequence:
            wire["delivered_sequence"] = self.delivered_sequence
        if self.prompt_id:
            wire["prompt_id"] = self.prompt_id
        if self.message_id:
            wire["message_id"] = self.message_id
        if self.user_message_id:
            wire["user_message_id"] = self.user_message_id
        # Go's custom MarshalJSON adds the private owner after the alias fields.
        wire["owner"] = self.owner
        return wire

    @classmethod
    def from_storage_wire(cls, value: Any) -> CollaborationRun:
        wire = _object(value, "run")
        return cls(
            id=str(wire.get("run_id", "")), state=str(wire.get("status", "")), query=str(wire.get("query", "")),
            owner=str(wire.get("owner", "")), lease=_time_from_wire(wire.get("lease_until")),
            attempt=int(wire.get("attempt", 0)), cancel_requested=bool(wire.get("cancel_requested", False)),
            result=CollaborationResult.from_wire(wire.get("result", {})), inherited=bool(wire.get("inherited", False)),
            prompt=CollaborationPromptState.from_wire(wire["prompt"]) if wire.get("prompt") is not None else None,
            progress=CollaborationProgress.from_wire(wire["progress"]) if wire.get("progress") is not None else None,
            delivered_sequence=int(wire.get("delivered_sequence", 0)), prompt_id=str(wire.get("prompt_id", "")),
            message_id=str(wire.get("message_id", "")), user_message_id=str(wire.get("user_message_id", "")),
        )


@dataclass
class CollaborationMember:
    id: str = ""
    name: str = ""
    agent_id: str = ""
    session_id: str = ""
    config_snapshot: str = ""
    runs: list[CollaborationRun] | None = None
    inherited: bool = False
    mail: list[CollaborationEvent] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {}
        if self.inherited:
            wire["inherited"] = True
        wire.update({
            "member_id": self.id, "task_name": self.name, "agent_id": self.agent_id,
            "session_id": self.session_id, "config_snapshot": self.config_snapshot,
            "runs": [run.to_storage_wire() for run in self.runs] if self.runs is not None else None,
        })
        if self.mail:
            wire["mail"] = [event.to_wire() for event in self.mail]
        return wire

    @classmethod
    def from_wire(cls, value: Any) -> CollaborationMember:
        wire = _object(value, "member")
        runs, mail = wire.get("runs"), wire.get("mail", [])
        if (runs is not None and not isinstance(runs, list)) or not isinstance(mail, list):
            raise ValueError("member runs and mail must be lists")
        return cls(
            id=str(wire.get("member_id", "")), name=str(wire.get("task_name", "")),
            agent_id=str(wire.get("agent_id", "")), session_id=str(wire.get("session_id", "")),
            config_snapshot=str(wire.get("config_snapshot", "")),
            runs=[CollaborationRun.from_storage_wire(item) for item in runs] if runs is not None else None,
            inherited=bool(wire.get("inherited", False)),
            mail=[CollaborationEvent.from_wire(item) for item in mail],
        )


@dataclass
class ParentWait:
    snapshot: bytes | None = None
    after: int = 0
    until: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))

    def to_wire(self) -> dict[str, Any]:
        snapshot = base64.b64encode(self.snapshot).decode("ascii") if self.snapshot is not None else None
        return {"Snapshot": snapshot, "After": self.after, "Until": _time_wire(self.until)}

    @classmethod
    def from_wire(cls, value: Any) -> ParentWait:
        wire = _object(value, "parent_wait")
        try:
            encoded = wire.get("Snapshot")
            snapshot = base64.b64decode(encoded, validate=True) if encoded is not None else None
        except (ValueError, TypeError) as exc:
            raise ValueError("parent wait snapshot is not valid base64") from exc
        return cls(snapshot=snapshot, after=int(wire.get("After", 0)), until=_time_from_wire(wire.get("Until")))


@dataclass
class CollaborationGroup:
    scope: CollaborationScope
    status: str
    members: list[CollaborationMember] | None = None
    events: list[CollaborationEvent] | None = None
    requests: dict[str, str] | None = None
    deadline: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    revision: int = field(default=0, repr=False, compare=False)
    input_bytes: int = 0
    successor_id: str = ""
    parent_message_id: str = ""
    parent_owner: str = ""
    parent_lease: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    parent_wait: ParentWait | None = None
    parent_close_pending: bool = False
    root_query: str = ""
    next_sequence: int = 0

    def to_storage_wire(self) -> dict[str, Any]:
        return {
            "InputBytes": self.input_bytes, "SuccessorID": self.successor_id,
            "ParentMessageID": self.parent_message_id, "ParentOwner": self.parent_owner,
            "ParentLease": _time_wire(self.parent_lease),
            "ParentWait": self.parent_wait.to_wire() if self.parent_wait else None,
            "ParentClosePending": self.parent_close_pending, "RootQuery": self.root_query,
            "Scope": self.scope.to_storage_wire(), "Status": self.status,
            "Members": [member.to_wire() for member in self.members] if self.members is not None else None,
            "Events": [event.to_wire() for event in self.events] if self.events is not None else None,
            "Requests": dict(self.requests) if self.requests is not None else None,
            "NextSequence": self.next_sequence, "Deadline": _time_wire(self.deadline),
        }

    @classmethod
    def from_storage_wire(cls, value: Any, *, revision: int = 0) -> CollaborationGroup:
        wire = _object(value, "group")
        members, events, requests = wire.get("Members"), wire.get("Events"), wire.get("Requests", {})
        if ((members is not None and not isinstance(members, list))
                or (events is not None and not isinstance(events, list))
                or (requests is not None and not isinstance(requests, Mapping))):
            raise ValueError("collaboration members, events, and requests have invalid types")
        parent_wait = wire.get("ParentWait")
        return cls(
            scope=CollaborationScope.from_storage_wire(wire.get("Scope", {})), status=str(wire.get("Status", "")),
            members=[CollaborationMember.from_wire(item) for item in members] if members is not None else None,
            events=[CollaborationEvent.from_wire(item) for item in events] if events is not None else None,
            requests={str(key): str(item) for key, item in requests.items()} if requests is not None else None,
            deadline=_time_from_wire(wire.get("Deadline")), revision=revision,
            input_bytes=int(wire.get("InputBytes", 0)), successor_id=str(wire.get("SuccessorID", "")),
            parent_message_id=str(wire.get("ParentMessageID", "")), parent_owner=str(wire.get("ParentOwner", "")),
            parent_lease=_time_from_wire(wire.get("ParentLease")),
            parent_wait=ParentWait.from_wire(parent_wait) if parent_wait is not None else None,
            parent_close_pending=bool(wire.get("ParentClosePending", False)),
            root_query=str(wire.get("RootQuery", "")), next_sequence=int(wire.get("NextSequence", 0)),
        )

    def status_view(self) -> StatusSnapshot:
        tasks: list[TaskStatus] = []
        for member in self.members or []:
            if member.inherited or not member.runs:
                continue
            run = member.runs[-1]
            status = "cancelling" if run.cancel_requested and run.state in {"queued", "running", "waiting"} else run.state
            latest_message = next((event.content for event in reversed(self.events or [])
                                   if event.from_name == member.name and event.run_id == run.id and event.kind == "message"), "")
            tasks.append(TaskStatus(
                id=member.id, name=member.name, agent_id=member.agent_id, session_id=member.session_id,
                run_id=run.id, status=status, progress=run.progress, prompt_id=run.prompt_id,
                latest_message=latest_message,
            ))
        return StatusSnapshot(group_id=self.scope.id, revision=self.revision, tasks=tasks)

    def member_views(self, prefix: str = "") -> list[CollaborationMemberView]:
        views: list[CollaborationMemberView] = []
        for member in self.members or []:
            if prefix and prefix != "/root" and prefix not in {member.name, "/root/" + member.name}:
                continue
            if not member.runs:
                raise ValueError("collaboration member has no current run")
            run = member.runs[-1]
            views.append(CollaborationMemberView(
                id=member.id, name=member.name, agent_id=member.agent_id, session_id=member.session_id,
                run_id=run.id, status=run.state, cancel_requested=run.cancel_requested,
                previous_turn=member.inherited, progress=run.progress, prompt_id=run.prompt_id,
            ))
        return views

    def publish_run(self, member: CollaborationMember, run: CollaborationRun) -> None:
        self.next_sequence += 1
        content = json.dumps(
            {"result": run.result.to_wire(), "session_id": member.session_id},
            ensure_ascii=False, separators=(",", ":"),
        )
        content = (content.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
                   .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
        self.events = self.events if self.events is not None else []
        self.events.append(CollaborationEvent(self.next_sequence, member.name, run.id, run.state, content))

    def publish_prompt_state(self, member: CollaborationMember, run: CollaborationRun, kind: str) -> None:
        self.next_sequence += 1
        notice = prompt_state_notice(member, run, kind, self.next_sequence)
        content = json.dumps(notice.to_wire(), ensure_ascii=False, separators=(",", ":"))
        content = (content.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
                   .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
        self.events = self.events if self.events is not None else []
        self.events.append(CollaborationEvent(self.next_sequence, member.name, run.id, kind, content))

    def cancel(self) -> None:
        self.status = "cancelling"
        self.parent_wait = None
        for member in self.members or []:
            member.mail = None
            if not member.runs:
                continue
            run = member.runs[-1]
            if run.state not in {"queued", "running", "waiting"}:
                continue
            run.cancel_requested = True
            if run.state in {"queued", "waiting"}:
                run.state = "cancelled"
                self.publish_run(member, run)
        if self.parent_close_pending:
            return
        if not any(
            member.runs and member.runs[-1].state in {"queued", "running", "waiting"}
            for member in self.members or []
        ) and not any(run.prompt_id for member in self.members or [] for run in (member.runs or [])):
            self.status = "cancelled"


@dataclass
class TaskStatus:
    id: str
    name: str
    agent_id: str
    session_id: str
    run_id: str
    status: str
    progress: CollaborationProgress | None = None
    prompt_id: str = ""
    latest_message: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire = {
            "id": self.id, "name": self.name, "agent_id": self.agent_id,
            "session_id": self.session_id, "run_id": self.run_id, "status": self.status,
        }
        if self.progress is not None:
            wire["progress"] = self.progress.to_wire()
        if self.prompt_id:
            wire["prompt_id"] = self.prompt_id
        if self.latest_message:
            wire["latest_message"] = self.latest_message
        return wire


@dataclass
class StatusSnapshot:
    group_id: str
    revision: int
    tasks: list[TaskStatus]

    def to_wire(self) -> dict[str, Any]:
        return {"group_id": self.group_id, "revision": self.revision, "tasks": [task.to_wire() for task in self.tasks]}


@dataclass
class CollaborationMemberView:
    id: str
    name: str
    agent_id: str
    session_id: str
    run_id: str
    status: str
    previous_turn: bool = False
    progress: CollaborationProgress | None = None
    prompt_id: str = ""
    cancel_requested: bool = False

    def to_wire(self) -> dict[str, Any]:
        wire = {
            "member_id": self.id, "task_name": self.name, "agent_id": self.agent_id,
            "session_id": self.session_id, "run_id": self.run_id, "status": self.status,
            "cancel_requested": self.cancel_requested,
        }
        if self.previous_turn:
            wire["previous_turn"] = True
        if self.progress is not None:
            wire["progress"] = self.progress.to_wire()
        if self.prompt_id:
            wire["prompt_id"] = self.prompt_id
        return wire


@dataclass
class CollaborationRuntimeNotice:
    type: str
    source: str
    sequence: int
    task: str = ""
    run_id: str = ""
    prompt_id: str = ""
    prompt_kind: str = ""
    tool_call_id: str = ""
    service: str = ""
    tool: str = ""
    decision: str = ""
    execution_state: str = ""
    message: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"type": self.type, "source": self.source, "sequence": self.sequence}
        for name in (
            "task", "run_id", "prompt_id", "prompt_kind", "tool_call_id", "service", "tool",
            "decision", "execution_state", "message",
        ):
            value = getattr(self, name)
            if value:
                wire[name] = value
        return wire


def prompt_state_notice(member: CollaborationMember, run: CollaborationRun, kind: str, sequence: int) -> CollaborationRuntimeNotice:
    """Build the safe mailbox projection emitted when a child prompt changes state."""
    resumed = kind == "resumed"
    notice = CollaborationRuntimeNotice(
        type="prompt_resolved" if resumed else "prompt_required", source="runtime", task=member.name,
        run_id=run.id, sequence=sequence, prompt_id=run.prompt_id,
        execution_state="queued" if resumed else "waiting",
    )
    prompt = run.prompt
    if prompt is not None and prompt.id == run.prompt_id:
        notice.prompt_kind = prompt.kind
        notice.tool_call_id = prompt.tool_call_id
        notice.service = prompt.service
        notice.tool = prompt.tool
        if prompt.kind == "tool_approval":
            notice.type = "approval_resolved" if resumed else "approval_required"
        if resumed:
            notice.decision = prompt.decision
    return notice
