"""Adapters that connect sandbox host actions to user and model approval.

Port of the host-specific bridge in ``internal/agent/tools/host_approval.go``.
The caller still owns execution and sandbox enforcement; this module only
creates a bounded approval view and returns a decision.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Callable, Protocol
from uuid import uuid4

from rag_agentic.agent.approval_gate import ApprovalGate, PendingApprovalRequest
from rag_agentic.agent.hostreview import HostActionRequest, Turn, Verdict
from rag_agentic.models.agent_prompt import PromptSuspension

logger = logging.getLogger(__name__)

HOST_APPROVAL_KIND_COMMAND = "host_command"
HOST_PREVIEW_LIMIT = 64 << 10
_SECRET_ENV_NAME = re.compile(r"token|secret|passw|credential|api_?key|private_?key|auth|cookie|_key$", re.I)


@dataclass
class HostApprovalContext:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str
    request_id: str
    tool_call_id: str
    emit: Callable[[dict[str, Any]], None] | None
    snapshot: Any = None
    snapshot_version: int = 0
    run_mode: str = "interactive"


@dataclass(frozen=True)
class HostApprovalDecision:
    pending_id: str = ""
    approved: bool = False
    session: bool = False
    access: str = ""
    reason: str = ""
    risk_level: str = ""
    timed_out: bool = False
    canceled: bool = False
    suspension: PromptSuspension | None = None


@dataclass
class HostApprovalPayload:
    reason: str
    allow_session: bool
    reviewer: str = ""
    risk_level: str = ""
    tool: str = ""
    command: str = ""
    cwd: str = ""
    grant_path: str = ""
    grant_access: str = ""
    denial_snippet: str = ""
    first_attempt_ran: bool = False
    session_rules: list[str] = field(default_factory=list)
    file_path: str = ""
    write_mode: str = ""
    write_bytes: int = 0
    write_preview: str = ""
    env: dict[str, str] = field(default_factory=dict)
    skill_name: str = ""
    stdin: str = ""
    scripts: list[dict[str, str]] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"reason": self.reason, "allow_session": self.allow_session}
        for name in (
            "reviewer", "risk_level", "tool", "command", "cwd", "grant_path", "grant_access",
            "denial_snippet", "file_path", "write_mode", "skill_name", "stdin",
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
        if self.write_preview:
            wire["write_preview"] = self.write_preview
        if self.env:
            wire["env"] = dict(self.env)
        if self.scripts:
            wire["scripts"] = [dict(script) for script in self.scripts]
        return wire


class HostReviewPort(Protocol):
    def review(
        self,
        turn: Turn,
        request: HostActionRequest,
        *,
        cancellation_event: Event | None = None,
    ) -> Verdict: ...


class HostApprovalCoordinator:
    """Route a sandbox proposal to the user's gate or the isolated reviewer."""

    def __init__(self, user_gate: ApprovalGate | None, reviewer: HostReviewPort | None) -> None:
        self.user_gate = user_gate
        self.reviewer = reviewer

    def approve(
        self,
        context: HostApprovalContext,
        request: HostActionRequest,
        *,
        mode: str,
        cancellation_event: Event | None = None,
    ) -> HostApprovalDecision:
        if mode == "ask":
            return self._ask(context, request, cancellation_event)
        if mode == "auto":
            return self._review(context, request, cancellation_event)
        return HostApprovalDecision(reason=f"unsupported host approval mode: {mode}")

    def _ask(self, context, request, cancellation_event) -> HostApprovalDecision:
        if self.user_gate is None:
            return HostApprovalDecision(reason="host approval is unavailable; ask mode requires a user gate")
        if not context.user_id.strip():
            return HostApprovalDecision(reason="host approval cannot identify the session owner")
        if context.emit is None:
            return HostApprovalDecision(reason="host approval requires an event emitter")
        tool_name = request.tool.strip() or "shell_exec"
        pending = PendingApprovalRequest(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            session_id=context.session_id,
            assistant_message_id=context.assistant_message_id,
            request_id=context.request_id,
            tool_call_id=context.tool_call_id,
            emit=context.emit,
            registered_tool_name=tool_name,
            snapshot=context.snapshot,
            snapshot_version=context.snapshot_version,
            run_mode=context.run_mode,
            approval_kind=HOST_APPROVAL_KIND_COMMAND,
            host=host_payload(request, "user").to_wire(),
            cancellation_event=cancellation_event,
        )
        decision = self.user_gate.request_builtin_approval(pending)
        if decision.suspended is not None:
            return HostApprovalDecision(suspension=decision.suspended)
        return HostApprovalDecision(
            pending_id=decision.pending_id,
            approved=decision.approved,
            session=decision.approved and decision.scope == "session" and request.allow_session,
            access=decision.access,
            reason=decision.reason,
            timed_out=decision.timed_out,
            canceled=decision.context_canceled,
        )

    def _review(self, context, request, cancellation_event) -> HostApprovalDecision:
        if self.reviewer is None:
            return HostApprovalDecision(reason="auto review is unavailable; ask the user to switch to ask mode")
        if context.emit is None:
            return HostApprovalDecision(reason="auto review requires an event emitter")
        pending_id = str(uuid4())
        host = host_payload(request, "model").to_wire()
        tool_name = request.tool.strip() or "shell_exec"
        _emit_safely(context.emit, _approval_event(
            pending_id + "-approval-required",
            "tool_approval_required",
            context,
            {
                "pending_id": pending_id,
                "tenant_id": context.tenant_id,
                "session_id": context.session_id,
                "assistant_message_id": context.assistant_message_id,
                "registered_tool_name": tool_name,
                "timeout_seconds": 0,
                "hot_wait_seconds": 0,
                "suspendable": False,
                "requested_at": 0,
                "tool_call_id": context.tool_call_id,
                "request_id": context.request_id,
                "kind": HOST_APPROVAL_KIND_COMMAND,
                "host": host,
            },
        ))
        verdict = self.reviewer.review(
            Turn(context.session_id, context.request_id),
            request,
            cancellation_event=cancellation_event,
        )
        _emit_safely(context.emit, _approval_event(
            pending_id + "-approval-resolved",
            "tool_approval_resolved",
            context,
            {
                "pending_id": pending_id,
                "approved": verdict.approved,
                "reason": verdict.reason,
                "risk_level": verdict.risk_level,
            },
        ))
        return HostApprovalDecision(
            approved=verdict.approved,
            reason=verdict.reason,
            risk_level=verdict.risk_level,
        )


def host_payload(request: HostActionRequest, reviewer: str) -> HostApprovalPayload:
    preview = request.edit_diff or request.write_content
    preview = truncate_utf8_bytes(preview, HOST_PREVIEW_LIMIT)
    command = request.command
    if request.stdin and request.stdin_is_program:
        command += "\n" + request.stdin
    stdin = "" if request.stdin_is_program else truncate_utf8_bytes(request.stdin, HOST_PREVIEW_LIMIT)
    env = {
        name: "***" if _SECRET_ENV_NAME.search(name) else value
        for name, value in request.env.items()
    }
    write_bytes = len(request.write_content.encode("utf-8")) if request.write_content else max(0, request.write_bytes)
    return HostApprovalPayload(
        reason=request.reason,
        reviewer=reviewer,
        tool=request.tool,
        command=command,
        cwd=request.cwd,
        grant_path=request.grant_path,
        grant_access=request.grant_access,
        denial_snippet=request.denial_snippet,
        first_attempt_ran=request.first_attempt_ran,
        allow_session=request.allow_session and reviewer == "user",
        session_rules=list(request.session_rules),
        file_path=request.file_path,
        write_mode=request.write_mode,
        write_bytes=write_bytes,
        write_preview=preview,
        env=env,
        skill_name=request.skill_name,
        stdin=stdin,
        scripts=[script.to_wire() if hasattr(script, "to_wire") else dict(script) for script in request.scripts],
    )


def truncate_utf8_bytes(value: str, limit: int) -> str:
    """Cut at a UTF-8 rune boundary so event JSON never contains replacement text."""
    if limit < 0:
        raise ValueError("byte limit must be non-negative")
    encoded = value.encode("utf-8")
    if len(encoded) <= limit:
        return value
    return encoded[:limit].decode("utf-8", errors="ignore")


def _approval_event(event_id: str, event_type: str, context: HostApprovalContext, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": event_type,
        "session_id": context.session_id,
        "data": data,
        "metadata": {"assistant_message_id": context.assistant_message_id, "pending_id": data["pending_id"]},
        "request_id": context.request_id,
    }


def _emit_safely(emit: Callable[[dict[str, Any]], None], event: dict[str, Any]) -> None:
    try:
        emit(event)
    except Exception:
        logger.warning("could not emit host approval event %s", event["id"], exc_info=True)
