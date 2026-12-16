"""Typed approval ports for actions that cross a sandbox boundary.

Port of ``internal/sandbox/command_approval.go``. The context binding is
scoped with a context manager so concurrent tool calls cannot leak approvals
into one another. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/sandbox/command_approval.go
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, ContextManager, Protocol


@dataclass
class TargetFact:
    path: str = ""
    type: str = ""
    size: int = 0
    entries: int = 0

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"path": self.path, "type": self.type}
        if self.size:
            wire["size"] = self.size
        if self.entries:
            wire["entries"] = self.entries
        return wire


@dataclass
class ScriptFact:
    path: str = ""
    content: str = ""

    def to_wire(self) -> dict[str, str]:
        return {"path": self.path, "content": self.content}


@dataclass
class CommandApprovalRequest:
    """One bounded proposal for a sandbox-external host action."""

    session_id: str = ""
    tool: str = ""
    command: str = ""
    stdin: str = ""
    stdin_is_program: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    skill_name: str = ""
    cwd: str = ""
    workspace_root: str = ""
    reason: str = ""
    hidden: bool = False
    allow_session: bool = False
    session_rules: Sequence[str] = ()
    grant_path: str = ""
    grant_access: str = ""
    grant_kind: str = ""
    denial_snippet: str = ""
    first_attempt_ran: bool = False
    file_path: str = ""
    write_mode: str = ""
    write_content: str = ""
    write_bytes: int = 0
    edit_diff: str = ""
    targets: Sequence[TargetFact | Mapping[str, Any]] = ()
    targets_complete: bool = False
    scripts: Sequence[ScriptFact | Mapping[str, Any]] = ()
    scripts_incomplete: bool = False


@dataclass(frozen=True)
class CommandApprovalDecision:
    """A decision may narrow a proposed grant; it cannot expand its scope."""

    approved: bool = False
    session: bool = False
    access: str = ""
    reason: str = ""
    risk_level: str = ""


class CommandApprover(Protocol):
    def approve_command(self, request: CommandApprovalRequest) -> CommandApprovalDecision: ...


@dataclass
class CommandApproval:
    approver: CommandApprover | None = None
    reviewer: CommandApprover | None = None
    tool: str = ""
    command: str = ""
    stdin: str = ""
    stdin_is_program: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    skill_name: str = ""


_current_command_approval: ContextVar[CommandApproval | None] = ContextVar(
    "rag_agentic_command_approval",
    default=None,
)


@contextmanager
def command_approval_scope(approval: CommandApproval) -> Iterator[None]:
    """Bind one call's approval ports and restore the prior value on exit."""
    if not isinstance(approval, CommandApproval):
        raise TypeError("approval must be a CommandApproval")
    token: Token[CommandApproval | None] = _current_command_approval.set(approval)
    try:
        yield
    finally:
        _current_command_approval.reset(token)


def current_command_approval() -> CommandApproval | None:
    """Return the approval binding for the current tool execution context."""
    return _current_command_approval.get()


@dataclass
class FileChange:
    """A proposed file mutation, described before any write occurs."""

    path: str
    mode: str
    apply: Callable[[bytes, bool], bytes]
    preview: str = ""


class SessionStateReleaser(Protocol):
    def release_session_state(self, session_id: str) -> None: ...


class SessionFileChangeAuthorizer(Protocol):
    def authorize_file_change(self, session_id: str, change: FileChange) -> ContextManager[None]: ...
