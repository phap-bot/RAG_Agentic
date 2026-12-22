"""Coordinate chat-turn leases with session rewind locks.

This ports the session boundary in ``sessionService.holdSandboxTurn`` and
``RejectSendIfRewinding``. Store adapters and sandbox resolution stay injected
so lease policy can be exercised without a concrete Redis or sandbox runtime.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from threading import Lock
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class SessionRewindLockedError(RuntimeError):
    """A session rewind owns the workspace or message history exclusively."""


class SessionBusyGate(Protocol):
    def hold_send(self, session_id: str) -> Callable[[], None]: ...

    def rewind_held(self, session_id: str) -> bool: ...


class SessionTurnHolder(Protocol):
    def begin_session_turn(
        self, context: Any, session_id: str
    ) -> tuple[Any | None, Callable[[], None] | None]: ...


class SessionRewindLockReader(Protocol):
    def has_rewind_lock(self, context: Any, session_id: str) -> bool: ...


class SessionSandboxResolver(Protocol):
    def resolve_for_session(
        self, context: Any, tenant_id: int, session_id: str, config_id: str
    ) -> Any: ...


class SessionTurnLeaseCoordinator:
    """Acquire local send and optional sandbox turn leases in Go order."""

    def __init__(
        self,
        busy_gate: SessionBusyGate | None,
        sandbox_manager: Any = None,
        sandbox_resolver: SessionSandboxResolver | None = None,
    ) -> None:
        self._busy_gate = busy_gate
        self._sandbox_manager = sandbox_manager
        self._sandbox_resolver = sandbox_resolver

    def hold_sandbox_turn(
        self,
        context: Any,
        session_id: str,
        config_id: str = "",
        *,
        tenant_id: int = 0,
    ) -> tuple[Any, Callable[[], None]]:
        """Return request context and a release callback for one chat turn.

        A rewind lock is a hard failure. Other sandbox lease/resolution errors
        degrade to the local send gate, preserving Go's availability policy.
        """
        def noop() -> None:
            return None

        if not session_id.strip():
            return context, noop

        release_gate = self._busy_gate.hold_send(session_id) if self._busy_gate else noop
        try:
            turn_context, end = self._begin(self._sandbox_manager, context, session_id)
        except SessionRewindLockedError:
            release_gate()
            raise
        except Exception:
            logger.warning(
                "sandbox turn lease failed session_id=%s; continuing without remote lease",
                session_id,
                exc_info=True,
            )
            turn_context, end = context, None

        if end is not None:
            return turn_context or context, _release_once(end, release_gate)

        if self._sandbox_resolver is None or not tenant_id:
            return context, _release_once(noop, release_gate)
        try:
            resolved = self._sandbox_resolver.resolve_for_session(
                context, tenant_id, session_id, config_id
            )
        except Exception:
            logger.warning(
                "sandbox resolution failed session_id=%s config_id=%s; continuing without remote lease",
                session_id,
                config_id,
                exc_info=True,
            )
            return context, _release_once(noop, release_gate)

        try:
            resolved_context, end = self._begin(resolved, context, session_id)
        except SessionRewindLockedError:
            release_gate()
            raise
        except Exception:
            logger.warning(
                "resolved sandbox turn lease failed session_id=%s; continuing without remote lease",
                session_id,
                exc_info=True,
            )
            return context, _release_once(noop, release_gate)
        if end is None:
            return context, _release_once(noop, release_gate)
        return resolved_context or context, _release_once(end, release_gate)

    def reject_send_if_rewinding(self, context: Any, session_id: str) -> None:
        """Raise when local or sandbox rewind currently owns the session."""
        if not session_id.strip():
            return
        if self._busy_gate is not None and self._busy_gate.rewind_held(session_id):
            raise SessionRewindLockedError("session rewind is in progress")
        reader = getattr(self._sandbox_manager, "has_rewind_lock", None)
        if not callable(reader):
            return
        if reader(context, session_id):
            raise SessionRewindLockedError("session rewind is in progress")

    @staticmethod
    def _begin(
        manager: Any, context: Any, session_id: str
    ) -> tuple[Any, Callable[[], None] | None]:
        begin = getattr(manager, "begin_session_turn", None)
        if not callable(begin):
            return context, None
        turn_context, end = begin(context, session_id)
        return turn_context or context, end if callable(end) else None


def _release_once(*releases: Callable[[], None]) -> Callable[[], None]:
    lock = Lock()
    released = False

    def release() -> None:
        nonlocal released
        with lock:
            if released:
                return
            released = True
        first_error: Exception | None = None
        for index, callback in enumerate(releases):
            try:
                callback()
            except Exception as exc:
                if index == 0:
                    first_error = exc
                else:
                    logger.exception("local session send gate release failed")
        if first_error is not None:
            raise first_error

    return release


__all__ = [
    "SessionBusyGate",
    "SessionRewindLockedError",
    "SessionRewindLockReader",
    "SessionSandboxResolver",
    "SessionTurnHolder",
    "SessionTurnLeaseCoordinator",
]
