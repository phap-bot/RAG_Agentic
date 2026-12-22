import pytest

from rag_agentic.application.session_turn_lease import (
    SessionRewindLockedError,
    SessionTurnLeaseCoordinator,
)


class _Gate:
    def __init__(self):
        self.calls = []
        self.rewind = False

    def hold_send(self, session_id):
        self.calls.append(("hold", session_id))
        return lambda: self.calls.append(("release", session_id))

    def rewind_held(self, session_id):
        self.calls.append(("rewind-check", session_id))
        return self.rewind


def test_turn_lease_uses_primary_manager_and_releases_once_in_order():
    calls = []

    class Manager:
        def begin_session_turn(self, context, session_id):
            calls.append(("begin", context, session_id))
            return "turn-context", lambda: calls.append(("end", session_id))

    gate = _Gate()
    coordinator = SessionTurnLeaseCoordinator(gate, Manager())

    context, release = coordinator.hold_sandbox_turn("request-context", "session-1")
    release()
    release()

    assert context == "turn-context"
    assert calls == [("begin", "request-context", "session-1"), ("end", "session-1")]
    assert gate.calls == [("hold", "session-1"), ("release", "session-1")]


def test_turn_lease_resolves_manager_when_initial_manager_has_no_turn_support():
    calls = []

    class Resolver:
        def resolve_for_session(self, context, tenant_id, session_id, config_id):
            calls.append(("resolve", tenant_id, session_id, config_id))

            class ResolvedManager:
                def begin_session_turn(self, context, session_id):
                    calls.append(("begin-resolved", session_id))
                    return None, lambda: calls.append(("end-resolved", session_id))

            return ResolvedManager()

    coordinator = SessionTurnLeaseCoordinator(_Gate(), object(), Resolver())

    context, release = coordinator.hold_sandbox_turn(
        "request-context", "session-2", "sandbox-config", tenant_id=44
    )
    release()

    assert context == "request-context"
    assert calls == [
        ("resolve", 44, "session-2", "sandbox-config"),
        ("begin-resolved", "session-2"),
        ("end-resolved", "session-2"),
    ]


def test_non_rewind_lease_errors_degrade_but_rewind_lock_releases_gate_and_raises():
    class BrokenManager:
        def begin_session_turn(self, _context, _session_id):
            raise OSError("lease store unavailable")

    gate = _Gate()
    coordinator = SessionTurnLeaseCoordinator(gate, BrokenManager())

    context, release = coordinator.hold_sandbox_turn("context", "session-3")
    release()
    assert context == "context"
    assert gate.calls == [("hold", "session-3"), ("release", "session-3")]

    class RewindLockedManager:
        def begin_session_turn(self, _context, _session_id):
            raise SessionRewindLockedError("rewind locked")

    locked_gate = _Gate()
    locked = SessionTurnLeaseCoordinator(locked_gate, RewindLockedManager())
    with pytest.raises(SessionRewindLockedError):
        locked.hold_sandbox_turn("context", "session-4")
    assert locked_gate.calls == [("hold", "session-4"), ("release", "session-4")]


def test_reject_send_checks_local_then_remote_rewind_lock():
    class Manager:
        def __init__(self):
            self.locked = False

        def has_rewind_lock(self, _context, _session_id):
            return self.locked

    gate = _Gate()
    manager = Manager()
    coordinator = SessionTurnLeaseCoordinator(gate, manager)

    coordinator.reject_send_if_rewinding("context", "session-5")
    manager.locked = True
    with pytest.raises(SessionRewindLockedError):
        coordinator.reject_send_if_rewinding("context", "session-5")
    manager.locked = False
    gate.rewind = True
    with pytest.raises(SessionRewindLockedError):
        coordinator.reject_send_if_rewinding("context", "session-5")


def test_blank_session_does_not_acquire_any_lease():
    gate = _Gate()
    coordinator = SessionTurnLeaseCoordinator(gate)

    context, release = coordinator.hold_sandbox_turn("context", "  ")
    release()
    coordinator.reject_send_if_rewinding("context", "  ")

    assert context == "context"
    assert gate.calls == []


def test_remote_release_failure_still_releases_local_send_gate():
    class Manager:
        def begin_session_turn(self, _context, _session_id):
            def fail_release():
                raise OSError("sandbox release failed")

            return None, fail_release

    gate = _Gate()
    coordinator = SessionTurnLeaseCoordinator(gate, Manager())
    _, release = coordinator.hold_sandbox_turn("context", "session-6")

    with pytest.raises(OSError, match="sandbox release failed"):
        release()

    assert gate.calls == [("hold", "session-6"), ("release", "session-6")]
