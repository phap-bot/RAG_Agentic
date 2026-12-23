from __future__ import annotations

from datetime import datetime, timedelta, timezone

from rag_agentic.application.repository.sandbox_allocation import (
    PersistedAssignment,
    PersistedUserMachine,
    RetiredSession,
)
from rag_agentic.application.sandbox_workspace_cleanup import (
    SandboxWorkspaceCleaner,
    cleanup_backoff,
)
from rag_agentic.sandbox.allocation import UserMachine


class Repository:
    def __init__(self, assignments=(), machines=()):
        self.assignments = {row.session_id: row for row in assignments}
        self.machines = dict(machines)
        self.retired = []
        self.deleted = []
        self.retire_owner_calls = []
        self.completed = []
        self.retried = []

    def get_assignment(self, session_id):
        return self.assignments.get(session_id)

    def get_user_machine(self, digest):
        return self.machines.get(digest)

    def list_due_workspace_cleanups(self, now, limit):
        rows = [
            row for row in self.assignments.values()
            if row.cleanup_due_at is not None and row.cleanup_due_at <= now
        ]
        return sorted(rows, key=lambda row: (row.cleanup_due_at, row.session_id))[:limit]

    def complete_workspace_cleanup(self, session_id):
        self.completed.append(session_id)
        row = self.assignments.get(session_id)
        if row is not None:
            self.assignments[session_id] = PersistedAssignment(
                row.session_id, row.config_tenant_id, row.config_id,
                row.machine_digest, row.released_at, None,
            )

    def retry_workspace_cleanup(self, session_id, next_attempt):
        self.retried.append((session_id, next_attempt))
        row = self.assignments.get(session_id)
        if row is not None and row.cleanup_due_at is not None:
            self.assignments[session_id] = PersistedAssignment(
                row.session_id, row.config_tenant_id, row.config_id,
                row.machine_digest, row.released_at, next_attempt,
            )

    def retire_sessions(self, session_ids, at):
        self.retired.append((session_ids, at))
        return self.retired_result

    def delete_sessions_retiring(self, tenant_id, ids_by_owner, at):
        self.deleted.append((tenant_id, ids_by_owner, at))
        return self.deleted_result

    def retire_owner_sessions(self, owner_id, at):
        self.retire_owner_calls.append((owner_id, at))
        return []

    def list_user_machines_by_owner(self, owner_tenant_id, owner_id):
        return [
            PersistedUserMachine(digest, machine.owner_tenant_id, machine.owner_id,
                                 machine.config_tenant_id, machine.config_id)
            for digest, machine in self.machines.items()
            if machine.owner_id == owner_id
            and (owner_tenant_id == 0 or machine.owner_tenant_id == owner_tenant_id)
        ]


class Manager:
    def __init__(self, deleted=(), error=None):
        self.deleted = list(deleted)
        self.error = error
        self.calls = []

    def delete_session_workspaces(self, context, machine, session_ids):
        self.calls.append((context, machine, list(session_ids)))
        if self.error is not None:
            raise self.error
        return self.deleted


class Resolver:
    def __init__(self, manager):
        self.manager = manager
        self.calls = []

    def resolve_user_machine(self, context, machine):
        self.calls.append((context, machine))
        return self.manager


def test_release_classifies_shared_sessions_and_cleanup_batches_by_machine():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    machine = UserMachine(7, "u-1", 9, "cfg-a")
    repo = Repository(
        assignments=[
            PersistedAssignment("a", 9, "cfg-a", "d-1", now, now),
            PersistedAssignment("b", 9, "cfg-a", "d-1", now, now),
            PersistedAssignment("c", 9, "cfg-a", "d-missing", now, now),
            PersistedAssignment("session-mode", 9, "cfg-a", "", now, None),
        ],
        machines={"d-1": machine},
    )
    repo.retired_result = [
        RetiredSession("a", repo.assignments["a"]),
        RetiredSession("b", repo.assignments["b"]),
        RetiredSession("session-mode", repo.assignments["session-mode"]),
    ]
    manager = Manager(deleted=["a", "b"])
    resolver = Resolver(manager)
    cleaner = SandboxWorkspaceCleaner(repo, resolver, now=lambda: now)

    handled = cleaner.release_sessions("ctx", ["a", "b", "session-mode"])
    cleaner.run_cleanups("ctx", ["a", "b", "c", "session-mode"])

    assert handled == {"a", "b"}
    assert repo.retired == [(["a", "b", "session-mode"], now)]
    assert len(manager.calls) == 1
    assert manager.calls[0] == ("ctx", machine, ["a", "b"])
    assert repo.completed == ["a", "b", "c"]
    assert repo.assignments["session-mode"].cleanup_due_at is None


def test_retry_due_reschedules_busy_session_and_completes_deleted_one():
    released = datetime(2026, 1, 1, tzinfo=timezone.utc)
    now = released + timedelta(minutes=2)
    retry_at = now + timedelta(minutes=2)
    machine = UserMachine(7, "u-1", 9, "cfg-a")
    repo = Repository(
        assignments=[
            PersistedAssignment("a", 9, "cfg-a", "d-1", released, released),
            PersistedAssignment("b", 9, "cfg-a", "d-1", released, released),
        ],
        machines={"d-1": machine},
    )
    manager = Manager(deleted=["a"])
    cleaner = SandboxWorkspaceCleaner(repo, Resolver(manager), now=lambda: now)

    done, failed = cleaner.retry_due("ctx", 10)

    assert (done, failed) == (1, 1)
    assert repo.completed == ["a"]
    assert repo.retried == [("b", retry_at)]
    assert repo.assignments["a"].cleanup_due_at is None
    assert repo.assignments["b"].cleanup_due_at == retry_at


def test_provider_failure_retries_batch_and_backoff_is_bounded():
    released = datetime(2026, 1, 1, tzinfo=timezone.utc)
    now = released + timedelta(days=2)
    repo = Repository(
        assignments=[PersistedAssignment("a", 9, "cfg-a", "d-1", released, released)],
        machines={"d-1": UserMachine(7, "u-1", 9, "cfg-a")},
    )
    cleaner = SandboxWorkspaceCleaner(
        repo, Resolver(Manager(error=TimeoutError("provider timed out"))), now=lambda: now
    )

    done, failed = cleaner.retry_due("ctx", 10)

    assert (done, failed) == (0, 1)
    assert repo.retried == [("a", now + timedelta(hours=4))]
    assert cleanup_backoff(None, now) == timedelta(minutes=1)
    assert cleanup_backoff(now + timedelta(hours=1), now) == timedelta(minutes=1)
    assert cleanup_backoff(now - timedelta(days=1), now) == timedelta(hours=4)


def test_user_delete_and_owner_retirement_delegate_atomically():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo = Repository()
    shared = PersistedAssignment("shared", 9, "cfg-a", "d-1", now, now)
    dedicated = PersistedAssignment("dedicated", 9, "cfg-a", "", now, None)
    repo.deleted_result = [RetiredSession("shared", shared), RetiredSession("dedicated", dedicated)]
    cleaner = SandboxWorkspaceCleaner(repo, None, now=lambda: now)

    handled, count = cleaner.delete_sessions("ctx", 7, {"u-1": ["shared", "dedicated"]})
    cleaner.release_owner_assignments("ctx", "u-1")

    assert handled == {"shared"}
    assert count == 2
    assert repo.deleted == [(7, {"u-1": ["shared", "dedicated"]}, now)]
    assert repo.retire_owner_calls == [("u-1", now)]
