"""Release shared sandbox session directories and retry pending cleanup work."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Protocol

from rag_agentic.application.repository.sandbox_allocation import (
    EmptyMachineClaim,
    MachineReclaimLock,
    PersistedAssignment,
    PersistedUserMachine,
    RetiredSession,
    SandboxAllocationRepository,
)
from rag_agentic.sandbox.allocation import UserMachine


logger = logging.getLogger(__name__)
MIN_CLEANUP_BACKOFF = timedelta(minutes=1)
MAX_CLEANUP_BACKOFF = timedelta(hours=4)


class SessionWorkspaceDeleter(Protocol):
    def delete_session_workspaces(
        self, context: Any, machine: UserMachine, session_ids: list[str]
    ) -> Iterable[str]: ...


class UserMachineManagerResolver(Protocol):
    def resolve_user_machine(self, context: Any, machine: UserMachine) -> Any: ...


class UserMachineReclaimer(Protocol):
    def reclaim_user_machine(
        self, context: Any, machine: UserMachine, check: Callable[[Any], bool]
    ) -> bool: ...


class SandboxWorkspaceCleaner:
    """Coordinate repository retirement with best-effort provider cleanup."""

    def __init__(
        self,
        repository: SandboxAllocationRepository,
        resolver: UserMachineManagerResolver | None,
        *,
        now: Callable[[], datetime] | None = None,
        namespace: str | None = None,
    ) -> None:
        self._repository = repository
        self._resolver = resolver
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._namespace = namespace

    def release_sessions(self, context: Any, session_ids: list[str]) -> set[str]:
        retired = self._repository.retire_sessions(session_ids, self._now())
        return _handled_user_sessions(retired)

    def user_sessions(self, context: Any, session_ids: list[str]) -> set[str]:
        del context
        handled: set[str] = set()
        for session_id in session_ids:
            assignment = self._repository.get_assignment(session_id)
            if assignment is not None and assignment.machine_digest:
                handled.add(session_id)
        return handled

    def delete_sessions(
        self, context: Any, tenant_id: int, ids_by_owner: Mapping[str, list[str]]
    ) -> tuple[set[str], int]:
        del context
        retired = self._repository.delete_sessions_retiring(
            tenant_id, dict(ids_by_owner), self._now()
        )
        return _handled_user_sessions(retired), len(retired)

    def run_cleanups(self, context: Any, session_ids: list[str]) -> None:
        rows: list[PersistedAssignment] = []
        for session_id in session_ids:
            try:
                assignment = self._repository.get_assignment(session_id)
            except Exception:
                logger.warning(
                    "failed to load sandbox cleanup for session %s",
                    session_id,
                    exc_info=True,
                )
                continue
            if (
                assignment is not None
                and assignment.cleanup_due_at is not None
                and assignment.machine_digest
            ):
                rows.append(assignment)
        self._execute(context, rows)

    def retry_due(self, context: Any, limit: int) -> tuple[int, int]:
        rows = self._repository.list_due_workspace_cleanups(self._now(), limit)
        return self._execute(context, rows)

    def release_owner_assignments(self, context: Any, owner_id: str) -> None:
        del context
        self._repository.retire_owner_sessions(owner_id, self._now())

    def owner_machines(self, owner_tenant_id: int, owner_id: str) -> list[UserMachine]:
        rows = self._repository.list_user_machines_by_owner(owner_tenant_id, owner_id)
        return [row.machine for row in rows]

    def reclaim_owner(self, context: Any, owner_id: str) -> None:
        rows = self._repository.list_user_machines_by_owner(0, owner_id)
        self.reclaim_owner_machines(context, rows, owner_id=owner_id)

    def reclaim_owner_machines(
        self,
        context: Any,
        rows: Iterable[PersistedUserMachine],
        *,
        owner_id: str = "",
    ) -> None:
        for row in rows:
            try:
                self.reclaim_empty_machine(context, row)
            except Exception:
                logger.warning(
                    "failed to reclaim user machine %s for owner %s",
                    row.machine_digest[:12],
                    owner_id,
                    exc_info=True,
                )

    def release_machine(
        self, context: Any, machine: UserMachine | PersistedUserMachine
    ) -> bool:
        if isinstance(machine, PersistedUserMachine):
            record = machine
        else:
            if not self._namespace:
                raise RuntimeError("sandboxalloc: machine digest namespace is unavailable")
            record = PersistedUserMachine(
                machine_digest=machine.digest(self._namespace),
                owner_tenant_id=machine.owner_tenant_id,
                owner_id=machine.owner_id,
                config_tenant_id=machine.config_tenant_id,
                config_id=machine.config_id,
            )
        return self.reclaim_empty_machine(context, record)

    def reclaim_empty_machine(
        self,
        context: Any,
        record: PersistedUserMachine,
        eligible: Callable[[EmptyMachineClaim], bool] | None = None,
        *,
        manager: UserMachineReclaimer | None = None,
    ) -> bool:
        machine = record.machine
        reclaimer = (
            manager if manager is not None else self.resolve_reclaimer(context, machine)
        )

        lock: MachineReclaimLock | None = None

        def check(_manager_context: Any) -> bool:
            nonlocal lock
            lock = self._repository.lock_empty_machine(record.machine_digest)
            if lock is None:
                return False
            if eligible is not None and not eligible(lock.claim()):
                lock.abort()
                lock = None
                return False
            return True

        try:
            reclaimed = reclaimer.reclaim_user_machine(context, machine, check)
            if not reclaimed:
                return False
            if lock is None:
                raise RuntimeError(
                    "sandboxalloc: manager reported reclaim without running the empty-machine check"
                )
            return lock.commit_delete()
        finally:
            if lock is not None:
                lock.abort()

    def resolve_reclaimer(
        self, context: Any, machine: UserMachine
    ) -> UserMachineReclaimer:
        manager = self._resolve_manager(context, machine)
        if not callable(getattr(manager, "reclaim_user_machine", None)):
            raise RuntimeError(
                "sandboxalloc: config "
                f"{machine.config_tenant_id}/{machine.config_id} does not reclaim user machines"
            )
        return manager

    def _execute(
        self, context: Any, rows: Iterable[PersistedAssignment]
    ) -> tuple[int, int]:
        batches: dict[str, list[PersistedAssignment]] = defaultdict(list)
        for row in rows:
            if row.machine_digest:
                batches[row.machine_digest].append(row)

        done = 0
        failed = 0

        def retry(row: PersistedAssignment, reason: str) -> None:
            nonlocal failed
            failed += 1
            logger.warning(
                "failed to clean sandbox workspace for session %s: %s",
                row.session_id,
                reason,
            )
            try:
                next_attempt = _utc(self._now()) + cleanup_backoff(
                    row.released_at, _utc(self._now())
                )
                self._repository.retry_workspace_cleanup(row.session_id, next_attempt)
            except Exception:
                logger.warning(
                    "failed to schedule sandbox workspace cleanup retry for session %s",
                    row.session_id,
                    exc_info=True,
                )

        for digest, batch in batches.items():
            try:
                machine = self._repository.get_user_machine(digest)
            except Exception as exc:
                for row in batch:
                    retry(row, str(exc))
                continue
            if machine is None:
                for row in batch:
                    try:
                        self._repository.complete_workspace_cleanup(row.session_id)
                    except Exception:
                        logger.warning(
                            "failed to complete cleanup for missing machine session %s",
                            row.session_id,
                            exc_info=True,
                        )
                    done += 1
                continue

            try:
                manager = self._resolve_manager(context, machine)
                deleted_sessions = manager.delete_session_workspaces(
                    context, machine, [row.session_id for row in batch]
                )
                deleted = set(deleted_sessions or ())
                reason = "session workspace is still registered"
            except Exception as exc:
                deleted = set()
                reason = str(exc)

            for row in batch:
                if row.session_id in deleted:
                    try:
                        self._repository.complete_workspace_cleanup(row.session_id)
                    except Exception:
                        logger.warning(
                            "failed to complete sandbox workspace cleanup for session %s",
                            row.session_id,
                            exc_info=True,
                        )
                    done += 1
                else:
                    retry(row, reason)
        return done, failed

    def _resolve_manager(self, context: Any, machine: UserMachine) -> SessionWorkspaceDeleter:
        if self._resolver is None:
            raise RuntimeError("sandboxalloc: no sandbox resolver")
        manager = self._resolver.resolve_user_machine(context, machine)
        if not callable(getattr(manager, "delete_session_workspaces", None)):
            raise RuntimeError(
                "sandboxalloc: config "
                f"{machine.config_tenant_id}/{machine.config_id} does not serve user machines"
            )
        return manager


def cleanup_backoff(released_at: datetime | None, now: datetime) -> timedelta:
    if released_at is None:
        return MIN_CLEANUP_BACKOFF
    delay = _utc(now) - _utc(released_at)
    return min(max(delay, MIN_CLEANUP_BACKOFF), MAX_CLEANUP_BACKOFF)


def _handled_user_sessions(retired: Iterable[RetiredSession]) -> set[str]:
    return {
        item.session_id
        for item in retired
        if item.assignment is not None and item.assignment.machine_digest
    }


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "SandboxWorkspaceCleaner",
    "UserMachineManagerResolver",
    "UserMachineReclaimer",
    "cleanup_backoff",
]
