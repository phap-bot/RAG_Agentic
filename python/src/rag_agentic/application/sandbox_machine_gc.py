"""Retention-based user-machine reclamation and workspace cleanup retries."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
import json
import logging
from threading import Event, Thread
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.application.repository.sandbox_allocation import (
    EmptyMachineCursor,
    PersistedUserMachine,
    SandboxAllocationRepository,
)
from rag_agentic.application.sandbox_workspace_cleanup import SandboxWorkspaceCleaner
from rag_agentic.sandbox.allocation import effective_retention_days


logger = logging.getLogger(__name__)
USER_MACHINE_GC_LOCK_KEY = "weknora:sandbox:user-gc:lock"
USER_MACHINE_GC_CURSOR_KEY = "weknora:sandbox:user-gc:cursor"
USER_MACHINE_GC_INTERVAL = timedelta(hours=1)
GC_LOCK_LEASE = timedelta(minutes=5)
GC_BATCH = 200
GC_MAX_PER_RUN = 2000
_RENEW_LOCK_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""
_RELEASE_LOCK_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


class SandboxConfigReader(Protocol):
    def get_by_id(self, tenant_id: int, config_id: str) -> Any | None: ...


@dataclass(slots=True)
class GCReport:
    scanned: int = 0
    reclaimed: int = 0
    busy: int = 0
    failed: int = 0
    cleanups_done: int = 0
    cleanups_failed: int = 0
    skipped: bool = False


class GCLockOwnershipLostError(RuntimeError):
    """The scan lost its distributed lease and stopped before more work."""


class _ScanContext:
    def __init__(self, parent: Any, cancelled: Event) -> None:
        self.parent = parent
        self.cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self.cancelled.is_set() or _parent_cancelled(self.parent)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.parent, name)


class UserMachineGarbageCollector:
    """Scan stale empty machines and coordinate provider-safe reclamation."""

    def __init__(
        self,
        repository: SandboxAllocationRepository,
        cleaner: SandboxWorkspaceCleaner,
        configs: SandboxConfigReader | None,
        redis_client: Any | None = None,
        *,
        now: Callable[[], datetime] | None = None,
        batch_size: int = GC_BATCH,
        max_per_run: int = GC_MAX_PER_RUN,
        lock_lease: timedelta = GC_LOCK_LEASE,
    ) -> None:
        if (
            batch_size <= 0
            or max_per_run <= 0
            or int(lock_lease.total_seconds() * 1000) <= 0
        ):
            raise ValueError("GC batch_size, max_per_run, and lock_lease must be positive")
        self._repository = repository
        self._cleaner = cleaner
        self._configs = configs
        self._redis = redis_client
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.batch_size = batch_size
        self.max_per_run = max_per_run
        self._lock_lease = lock_lease
        self._cursor = EmptyMachineCursor()

    def run_once(self, context: Any = None) -> GCReport:
        if self._redis is None:
            return self._scan(context, Event())

        token = uuid4().hex
        try:
            acquired = self._redis.set(
                USER_MACHINE_GC_LOCK_KEY,
                token,
                nx=True,
                px=int(self._lock_lease.total_seconds() * 1000),
            )
        except Exception as exc:
            raise RuntimeError("sandboxalloc: acquire user machine GC lock") from exc
        if not acquired:
            return GCReport(skipped=True)

        cancelled = Event()
        stop_renewal = Event()
        renewal = Thread(
            target=self._renew_lock,
            args=(token, stop_renewal, cancelled),
            name="sandbox-user-machine-gc-lease",
            daemon=True,
        )
        renewal.start()
        try:
            return self._scan(context, cancelled)
        finally:
            stop_renewal.set()
            renewal.join(timeout=1)
            try:
                self._redis.eval(_RELEASE_LOCK_SCRIPT, 1, USER_MACHINE_GC_LOCK_KEY, token)
            except Exception:
                logger.warning("failed to release user machine GC lock", exc_info=True)

    def _scan(self, parent_context: Any, cancelled: Event) -> GCReport:
        context = _ScanContext(parent_context, cancelled)
        report = GCReport()
        try:
            report.cleanups_done, report.cleanups_failed = self._cleaner.retry_due(
                context, GC_BATCH
            )
        except Exception:
            logger.warning("failed to retry sandbox workspace cleanup queue", exc_info=True)

        cursor = self._load_cursor()
        empty_before = _utc(self._now()) - timedelta(days=1)
        while report.scanned < self.max_per_run:
            self._check_lease(context, cursor)
            rows = self._repository.list_empty_user_machines(
                empty_before, cursor, self.batch_size
            )
            if not rows:
                cursor = EmptyMachineCursor()
                break
            for row in rows:
                self._check_lease(context, cursor)
                if report.scanned >= self.max_per_run:
                    break
                if row.empty_since is None:
                    continue
                cursor = EmptyMachineCursor(row.empty_since, row.machine_digest)
                self._reclaim_candidate(context, row, report)
        self._save_cursor(cursor)
        logger.info(
            "sandbox user machine GC scanned=%d reclaimed=%d busy=%d failed=%d "
            "cleanups_done=%d cleanups_failed=%d",
            report.scanned,
            report.reclaimed,
            report.busy,
            report.failed,
            report.cleanups_done,
            report.cleanups_failed,
        )
        return report

    def _reclaim_candidate(
        self, context: _ScanContext, row: PersistedUserMachine, report: GCReport
    ) -> None:
        report.scanned += 1
        try:
            manager = self._cleaner.resolve_reclaimer(context, row.machine)
            days = self._retention_days(row.config_tenant_id, row.config_id)
        except Exception:
            report.failed += 1
            logger.warning(
                "failed to read retention for sandbox machine %s",
                row.machine_digest[:12],
                exc_info=True,
            )
            return

        def is_due(claim: Any) -> bool:
            return _utc(self._now()) >= claim.empty_since + timedelta(days=days)

        try:
            deleted = self._cleaner.reclaim_empty_machine(
                context, row, is_due, manager=manager
            )
        except Exception:
            report.failed += 1
            logger.warning(
                "failed to reclaim sandbox machine %s",
                row.machine_digest[:12],
                exc_info=True,
            )
            return
        if deleted:
            report.reclaimed += 1
        else:
            report.busy += 1

    def _retention_days(self, tenant_id: int, config_id: str) -> int:
        if self._configs is None:
            return effective_retention_days(0)
        entity = self._configs.get_by_id(tenant_id, config_id)
        config = _value(entity, "config", None) if entity is not None else None
        if config is None:
            raise LookupError(
                f"sandboxalloc: sandbox config {tenant_id}/{config_id} not found"
            )
        stored = _value(config, "user_sandbox_empty_retention_days", 0)
        return effective_retention_days(int(stored or 0))

    def _load_cursor(self) -> EmptyMachineCursor:
        if self._redis is None:
            return self._cursor
        try:
            raw = self._redis.get(USER_MACHINE_GC_CURSOR_KEY)
            if not raw:
                return EmptyMachineCursor()
            payload = json.loads(raw)
            empty_since = datetime.fromisoformat(payload["empty_since"])
            return EmptyMachineCursor(_utc(empty_since), str(payload.get("digest", "")))
        except Exception:
            return EmptyMachineCursor()

    def _save_cursor(self, cursor: EmptyMachineCursor) -> None:
        if self._redis is None:
            self._cursor = cursor
            return
        try:
            if cursor.empty_since is None:
                self._redis.delete(USER_MACHINE_GC_CURSOR_KEY)
                return
            payload = json.dumps(
                {
                    "empty_since": _utc(cursor.empty_since).isoformat(),
                    "digest": cursor.digest,
                },
                separators=(",", ":"),
            )
            self._redis.set(
                USER_MACHINE_GC_CURSOR_KEY,
                payload,
                ex=int(USER_MACHINE_GC_INTERVAL.total_seconds() * 2),
            )
        except Exception:
            logger.warning("failed to save user machine GC cursor", exc_info=True)

    def _renew_lock(self, token: str, stop: Event, cancelled: Event) -> None:
        interval = self._lock_lease.total_seconds() / 3
        lease_ms = int(self._lock_lease.total_seconds() * 1000)
        while not stop.wait(interval):
            try:
                renewed = self._redis.eval(
                    _RENEW_LOCK_SCRIPT, 1, USER_MACHINE_GC_LOCK_KEY, token, lease_ms
                )
            except Exception:
                logger.warning("failed to renew user machine GC lock", exc_info=True)
                cancelled.set()
                return
            if not renewed:
                cancelled.set()
                return

    def _check_lease(self, context: _ScanContext, cursor: EmptyMachineCursor) -> None:
        if context.cancelled.is_set():
            self._save_cursor(cursor)
            raise GCLockOwnershipLostError("sandboxalloc: user machine GC lock was lost")
        if _parent_cancelled(context.parent):
            self._save_cursor(cursor)
            raise InterruptedError("sandboxalloc: user machine GC was cancelled")


def _value(value: Any, key: str, default: Any) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _parent_cancelled(parent: Any) -> bool:
    if parent is None:
        return False
    if isinstance(parent, Event):
        return parent.is_set()
    is_cancelled = getattr(parent, "is_cancelled", None)
    if callable(is_cancelled):
        return bool(is_cancelled())
    is_set = getattr(parent, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return bool(getattr(parent, "cancelled", False))


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "GCReport",
    "GCLockOwnershipLostError",
    "UserMachineGarbageCollector",
    "USER_MACHINE_GC_CURSOR_KEY",
    "USER_MACHINE_GC_INTERVAL",
    "USER_MACHINE_GC_LOCK_KEY",
]
