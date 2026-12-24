from __future__ import annotations

from datetime import datetime, timedelta, timezone
from threading import Event
import time

import fakeredis

from rag_agentic.application.repository.sandbox_allocation import (
    EmptyMachineClaim,
    PersistedUserMachine,
)
from rag_agentic.application.sandbox_machine_gc import (
    GCReport,
    USER_MACHINE_GC_CURSOR_KEY,
    GCLockOwnershipLostError,
    USER_MACHINE_GC_LOCK_KEY,
    UserMachineGarbageCollector,
    UserMachineGCRunner,
)
from rag_agentic.application.sandbox_workspace_cleanup import SandboxWorkspaceCleaner
from rag_agentic.sandbox.allocation import UserMachine


class ReclaimLock:
    def __init__(self, repository, record):
        self.repository = repository
        self.record = record
        self.closed = False

    def claim(self):
        return EmptyMachineClaim(
            self.record.empty_since,
            self.record.config_tenant_id,
            self.record.config_id,
        )

    def abort(self):
        self.closed = True

    def commit_delete(self):
        self.closed = True
        current = self.repository.machines.get(self.record.machine_digest)
        if current is None or current.empty_since != self.record.empty_since:
            return False
        if self.record.machine_digest in self.repository.live:
            return False
        del self.repository.machines[self.record.machine_digest]
        return True


class Repository:
    def __init__(self, rows):
        self.machines = {row.machine_digest: row for row in rows}
        self.live = set()

    def list_due_workspace_cleanups(self, now, limit):
        return []

    def list_empty_user_machines(self, empty_before, after, limit):
        cursor = None
        if after.empty_since is not None:
            cursor = (after.empty_since, after.digest)
        rows = [
            row for row in self.machines.values()
            if row.empty_since is not None
            and row.empty_since <= empty_before
            and (cursor is None or (row.empty_since, row.machine_digest) > cursor)
        ]
        return sorted(rows, key=lambda row: (row.empty_since, row.machine_digest))[:limit]

    def get_user_machine(self, digest):
        row = self.machines.get(digest)
        return row.machine if row is not None else None

    def lock_empty_machine(self, digest):
        row = self.machines.get(digest)
        if row is None or row.empty_since is None or digest in self.live:
            return None
        return ReclaimLock(self, row)


class Manager:
    def __init__(self, repository, after_check=None, skip_check=False):
        self.repository = repository
        self.after_check = after_check
        self.skip_check = skip_check
        self.reclaims = []

    def delete_session_workspaces(self, context, machine, session_ids):
        return []

    def reclaim_user_machine(self, context, machine, check):
        if self.skip_check:
            return True
        if not check(context):
            return False
        if self.after_check is not None:
            self.after_check()
        self.reclaims.append(machine)
        return True


class Resolver:
    def __init__(self, manager):
        self.manager = manager

    def resolve_user_machine(self, context, machine):
        return self.manager


class Configs:
    def __init__(self, retentions):
        self.retentions = retentions
        self.calls = []

    def get_by_id(self, tenant_id, config_id):
        self.calls.append((tenant_id, config_id))
        if config_id not in self.retentions:
            return None
        return {"config": {"user_sandbox_empty_retention_days": self.retentions[config_id]}}


class RedisStub:
    def __init__(self):
        self.values = {}

    def set(self, key, value, *, nx=False, px=None, ex=None):
        if nx and key in self.values:
            return False
        self.values[key] = value
        return True

    def get(self, key):
        return self.values.get(key)

    def delete(self, key):
        self.values.pop(key, None)

    def eval(self, script, numkeys, key, token, *args):
        if self.values.get(key) != token:
            return 0
        if "PEXPIRE" in script:
            return 1
        if "DEL" in script:
            del self.values[key]
            return 1
        return 0


class LosingRedis(RedisStub):
    def __init__(self):
        super().__init__()
        self.renewal_lost = Event()

    def eval(self, script, numkeys, key, token, *args):
        if "PEXPIRE" in script:
            self.renewal_lost.set()
            return 0
        return super().eval(script, numkeys, key, token, *args)


def record(digest, config_id, empty_since):
    return PersistedUserMachine(
        digest, 7, f"owner-{digest}", 9, config_id, empty_since
    )


def make_gc(
    rows, retentions, now, *, redis=None, batch=200, max_per_run=2000, lock_lease=timedelta(minutes=5)
):
    repository = Repository(rows)
    manager = Manager(repository)
    cleaner = SandboxWorkspaceCleaner(repository, Resolver(manager), now=lambda: now)
    gc = UserMachineGarbageCollector(
        repository,
        cleaner,
        Configs(retentions),
        redis,
        now=lambda: now,
        batch_size=batch,
        max_per_run=max_per_run,
        lock_lease=lock_lease,
    )
    return gc, repository, manager


def test_gc_reclaims_only_after_current_config_retention():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    gc, repository, manager = make_gc(
        [record("d-1", "cfg", now - timedelta(days=6))], {"cfg": 7}, now
    )

    early = gc.run_once()
    assert early == GCReport(scanned=1, busy=1)
    assert early.reclaimed == 0 and not manager.reclaims
    gc._now = lambda: now + timedelta(days=2)
    late = gc.run_once()

    assert late == GCReport(scanned=1, reclaimed=1)
    assert repository.machines == {}
    assert len(manager.reclaims) == 1


def test_gc_pages_past_not_due_machines_to_reach_due_config():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    rows = [
        record("d-a", "long", now - timedelta(days=5)),
        record("d-b", "long", now - timedelta(days=4)),
        record("d-c", "short", now - timedelta(days=2)),
    ]
    gc, repository, manager = make_gc(
        rows, {"long": 30, "short": 1}, now, batch=1
    )

    report = gc.run_once()

    assert report == GCReport(scanned=3, reclaimed=1, busy=2)
    assert [machine.config_id for machine in manager.reclaims] == ["short"]
    assert set(repository.machines) == {"d-a", "d-b"}


def test_gc_resumes_capped_scan_and_restarts_after_end():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    rows = [
        record("d-a", "cfg", now - timedelta(days=2)),
        record("d-b", "cfg", now - timedelta(days=2)),
        record("d-c", "cfg", now - timedelta(days=2)),
    ]
    gc, _, _ = make_gc(rows, {"cfg": 30}, now, batch=1, max_per_run=2)

    first = gc.run_once()
    second = gc.run_once()
    third = gc.run_once()

    assert first.scanned == 2
    assert second.scanned == 1
    assert third.scanned == 2


def test_gc_skips_when_another_replica_owns_redis_lock():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    redis = RedisStub()
    redis.values[USER_MACHINE_GC_LOCK_KEY] = "other-replica"
    gc, _, _ = make_gc([], {}, now, redis=redis)

    report = gc.run_once()

    assert report == GCReport(skipped=True)
    assert redis.values[USER_MACHINE_GC_LOCK_KEY] == "other-replica"


def test_gc_uses_token_owned_redis_lock_scripts():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    redis = fakeredis.FakeRedis(decode_responses=True)
    gc, _, _ = make_gc([], {}, now, redis=redis)

    report = gc.run_once()

    assert report == GCReport()
    assert not redis.exists(USER_MACHINE_GC_LOCK_KEY)
    assert not redis.exists(USER_MACHINE_GC_CURSOR_KEY)


def test_gc_keeps_registry_if_machine_joins_after_locked_check():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    gc, repository, manager = make_gc(
        [record("d-1", "cfg", now - timedelta(days=2))], {"cfg": 1}, now
    )
    manager.after_check = lambda: repository.live.add("d-1")

    report = gc.run_once()

    assert report == GCReport(scanned=1, busy=1)
    assert "d-1" in repository.machines
    assert len(manager.reclaims) == 1


def test_gc_fails_closed_when_config_is_missing_or_manager_skips_check():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    gc, repository, manager = make_gc(
        [record("d-missing-config", "deleted", now - timedelta(days=10))], {}, now
    )

    missing_config = gc.run_once()

    assert missing_config == GCReport(scanned=1, failed=1)
    assert "d-missing-config" in repository.machines
    assert not manager.reclaims

    second_gc, second_repository, skipping_manager = make_gc(
        [record("d-skip-check", "cfg", now - timedelta(days=10))], {"cfg": 1}, now
    )
    skipping_manager.skip_check = True

    skipped_check = second_gc.run_once()

    assert skipped_check == GCReport(scanned=1, failed=1)
    assert "d-skip-check" in second_repository.machines


def test_gc_reads_updated_retention_on_each_scan():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    gc, repository, manager = make_gc(
        [record("d-1", "cfg", now - timedelta(days=2))], {"cfg": 30}, now
    )

    first = gc.run_once()
    gc._configs.retentions["cfg"] = 1
    second = gc.run_once()

    assert first.busy == 1
    assert second.reclaimed == 1
    assert not repository.machines
    assert len(manager.reclaims) == 1


def test_gc_honors_parent_cancellation_before_scanning_candidates():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    gc, repository, _ = make_gc(
        [record("d-1", "cfg", now - timedelta(days=2))], {"cfg": 1}, now
    )
    cancelled = Event()
    cancelled.set()

    try:
        gc.run_once(cancelled)
    except InterruptedError:
        pass
    else:
        raise AssertionError("GC ignored parent cancellation")
    assert "d-1" in repository.machines


def test_explicit_machine_release_uses_deployment_scoped_digest():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    machine = UserMachine(7, "u-1", 9, "cfg")
    digest = machine.digest("deployment-a")
    row = record(digest, "cfg", now - timedelta(days=2))
    repository = Repository([row])
    manager = Manager(repository)
    cleaner = SandboxWorkspaceCleaner(
        repository, Resolver(manager), namespace="deployment-a"
    )

    assert cleaner.release_machine("ctx", machine)
    assert repository.machines == {}


def test_gc_persists_cursor_in_redis_and_resumes_on_another_instance():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    redis = RedisStub()
    rows = [
        record("d-a", "cfg", now - timedelta(days=2)),
        record("d-b", "cfg", now - timedelta(days=2)),
        record("d-c", "cfg", now - timedelta(days=2)),
    ]
    gc1, repository, _ = make_gc(
        rows, {"cfg": 30}, now, redis=redis, batch=1, max_per_run=2
    )
    first = gc1.run_once()
    gc2, _, _ = make_gc(
        list(repository.machines.values()),
        {"cfg": 30},
        now,
        redis=redis,
        batch=1,
        max_per_run=2,
    )

    second = gc2.run_once()

    assert first.scanned == 2
    assert second.scanned == 1
    assert gc2.run_once().scanned == 2


def test_gc_stops_when_redis_lease_ownership_is_lost():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    redis = LosingRedis()
    row = record("d-a", "cfg", now - timedelta(days=2))
    gc, repository, _ = make_gc(
        [row], {"cfg": 1}, now, redis=redis, batch=1, lock_lease=timedelta(milliseconds=30)
    )
    original_list = repository.list_empty_user_machines

    def wait_for_lost_lease(empty_before, after, limit):
        assert redis.renewal_lost.wait(1)
        return original_list(empty_before, after, limit)

    repository.list_empty_user_machines = wait_for_lost_lease

    try:
        gc.run_once()
    except GCLockOwnershipLostError:
        pass
    else:
        raise AssertionError("GC continued after it lost the Redis lease")
    assert USER_MACHINE_GC_LOCK_KEY not in redis.values


def test_gc_runner_delays_first_scan_and_runs_hourly_until_stopped():
    class Collector:
        def __init__(self):
            self.calls = 0
            self.called = Event()

        def run_once(self):
            self.calls += 1
            self.called.set()

    collector = Collector()
    runner = UserMachineGCRunner(
        collector,
        initial_delay=timedelta(milliseconds=40),
        interval=timedelta(milliseconds=10),
    )

    runner.start()
    runner.start()
    assert not collector.called.wait(0.01)
    assert collector.called.wait(1)
    deadline = time.monotonic() + 1
    while collector.calls < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    runner.stop(timeout=1)
    calls_at_stop = collector.calls
    time.sleep(0.03)

    assert calls_at_stop >= 2
    assert collector.calls == calls_at_stop


def test_gc_runner_stop_during_initial_delay_prevents_scan():
    class Collector:
        def __init__(self):
            self.calls = 0

        def run_once(self):
            self.calls += 1

    collector = Collector()
    runner = UserMachineGCRunner(
        collector, initial_delay=timedelta(seconds=1), interval=timedelta(hours=1)
    )

    runner.start()
    runner.stop(timeout=1)

    assert collector.calls == 0


def test_gc_runner_continues_after_scan_failure():
    class Collector:
        def __init__(self):
            self.calls = 0
            self.second_call = Event()

        def run_once(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary repository error")
            self.second_call.set()

    collector = Collector()
    runner = UserMachineGCRunner(
        collector, initial_delay=timedelta(0), interval=timedelta(milliseconds=10)
    )

    runner.start()
    assert collector.second_call.wait(1)
    runner.stop(timeout=1)

    assert collector.calls >= 2
