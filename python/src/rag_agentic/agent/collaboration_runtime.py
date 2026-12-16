"""Parent-side admission and control operations for child-agent runs."""

from __future__ import annotations

import logging
import re
import uuid
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from threading import Condition, Event, Lock, Thread
from time import monotonic, sleep
from typing import Callable

from rag_agentic.application.repository.agent_collaboration import (
    CollaborationClosed,
    CollaborationConflict,
    CollaborationHistoryLimit,
    CollaborationScopeError,
    CollaborationStoreError,
    SQLAgentCollaborationStore,
)
from rag_agentic.models.agent_collaboration import (
    CollaborationEvent,
    CollaborationGroup,
    CollaborationMember,
    CollaborationPromptState,
    CollaborationResult,
    CollaborationRun,
    CollaborationScope,
    ParentWait,
)

_TASK_NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_MAX_TURN_CHILDREN = 16
_MAX_RUNS_PER_CHILD = 8
_MAX_MAIL_PER_CHILD = 64
_MAX_REQUESTS_PER_GROUP = 512
_MAX_INPUT_BYTES = 512 << 10
_COLLABORATION_HORIZON = timedelta(hours=1)
logger = logging.getLogger(__name__)


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + "\n[truncated; full result is in the child conversation]"


@dataclass
class CollaborationWork:
    scope: CollaborationScope
    member: CollaborationMember
    run: CollaborationRun


@dataclass
class CollaborationChildBinding:
    """Lease-fenced child authority for inbox delivery and messages to /root."""

    runtime: CollaborationTaskRuntime
    work: CollaborationWork
    seen: int | None = None

    def __post_init__(self) -> None:
        if self.seen is None:
            self.seen = self.work.run.delivered_sequence

    def check(self) -> None:
        self.runtime.check_owner(self.work)

    def poll(self) -> list[CollaborationEvent]:
        self.check()
        events = self.runtime.inbox(self.work, self.seen or 0)
        if events:
            self.seen = max(event.sequence for event in events)
        return events

    def message_parent(self, key: str, content: str) -> None:
        self.runtime.message_parent(self.work, key, content)


@dataclass
class CollaborationParentBinding:
    """Durable authority for one parent execution and its safe wait checkpoint."""

    runtime: CollaborationTaskRuntime
    scope: CollaborationScope
    owner: str
    seen: int = 0
    wait_until: datetime | None = None
    closing: bool = False
    recovered: bool = False
    has_input: Callable[[], bool] | None = None
    wait_cursor: int = 0

    def check(self) -> None:
        self.runtime.check_parent(self.scope, self.owner)

    def save_wait(self, snapshot: bytes | None, until: datetime) -> None:
        def save(group: CollaborationGroup) -> None:
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            group.parent_wait = ParentWait(
                snapshot=bytes(snapshot) if snapshot is not None else None,
                after=self.seen,
                until=until,
            )

        self.runtime.store.change(self.scope, save, parent_owner=self.owner)
        self.wait_until = until

    def save_wait_for(self, snapshot: bytes | None, duration: timedelta) -> None:
        self.save_wait(snapshot, self.runtime._clock() + duration)

    def clear_wait(self) -> None:
        def clear(group: CollaborationGroup) -> None:
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            group.parent_wait = None

        self.runtime.store.change(self.scope, clear, parent_owner=self.owner)
        self.wait_until = None

    def poll(self) -> list[CollaborationEvent]:
        group = self.runtime.store.read(self.scope)
        if group.status != "active":
            raise CollaborationClosed("collaboration is closed")
        if group.parent_owner != self.owner or self.runtime._clock() > group.parent_lease:
            raise CollaborationConflict("collaboration changed; refresh its state")
        events: list[CollaborationEvent] = []
        if self.recovered:
            events.append(CollaborationEvent(
                from_name="runtime",
                kind="recovered",
                content=(
                    "Recovered an unfinished delegation. Original task: " + group.root_query
                    + ". Review durable results and current states before continuing. "
                    "Check uncertain executions before repeating side effects."
                ),
            ))
            self.recovered = False
        events.extend(deepcopy(event) for event in group.events or [] if event.sequence > self.seen)
        self.seen = group.next_sequence
        return events

    def pending_answer(self) -> bool:
        group = self.runtime.store.read(self.scope)
        if any(member.runs and _active(member.runs[-1]) for member in group.members or []):
            return True
        return any(event.sequence > self.seen for event in group.events or [])

    def has_delegated_work(self) -> bool:
        group = self.runtime.store.read(self.scope)
        return _current_turn_member_count(group) > 0 or group.next_sequence > 0

    def delivered_events(self) -> list[CollaborationEvent]:
        self.check()
        group = self.runtime.store.read(self.scope)
        return [deepcopy(event) for event in group.events or [] if event.sequence <= self.seen]

    def list_agents(self, prefix: str = "") -> list[dict[str, object]]:
        self.check()
        group = self.runtime.store.read(self.scope)
        return [view.to_wire() for view in group.member_views(prefix)]

    def wait_for_update(
        self,
        after_sequence: int,
        timeout: float,
        cancellation_event: Event | None = None,
    ) -> tuple[bool, bool]:
        """Wait for child input or user steer without consuming mailbox events."""
        deadline = monotonic() + max(timeout, 0.0)
        while True:
            if cancellation_event is not None and cancellation_event.is_set():
                raise CollaborationStoreError("collaboration wait canceled")
            if self.has_input is not None and self.has_input():
                return False, True
            remaining = deadline - monotonic()
            if remaining <= 0:
                return False, False
            updated = self.runtime.wait(
                self.scope,
                max(after_sequence, self.wait_cursor),
                min(remaining, self.runtime.poll_interval),
                cancellation_event=cancellation_event,
            )
            if updated:
                self.wait_cursor = self.runtime.store.read(self.scope).next_sequence
                return True, False

    def before_finish(self, cancellation_event: Event | None = None) -> tuple[list[CollaborationEvent], bool, bool]:
        """Wait until the parent can finish, receive events, or process user input."""
        while True:
            if cancellation_event is not None and cancellation_event.is_set():
                raise CollaborationStoreError("collaboration finish wait canceled")
            if self.has_input is not None and self.has_input():
                return [], True, False
            if self.runtime.finish(
                self.scope,
                self.seen,
                parent_owner=self.owner,
                cancellation_event=cancellation_event,
            ):
                return [], False, True
            events = self.poll()
            if events:
                return events, False, False
            self.runtime.wait(
                self.scope,
                self.seen,
                self.runtime.poll_interval,
                cancellation_event=cancellation_event,
            )

    def end(self, *, suspended: bool = False) -> None:
        """Release or cancel this parent execution using Go Binding.End semantics."""
        try:
            group = self.runtime.store.read(self.scope)
            if group.status != "active":
                return
            if group.parent_wait is not None:
                # A saved wait remains owned until its stream settles or its lease expires.
                return
            if suspended:
                def release(current: CollaborationGroup) -> None:
                    if current.status != "active":
                        return
                    current.parent_owner = ""
                    current.parent_lease = datetime.min.replace(tzinfo=timezone.utc)

                self.runtime.store.change(self.scope, release, parent_owner=self.owner)
                return
            if not self.has_delegated_work() and self.runtime.finish(
                self.scope, self.seen, parent_owner=self.owner,
            ):
                return
            self.runtime.cancel(self.scope, parent_owner=self.owner)
        except Exception:
            logger.warning("failed to end collaboration parent %s", self.scope.id, exc_info=True)

    def start(self) -> tuple[Event, Callable[[], None]]:
        """Renew this parent's lease until stopped; signal cancellation when fenced."""
        canceled, stopped = Event(), Event()
        lease_until = self.runtime._clock() + self.runtime.lease
        interval = min(max(self.runtime.poll_interval, 1.0), max(self.runtime.lease.total_seconds() / 3, 0.001))

        def heartbeat() -> None:
            nonlocal lease_until
            while not stopped.wait(interval):
                completed = False

                def renew(group: CollaborationGroup) -> None:
                    nonlocal lease_until, completed
                    completed = group.status == "completed"
                    if completed:
                        return
                    closing = self.closing and group.parent_close_pending and group.status == "cancelling"
                    if group.status != "active" and not closing:
                        raise CollaborationClosed("collaboration is closed")
                    now = self.runtime._clock()
                    if group.parent_lease - now < self.runtime.lease * (2 / 3):
                        group.parent_lease = now + self.runtime.lease
                        self.runtime._touch_deadline(group, now)
                    lease_until = group.parent_lease

                try:
                    self.runtime.store.change(self.scope, renew, parent_owner=self.owner)
                except (
                    CollaborationConflict,
                    CollaborationClosed,
                    CollaborationScopeError,
                    CollaborationHistoryLimit,
                ):
                    canceled.set()
                    return
                except Exception:
                    if self.runtime._clock() > lease_until:
                        canceled.set()
                        return
                    continue
                if completed:
                    return  # preserve normal final stream delivery after completion

        thread = Thread(target=heartbeat, name=f"agent-parent-heartbeat-{self.scope.id[:8]}", daemon=True)
        thread.start()

        def stop() -> None:
            stopped.set()
            thread.join()

        return canceled, stop


@dataclass
class _ParentRecoveryClaim:
    wait: ParentWait | None = None
    closing: bool = False


def _byte_length(value: str) -> int:
    return len(value.encode("utf-8"))


def _active(run: CollaborationRun) -> bool:
    return run.state in {"queued", "running", "waiting"}


def _current(member: CollaborationMember) -> CollaborationRun:
    if not member.runs:
        raise ValueError("child agent has no execution")
    return member.runs[-1]


def _find_member(group: CollaborationGroup, target: str) -> CollaborationMember:
    for member in group.members or []:
        if target in {member.id, member.name, "/root/" + member.name}:
            return member
    raise ValueError("unknown child agent in this collaboration")


def _request_map(group: CollaborationGroup) -> dict[str, str]:
    if group.requests is None:
        group.requests = {}
    return group.requests


def _member_list(group: CollaborationGroup) -> list[CollaborationMember]:
    if group.members is None:
        group.members = []
    return group.members


def _reserve_input(group: CollaborationGroup, count: int) -> None:
    if group.input_bytes + count > _MAX_INPUT_BYTES:
        raise ValueError("collaboration input budget exhausted")
    group.input_bytes += count


def _current_turn_member_count(group: CollaborationGroup) -> int:
    return sum(not member.inherited for member in group.members or [])


class CollaborationTaskRuntime:
    """Durable parent commands and bounded child execution scheduler."""

    def __init__(
        self,
        store: SQLAgentCollaborationStore,
        runner: Callable[[Event, CollaborationWork], CollaborationResult] | None = None,
        *,
        poll_interval: float = 0.25,
        lease_seconds: float = 30,
        concurrency: int = 3,
        max_running: int = 32,
        reconcile: Callable[[CollaborationScope], None] | None = None,
        wake_parent: Callable[[Event, CollaborationParentBinding, bytes | None], None] | None = None,
        parent_input: Callable[[CollaborationScope, str], bool] | None = None,
        prune: Callable[[], None] | None = None,
        prune_interval: float = 600,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if poll_interval <= 0 or lease_seconds <= 0:
            raise ValueError("poll interval and lease must be positive")
        self.store = store
        self.runner = runner
        self.poll_interval = poll_interval
        self.lease = timedelta(seconds=lease_seconds)
        self.concurrency = concurrency
        self.max_running = max_running
        self.reconcile = reconcile
        self.wake_parent = wake_parent
        self.parent_input = parent_input
        self.prune = prune
        self.prune_interval = prune_interval
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = Lock()
        self._workers_changed = Condition(self._lock)
        self._workers: dict[str, Thread] = {}
        self._parent_workers: dict[str, Thread] = {}
        self._run_cancellations: dict[str, Event] = {}
        self._running = 0
        self._scheduler: Thread | None = None
        self._stop_event: Event | None = None
        self._started = False

    def acquire_parent(self, requested: CollaborationScope) -> CollaborationParentBinding:
        """Attach this turn to its active group or create a safe continuation."""
        message_id = requested.id
        active_scope = self.store.active_for_parent(requested)
        recovered = active_scope is not None and active_scope.id != requested.id
        if active_scope is not None:
            scope, members = active_scope, None
        else:
            scope, members = self._previous_children(requested)
            try:
                self.store.ensure(scope, members)
            except CollaborationStoreError:
                # Concurrent first turns may both observe no predecessor. The
                # active-group unique index admits one; the loser attaches to it.
                raced_active = self.store.active_for_parent(requested)
                if raced_active is None:
                    raise
                scope = raced_active
                recovered = scope.id != requested.id
        return self._claim_parent(scope, message_id, recovered)

    def claim_parent(self, scope: CollaborationScope) -> CollaborationParentBinding:
        """Claim an already ensured active group without resolving its lineage."""
        return self._claim_parent(scope, scope.id, False)

    def _claim_parent(
        self, scope: CollaborationScope, message_id: str, recovered: bool,
    ) -> CollaborationParentBinding:
        owner = str(uuid.uuid4())

        def claim(group: CollaborationGroup) -> None:
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            now = self._clock()
            if group.parent_owner and now < group.parent_lease:
                raise ValueError("the parent task is already running")
            group.parent_wait = None
            group.parent_message_id = message_id
            group.parent_owner = owner
            group.parent_lease = now + self.lease

        self.store.change(scope, claim)
        return CollaborationParentBinding(self, scope, owner, recovered=recovered)

    def _previous_children(
        self, requested: CollaborationScope,
    ) -> tuple[CollaborationScope, list[CollaborationMember] | None]:
        previous = self.store.latest_for_parent(requested)
        if previous is None:
            return requested, None
        if previous.status == "active":
            # The active lookup and a concurrent ensure can cross. Reuse the
            # winner instead of creating a second parent aggregate.
            return previous.scope, None
        if previous.status != "completed":
            return requested, None

        successor_id = requested.id

        def reserve_successor(group: CollaborationGroup) -> None:
            nonlocal successor_id
            if group.status != "completed":
                raise CollaborationConflict("collaboration changed; refresh its state")
            if not group.successor_id:
                group.successor_id = requested.id
            successor_id = group.successor_id

        self.store.change(previous.scope, reserve_successor)
        members: list[CollaborationMember] = []
        for original in previous.members or []:
            if not original.runs:
                continue
            previous_run = deepcopy(original.runs[-1])
            if _active(previous_run):
                continue
            member = deepcopy(original)
            previous_run.inherited = True
            previous_run.owner = ""
            previous_run.lease = datetime.min.replace(tzinfo=timezone.utc)
            previous_run.prompt_id = ""
            previous_run.prompt = None
            member.inherited = True
            member.mail = []
            member.runs = [previous_run]
            members.append(member)
        return replace(requested, id=successor_id), members

    def check_parent(self, scope: CollaborationScope, owner: str) -> None:
        group = self.store.read(scope)
        if group.status != "active" or group.parent_owner != owner or self._clock() > group.parent_lease:
            raise CollaborationConflict("collaboration changed; refresh its state")

    def check_parent_finalization(self, scope: CollaborationScope, owner: str) -> None:
        """Authorize only the claimed terminal delivery for a closing group."""
        group = self.store.read(scope)
        if (
            not group.parent_close_pending or group.status != "cancelling"
            or group.parent_owner != owner or self._clock() > group.parent_lease
        ):
            raise CollaborationConflict("collaboration changed; refresh its state")

    def _wake_parent(self, scope: CollaborationScope, cancellation_event: Event | None) -> None:
        """Claim and dispatch one due safe checkpoint or terminal outbox."""
        if self.wake_parent is None:
            return

        input_ready = False
        input_message = ""
        if self.parent_input is not None:
            try:
                group = self.store.read(scope)
                now = self._clock()
                if (
                    group.status == "active" and group.parent_wait is not None
                    and (not group.parent_owner or now > group.parent_lease)
                ):
                    input_message = group.parent_message_id
                    input_ready = self.parent_input(scope, input_message)
            except Exception:
                return

        claimed = _ParentRecoveryClaim()
        owner = str(uuid.uuid4())

        def claim(group: CollaborationGroup) -> None:
            claimed.wait = None
            claimed.closing = False
            now = self._clock()
            if (
                (group.status != "active" and not group.parent_close_pending)
                or (group.parent_owner and now < group.parent_lease)
            ):
                return
            wait = group.parent_wait
            if group.parent_close_pending or now >= group.deadline or wait is None:
                if not group.parent_message_id or (
                    wait is None and not group.parent_close_pending and not group.parent_owner
                ):
                    return
                claimed.closing = True
                group.parent_close_pending = True
                group.status = "cancelling"
                group.parent_wait = None
                for member in group.members or []:
                    if member.runs and _active(member.runs[-1]):
                        member.runs[-1].cancel_requested = True
                claimed.wait = ParentWait()
                group.parent_owner = owner
                group.parent_lease = now + self.lease
                return

            ready = now >= wait.until or (input_ready and group.parent_message_id == input_message)
            ready = ready or any(event.sequence > wait.after for event in group.events or [])
            if not ready:
                return
            claimed.wait = deepcopy(wait)
            group.parent_owner = owner
            group.parent_lease = now + self.lease

        try:
            self.store.change(scope, claim, cancellation_event=cancellation_event)
        except CollaborationStoreError:
            return
        wait = claimed.wait
        if wait is None:
            return
        binding = CollaborationParentBinding(
            runtime=self,
            scope=scope,
            owner=owner,
            seen=wait.after,
            wait_until=wait.until,
            closing=claimed.closing,
        )
        self._launch_parent_recovery(binding, wait.snapshot, cancellation_event)

    def _launch_parent_recovery(
        self,
        binding: CollaborationParentBinding,
        snapshot: bytes | None,
        server_cancellation: Event | None,
    ) -> None:
        with self._workers_changed:
            thread = Thread(
                target=self._parent_recovery_entry,
                args=(binding, snapshot, server_cancellation),
                name=f"agent-parent-recovery-{binding.scope.id[:8]}",
                daemon=True,
            )
            self._parent_workers[binding.owner] = thread
            thread.start()

    def _parent_recovery_entry(
        self,
        binding: CollaborationParentBinding,
        snapshot: bytes | None,
        server_cancellation: Event | None,
    ) -> None:
        callback_cancellation = Event()
        heartbeat_cancellation, stop_heartbeat = binding.start()
        monitor_stop = Event()

        def monitor() -> None:
            while not monitor_stop.wait(min(self.poll_interval, 0.1)):
                if heartbeat_cancellation.is_set() or (
                    server_cancellation is not None and server_cancellation.is_set()
                ):
                    callback_cancellation.set()
                    return

        monitor_thread = Thread(target=monitor, name=f"agent-parent-cancel-{binding.scope.id[:8]}", daemon=True)
        monitor_thread.start()
        error: Exception | None = None
        try:
            if binding.closing:
                self.check_parent_finalization(binding.scope, binding.owner)
            else:
                self.check_parent(binding.scope, binding.owner)
            if self.wake_parent is None:
                return
            self.wake_parent(callback_cancellation, binding, snapshot)
            if callback_cancellation.is_set():
                raise CollaborationStoreError("parent recovery canceled")
            if binding.closing:
                def acknowledge(group: CollaborationGroup) -> None:
                    group.parent_close_pending = False
                    self._settle(group)

                self.store.change(binding.scope, acknowledge)
        except Exception as exc:
            error = exc
            if not binding.closing and not callback_cancellation.is_set():
                try:
                    self.cancel(binding.scope, parent_owner=binding.owner)
                except CollaborationStoreError:
                    pass
        finally:
            monitor_stop.set()
            monitor_thread.join()
            stop_heartbeat()
            with self._workers_changed:
                self._parent_workers.pop(binding.owner, None)
                self._workers_changed.notify_all()
        if error is not None:
            logger.warning(
                "collaboration parent recovery failed for %s",
                binding.scope.id,
                exc_info=(type(error), error, error.__traceback__),
            )

    def spawn(
        self,
        scope: CollaborationScope,
        key: str,
        name: str,
        agent_id: str,
        config: str,
        query: str,
        *,
        parent_owner: str | None = None,
        cancellation_event: Event | None = None,
    ) -> str:
        if (
            not key or _byte_length(key) > 512 or _byte_length(config) > 65536 or _byte_length(agent_id) > 64
            or not _TASK_NAME.fullmatch(name) or not query.strip() or _byte_length(query) > 16000
        ):
            raise ValueError("invalid task name, request id or task (maximum 16000 bytes)")

        member_id, run_id, session_id = (str(uuid.uuid4()) for _ in range(3))
        result_id = member_id

        def mutate(group: CollaborationGroup) -> None:
            nonlocal result_id
            requests = _request_map(group)
            if requests.get(key):
                result_id = requests[key]
                return
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            if _current_turn_member_count(group) >= _MAX_TURN_CHILDREN:
                raise ValueError("maximum 16 child agents per task")
            try:
                _find_member(group, name)
            except ValueError:
                pass
            else:
                raise ValueError("task name already exists")
            _reserve_input(group, _byte_length(query) + _byte_length(config))
            _member_list(group).append(CollaborationMember(
                id=member_id,
                name=name,
                agent_id=agent_id,
                session_id=session_id,
                config_snapshot=config,
                runs=[CollaborationRun(id=run_id, state="queued", query=query)],
            ))
            requests[key] = member_id

        self.store.change(scope, mutate, parent_owner=parent_owner, cancellation_event=cancellation_event)
        return result_id

    def send(
        self,
        scope: CollaborationScope,
        key: str,
        target: str,
        query: str,
        expected_run_id: str = "",
        followup: bool = False,
        *,
        parent_owner: str | None = None,
        cancellation_event: Event | None = None,
    ) -> str:
        if not key or _byte_length(key) > 512 or not query.strip() or _byte_length(query) > 16000:
            raise ValueError("message is empty or too large")

        new_run_id = str(uuid.uuid4())
        result_id = new_run_id

        def mutate(group: CollaborationGroup) -> None:
            nonlocal result_id
            requests = _request_map(group)
            result_id = new_run_id
            if requests.get(key):
                result_id = requests[key]
                return
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            member = _find_member(group, target)
            run = _current(member)
            if expected_run_id and expected_run_id != run.id:
                raise CollaborationConflict("collaboration changed; refresh its state")
            if run.state == "needs_attention":
                raise ValueError("execution outcome is uncertain; create a new task only after checking its effects")
            if followup and len(member.runs) >= _MAX_RUNS_PER_CHILD:
                raise ValueError("maximum 8 turns per child")
            if run.cancel_requested and _active(run):
                raise ValueError("child is stopping; wait for its terminal state")
            mail = member.mail or []
            if len(mail) >= _MAX_MAIL_PER_CHILD or len(requests) >= _MAX_REQUESTS_PER_GROUP:
                raise ValueError("message budget exhausted")
            _reserve_input(group, _byte_length(query))
            if followup and not _active(run):
                if member.inherited and _current_turn_member_count(group) >= _MAX_TURN_CHILDREN:
                    raise ValueError("maximum 16 child agents per task")
                member.inherited = False
                if member.runs is None:
                    member.runs = []
                member.runs.append(CollaborationRun(id=new_run_id, state="queued", query=query))
            else:
                group.next_sequence += 1
                kind = "followup" if followup else "message"
                member.mail = mail
                member.mail.append(CollaborationEvent(group.next_sequence, "root", run.id, kind, query))
                result_id = run.id
            requests[key] = result_id

        self.store.change(scope, mutate, parent_owner=parent_owner, cancellation_event=cancellation_event)
        return result_id

    def interrupt(
        self,
        scope: CollaborationScope,
        target: str,
        expected_run_id: str = "",
        *,
        parent_owner: str | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        def mutate(group: CollaborationGroup) -> None:
            member = _find_member(group, target)
            run = _current(member)
            if expected_run_id and expected_run_id != run.id:
                raise CollaborationConflict("collaboration changed; refresh its state")
            if not _active(run):
                return
            run.cancel_requested = True
            if run.state in {"queued", "waiting"}:
                run.state = "interrupted"
                group.publish_run(member, run)

        self.store.change(scope, mutate, parent_owner=parent_owner, cancellation_event=cancellation_event)

    def cancel(
        self,
        scope: CollaborationScope,
        message_id: str = "",
        *,
        parent_owner: str | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        def mutate(group: CollaborationGroup) -> None:
            if message_id and message_id != group.parent_message_id and (group.parent_message_id or message_id != group.scope.id):
                return
            if group.status in {"completed", "cancelled"}:
                return
            group.cancel()

        self.store.change(scope, mutate, parent_owner=parent_owner, cancellation_event=cancellation_event)

    def finish(
        self,
        scope: CollaborationScope,
        observed_sequence: int,
        *,
        parent_owner: str | None = None,
        cancellation_event: Event | None = None,
    ) -> bool:
        """Close a parent group only after every result event was observed."""
        finished = False

        def mutate(group: CollaborationGroup) -> None:
            nonlocal finished
            finished = False
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            if group.next_sequence != observed_sequence:
                return
            for member in group.members or []:
                if member.runs and _active(member.runs[-1]):
                    return
                if any(run.cancel_requested and run.prompt_id for run in member.runs or []):
                    return
            group.status = "completed"
            group.parent_wait = None
            finished = True

        self.store.change(scope, mutate, parent_owner=parent_owner, cancellation_event=cancellation_event)
        return finished

    def wait(
        self,
        scope: CollaborationScope,
        after_sequence: int,
        timeout: float,
        *,
        cancellation_event: Event | None = None,
    ) -> bool:
        """Wait for a mailbox event, checking durable state before sleeping."""
        deadline = monotonic() + timeout
        while True:
            group = self.store.read(scope)
            if group.status != "active":
                raise CollaborationClosed("collaboration is closed")
            if any(event.sequence > after_sequence for event in group.events or []):
                return True
            remaining = deadline - monotonic()
            if remaining <= 0:
                return False
            if cancellation_event is not None and cancellation_event.wait(min(remaining, self.poll_interval)):
                raise CollaborationStoreError("collaboration wait canceled")
            if cancellation_event is None:
                sleep(min(remaining, self.poll_interval))

    def inbox(self, work: CollaborationWork, after_sequence: int) -> list[CollaborationEvent]:
        """Durably acknowledge child guidance before returning it for execution."""
        group = self.store.read(work.scope)
        member = _find_member(group, work.member.id)
        if not any(event.sequence > after_sequence for event in member.mail or []):
            return []
        output: list[CollaborationEvent] = []

        def acknowledge(current_group: CollaborationGroup) -> None:
            output.clear()
            current_member = _find_member(current_group, work.member.id)
            run = _current(current_member)
            now = self._clock()
            if (
                run.id != work.run.id or run.owner != work.run.owner or run.state != "running"
                or now > run.lease
            ):
                raise CollaborationConflict("collaboration changed; refresh its state")
            if current_group.status != "active" or run.cancel_requested:
                raise CollaborationClosed("collaboration is closed")
            for event in current_member.mail or []:
                if event.sequence > after_sequence:
                    output.append(deepcopy(event))
                    run.delivered_sequence = max(run.delivered_sequence, event.sequence)

        self.store.change(work.scope, acknowledge)
        return output

    def message_parent(self, work: CollaborationWork, key: str, content: str) -> None:
        """Publish a child message once while its execution lease remains valid."""
        if not key or _byte_length(key) > 512 or not content.strip() or _byte_length(content) > 16000:
            raise ValueError("invalid child message request (maximum 16000 UTF-8 bytes)")

        def mutate(group: CollaborationGroup) -> None:
            requests = _request_map(group)
            if requests.get(key):
                return
            member = _find_member(group, work.member.id)
            run = _current(member)
            now = self._clock()
            if (
                group.status != "active" or run.id != work.run.id or run.owner != work.run.owner
                or run.state != "running" or run.cancel_requested or now > run.lease
            ):
                raise CollaborationConflict("collaboration changed; refresh its state")
            if len(requests) >= _MAX_REQUESTS_PER_GROUP:
                raise ValueError("message budget exhausted")
            _reserve_input(group, _byte_length(content))
            group.next_sequence += 1
            events = group.events if group.events is not None else []
            group.events = events
            events.append(CollaborationEvent(group.next_sequence, member.name, run.id, "message", content))
            requests[key] = run.id

        self.store.change(work.scope, mutate)

    def check_owner(self, work: CollaborationWork) -> None:
        """Reject child side effects after cancellation, takeover, or lease expiry."""
        group = self.store.read(work.scope)
        member = _find_member(group, work.member.id)
        run = _current(member)
        if (
            group.status != "active" or run.state != "running" or run.cancel_requested
            or run.id != work.run.id or run.owner != work.run.owner or self._clock() > run.lease
        ):
            raise CollaborationConflict("collaboration changed; refresh its state")

    def set_run_messages(self, work: CollaborationWork, user_message_id: str, message_id: str) -> None:
        """Persist child transcript identity while the execution lease is held."""
        self._change_work(work, lambda _group, run: (
            setattr(run, "user_message_id", user_message_id),
            setattr(run, "message_id", message_id),
        ))

    def await_prompt(self, work: CollaborationWork, prompt: CollaborationPromptState) -> None:
        """Fence prompt registration to the current child run before UI delivery."""
        if not prompt.id:
            raise ValueError("child prompt requires an ID")
        self._change_work(work, lambda _group, run: (
            setattr(run, "prompt_id", prompt.id),
            setattr(run, "prompt", prompt),
        ))

    def _change_work(self, work: CollaborationWork, mutate: Callable) -> None:
        def change(group: CollaborationGroup) -> None:
            member = _find_member(group, work.member.id)
            run = _current(member)
            if (
                group.status != "active" or run.id != work.run.id or run.state != "running"
                or run.owner != work.run.owner or run.cancel_requested or self._clock() > run.lease
            ):
                raise CollaborationConflict("collaboration changed; refresh its state")
            mutate(group, run)

        self.store.change(work.scope, change)

    def reconcile_prompt(self, work: CollaborationWork, prompt: CollaborationPromptState) -> None:
        """Apply an observed broker transition once, without replaying in-flight tools."""
        def change(group: CollaborationGroup) -> None:
            member = next((item for item in group.members or [] if item.id == work.member.id), None)
            if member is None or not member.runs:
                return
            run = member.runs[-1]
            if run.id != work.run.id or run.prompt_id != work.run.prompt_id or not run.prompt_id:
                return
            if prompt.id != run.prompt_id:
                return
            now = self._clock()
            if run.state != "waiting" and not (run.state == "running" and now > run.lease):
                return
            if group.status != "active" or run.cancel_requested:
                run.state = "cancelled"
                group.publish_run(member, run)
                self._settle(group)
                return
            run.prompt = prompt
            if prompt.status in {"pending", "suspended"}:
                if run.state != "waiting":
                    group.publish_prompt_state(member, run, "waiting")
                run.state = "waiting"
                run.owner = ""
            elif prompt.status == "answered":
                run.state = "queued"
                run.owner = ""
                group.publish_prompt_state(member, run, "resumed")
            else:
                self._close_child_run(group, member, run, prompt.status)

        self.store.change(work.scope, change)

    def close_child_prompt(
        self, scope: CollaborationScope, session_id: str, message_id: str, prompt_id: str, status: str,
    ) -> None:
        if not session_id or (not message_id and not prompt_id):
            return

        def change(group: CollaborationGroup) -> None:
            for member in group.members or []:
                if member.session_id != session_id:
                    continue
                for run in member.runs or []:
                    if run.prompt_id != prompt_id and (not message_id or run.message_id != message_id):
                        continue
                    if not _active(run) and not run.prompt_id and run.state != "needs_attention":
                        return
                    self._close_child_run(group, member, run, status)
                    return

        self.store.change(scope, change)

    def clear_cancelled_prompt(self, work: CollaborationWork) -> None:
        def change(group: CollaborationGroup) -> None:
            member = next((item for item in group.members or [] if item.id == work.member.id), None)
            if member is None:
                return
            run = next((item for item in member.runs or [] if item.id == work.run.id), None)
            if (
                run is None or run.prompt_id != work.run.prompt_id
                or (group.status == "active" and not run.cancel_requested)
            ):
                return
            run.prompt_id = ""
            run.prompt = None
            self._settle(group)

        self.store.change(work.scope, change)

    def record_progress(self, work: CollaborationWork, progress) -> None:
        progress.tool_name = progress.tool_name[:128]
        progress.tool_call_id = progress.tool_call_id[:128]
        progress.updated_at = self._clock()
        self._change_work(work, lambda _group, run: setattr(run, "progress", progress))

    def _close_child_run(
        self,
        group: CollaborationGroup, member: CollaborationMember, run: CollaborationRun, status: str,
    ) -> None:
        closed_before_execution = status in {"expired", "canceled", "superseded"} and run.state != "running"
        if closed_before_execution:
            if run.state != "interrupted":
                run.state = "interrupted"
                run.owner = ""
                run.cancel_requested = False
                run.result.error = "child prompt closed before the tool ran; followup_task can continue this child"
                group.publish_run(member, run)
        elif _active(run) or run.state == "needs_attention":
            if run.state != "needs_attention":
                run.state = "needs_attention"
                run.owner = ""
                run.result.error = "child prompt closed or execution outcome uncertain; not replayed"
                group.publish_run(member, run)
        run.prompt_id = ""
        run.prompt = None
        self._settle(group)

    def tick(self, cancellation_event: Event | None = None) -> None:
        """Recover expired leases and atomically claim queued runs for execution."""
        if cancellation_event is not None and cancellation_event.is_set():
            return
        try:
            scopes = self.store.pending()
        except CollaborationStoreError:
            return
        for scope in scopes:
            if cancellation_event is not None and cancellation_event.is_set():
                return
            if self.reconcile is not None:
                try:
                    self.reconcile(scope)
                except Exception:
                    continue
            self._wake_parent(scope, cancellation_event)
            with self._lock:
                capacity = max(self.max_running - self._running, 0) if self.max_running > 0 else -1
            claimed: list[CollaborationWork] = []

            def claim(group: CollaborationGroup) -> None:
                claimed.clear()
                now = self._clock()
                running = 0
                if now > group.deadline and group.status == "active":
                    group.status = "cancelling"
                    group.parent_close_pending = self.wake_parent is not None and bool(group.parent_message_id)
                    group.parent_wait = None
                    for member in group.members or []:
                        if member.runs:
                            member.runs[-1].cancel_requested = True
                for member in group.members or []:
                    if not member.runs:
                        continue
                    run = member.runs[-1]
                    if run.state == "running" and now > run.lease:
                        run.state = "needs_attention"
                        run.result.error = "executor lease expired; execution was not replayed"
                        group.publish_run(member, run)
                    if run.state == "running":
                        running += 1
                for member in group.members or []:
                    if not member.runs:
                        continue
                    run = member.runs[-1]
                    if run.state == "waiting" and (group.status != "active" or run.cancel_requested):
                        run.state = "cancelled"
                        group.publish_run(member, run)
                    if run.state != "queued":
                        continue
                    if group.status != "active" or run.cancel_requested:
                        run.state = "cancelled"
                        group.publish_run(member, run)
                        continue
                    if running >= self.concurrency or len(claimed) == capacity:
                        continue
                    run.state = "running"
                    run.owner = str(uuid.uuid4())
                    run.lease = now + self.lease
                    self._touch_deadline(group, now)
                    run.attempt += 1
                    running += 1
                    member_copy = deepcopy(member)
                    member_copy.runs = None
                    member_copy.mail = None
                    claimed.append(CollaborationWork(scope, member_copy, deepcopy(run)))
                self._settle(group)

            try:
                self.store.change(scope, claim, cancellation_event=cancellation_event)
            except CollaborationStoreError:
                continue
            for work in claimed:
                self._launch(work, cancellation_event)

    def start(self, parent_cancellation: Event | None = None) -> None:
        """Start the recovery/claim loop once; repeated starts are idempotent."""
        with self._lock:
            if self._started:
                return
            self._started = True
            stop_event = Event()
            self._stop_event = stop_event
            self._scheduler = Thread(
                target=self._schedule_loop,
                args=(stop_event, parent_cancellation),
                name="agent-collaboration-scheduler",
                daemon=True,
            )
            self._scheduler.start()

    def stop(self, timeout: float | None = None) -> None:
        with self._lock:
            stop_event, scheduler = self._stop_event, self._scheduler
        if stop_event is None or scheduler is None:
            return
        stop_event.set()
        scheduler.join(timeout)
        if scheduler.is_alive():
            raise TimeoutError("collaboration scheduler did not stop before the deadline")

    def _schedule_loop(self, stop_event: Event, parent_cancellation: Event | None) -> None:
        last_prune = 0.0
        while not stop_event.is_set():
            if parent_cancellation is not None and parent_cancellation.is_set():
                stop_event.set()
                break
            self.tick(stop_event)
            now = monotonic()
            if self.prune is not None and self.prune_interval > 0 and now - last_prune >= self.prune_interval:
                last_prune = now
                try:
                    self.prune()
                except Exception:
                    pass
            stop_event.wait(self.poll_interval)
        # Match Go Stop: wait for child executions and parent recovery workers.
        with self._workers_changed:
            while self._running or self._parent_workers:
                self._workers_changed.wait(self.poll_interval)

    def _launch(self, work: CollaborationWork, server_cancellation: Event | None) -> None:
        with self._lock:
            run_cancel = Event()
            self._run_cancellations[work.run.id] = run_cancel
            thread = Thread(
                target=self._worker_entry,
                args=(work, run_cancel, server_cancellation),
                name=f"agent-child-{work.run.id[:8]}",
                daemon=True,
            )
            self._workers[work.run.id] = thread
            self._running += 1
            thread.start()

    def _worker_entry(self, work: CollaborationWork, run_cancel: Event, server_cancellation: Event | None) -> None:
        try:
            self._execute(work, run_cancel, server_cancellation)
        finally:
            with self._workers_changed:
                self._workers.pop(work.run.id, None)
                self._run_cancellations.pop(work.run.id, None)
                self._running -= 1
                self._workers_changed.notify_all()

    def _execute(self, work: CollaborationWork, run_cancel: Event, server_cancellation: Event | None) -> None:
        heartbeat_stop = Event()
        heartbeat = Thread(
            target=self._heartbeat,
            args=(work, run_cancel, heartbeat_stop, server_cancellation),
            name=f"agent-child-heartbeat-{work.run.id[:8]}",
            daemon=True,
        )
        heartbeat.start()
        result = CollaborationResult()
        run_error: Exception | None = None
        try:
            if self.runner is None:
                raise RuntimeError("executor is unavailable")
            result = self.runner(run_cancel, work)
            if result is None:
                raise RuntimeError("executor returned no result")
        except Exception as exc:
            run_error = exc
        finally:
            heartbeat_stop.set()
            heartbeat.join()
        if server_cancellation is not None and server_cancellation.is_set():
            return  # The in-flight side effect is uncertain; its lease fences replay.

        def finish(group: CollaborationGroup) -> None:
            member = _find_member(group, work.member.id)
            run = _current(member)
            now = self._clock()
            if run.id != work.run.id or run.owner != work.run.owner or run.state != "running" or now > run.lease:
                raise CollaborationConflict("collaboration changed; refresh its state")
            if result.suspended and run_error is None and group.status == "active" and not run.cancel_requested and run.prompt_id:
                run.state = "waiting"
                run.owner = ""
                self._touch_deadline(group, now)
                group.publish_prompt_state(member, run, "waiting")
                return
            result.consumed_sequence = max(result.consumed_sequence, run.delivered_sequence)
            run.result = deepcopy(result)
            run.result.error = _truncate(run.result.error, 1000)
            run.state = "succeeded"
            if result.truncated:
                run.state = "failed"
                run.result.error = (
                    "Child answer reached its output limit; the attached answer is partial, not a complete deliverable."
                )
            if run_error is not None:
                run.state = "failed"
                run.result.error = _truncate(str(run_error), 1000)
            if run.cancel_requested or group.status != "active":
                run.state = "interrupted" if group.status == "active" else "cancelled"
            group.publish_run(member, run)
            run.result.answer = ""
            mail = member.mail or []
            followups = [
                item.content for item in mail
                if item.kind == "followup" and item.run_id == run.id and item.sequence > result.consumed_sequence
            ]
            if followups and group.status == "active" and not run.cancel_requested and member.runs and len(member.runs) < _MAX_RUNS_PER_CHILD:
                member.runs.append(CollaborationRun(
                    id=str(uuid.uuid4()), state="queued", query="\n\n".join(followups),
                ))
            member.mail = [
                item for item in mail if item.kind != "followup" and item.sequence > result.consumed_sequence
            ] or None
            self._settle(group)

        try:
            self.store.change(work.scope, finish)
        except CollaborationStoreError:
            # A stale or failed commit cannot be allowed to overwrite a newer owner.
            logger.warning("collaboration run %s result commit failed", work.run.id, exc_info=True)
            return

    def _heartbeat(
        self,
        work: CollaborationWork,
        run_cancel: Event,
        heartbeat_stop: Event,
        server_cancellation: Event | None,
    ) -> None:
        interval = min(max(self.poll_interval, 1.0), max(self.lease.total_seconds() / 3, 0.001))
        lease_until = work.run.lease
        while not heartbeat_stop.wait(interval):
            if server_cancellation is not None and server_cancellation.is_set():
                run_cancel.set()
                return
            stop = False

            def renew(group: CollaborationGroup) -> None:
                nonlocal stop, lease_until
                member = _find_member(group, work.member.id)
                run = _current(member)
                now = self._clock()
                if run.id != work.run.id or run.owner != work.run.owner or run.state != "running" or now > run.lease:
                    raise CollaborationConflict("collaboration changed; refresh its state")
                if group.status != "active" or run.cancel_requested:
                    stop = True
                if run.lease - now < self.lease * (2 / 3):
                    run.lease = now + self.lease
                    self._touch_deadline(group, now)
                lease_until = run.lease

            try:
                self.store.change(work.scope, renew)
            except (CollaborationConflict, CollaborationClosed, CollaborationScopeError, CollaborationHistoryLimit):
                run_cancel.set()
                return
            except Exception:
                if self._clock() > lease_until:
                    run_cancel.set()
                    return
                continue
            if stop:
                run_cancel.set()
                return

    def _touch_deadline(self, group: CollaborationGroup, now: datetime) -> None:
        horizon = _COLLABORATION_HORIZON
        until = now + horizon
        if group.deadline < until - horizon / 10:
            group.deadline = until

    @staticmethod
    def _settle(group: CollaborationGroup) -> None:
        if group.status != "cancelling" or group.parent_close_pending:
            return
        for member in group.members or []:
            if member.runs and _active(member.runs[-1]):
                return
            if any(run.prompt_id for run in member.runs or []):
                return
        group.status = "cancelled"
