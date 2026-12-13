"""Human-in-the-loop prompt lifecycle for agent runs.

The prompt row is the source of truth. Local events only reduce answer
latency; periodic reads and owner leases recover from missed wakeups or a dead
worker. Kind-specific request validation stays with the caller.
"""

from __future__ import annotations

import logging
import json
import threading
import time
import os
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import uuid4

from redis import Redis
from rag_agentic.models.agent_prompt import (
    PROMPT_ANSWERED,
    PROMPT_CANCELED,
    PROMPT_DONE,
    PROMPT_EXECUTING,
    PROMPT_EXPIRED,
    PROMPT_FAILED,
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    PROMPT_SUPERSEDED,
    AgentPrompt,
    AgentPromptTransition,
    AgentRunSuspension,
)

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL = 3.0
DEFAULT_LEASE_TTL = 30.0
DEFAULT_RENEW_INTERVAL = 10.0
DEFAULT_SUSPEND_EXPIRY = 24 * 60 * 60.0
LEASED_STATUSES = (PROMPT_PENDING, PROMPT_ANSWERED, PROMPT_EXECUTING)


class PromptStore(Protocol):
    def create(self, row: AgentPrompt) -> None: ...
    def get(self, prompt_id: str) -> AgentPrompt | None: ...
    def transition(self, prompt_id: str, transition: AgentPromptTransition) -> bool: ...
    def renew_lease(self, prompt_id: str, owner: str, until: datetime) -> bool: ...
    def list_stale_leases(self, statuses: list[str], before: datetime, limit: int) -> list[AgentPrompt]: ...
    def list_expired(self, before: datetime, limit: int) -> list[AgentPrompt]: ...
    def list_by_session(self, session_id: str, statuses: list[str]) -> list[AgentPrompt]: ...


class SuspensionStore(Protocol):
    def save(self, row: AgentRunSuspension) -> None: ...
    def get(self, assistant_message_id: str) -> AgentRunSuspension | None: ...
    def delete(self, assistant_message_id: str, prompt_id: str) -> None: ...


@dataclass
class SuspendSpec:
    snapshot: Any
    snapshot_version: int


@dataclass
class PromptSpec:
    prompt: AgentPrompt
    timeout: float
    timeout_reason: str = ""
    emit: Callable[[AgentPrompt], None] | None = None
    suspend: SuspendSpec | None = None
    fallback_timeout: float = 0.0


@dataclass
class PromptDelegation:
    """Parent-owned callbacks attached around delegated tool execution."""

    register: Callable[[AgentPrompt], None] | None = None
    check: Callable[[], None] | None = None


_delegation: ContextVar[PromptDelegation | None] = ContextVar("agent_prompt_delegation", default=None)


@contextmanager
def prompt_delegation(delegation: PromptDelegation):
    """Bind parent prompt ownership to the current synchronous task context."""
    token = _delegation.set(delegation)
    try:
        yield
    finally:
        _delegation.reset(token)


def check_delegation(canceled: threading.Event | None = None) -> None:
    """Reject canceled or stale delegated work before prompt side effects."""
    if canceled is not None and canceled.is_set():
        raise PromptBrokerError("delegated run canceled")
    delegation = _delegation.get()
    if delegation is not None and delegation.check is not None:
        delegation.check()


@dataclass
class PromptOutcome:
    prompt: AgentPrompt | None = None
    answered: bool = False
    timed_out: bool = False
    canceled: bool = False
    suspended: bool = False
    detached: bool = False
    expires_at: datetime | None = None
    reason: str = ""


@dataclass
class ResolveRequest:
    tenant_id: int
    user_id: str
    prompt_id: str
    response: Any
    session_id: str = ""
    kind: str = ""


@dataclass
class PromptResolution:
    prompt: AgentPrompt
    resume: bool = False
    owner_gone: bool = False
    owner_lease_until: datetime | None = None


@dataclass
class PromptRunHooks:
    recover_answered: Callable[[AgentPrompt], bool] | None = None
    suspended: Callable[[AgentPrompt, AgentRunSuspension], None] | None = None
    closed: Callable[[AgentPrompt, AgentRunSuspension, str], None] | None = None


REASON_OWNER_STOPPED = "the replica waiting on this prompt stopped"
REASON_RESUME_STOPPED = "the run resuming after this prompt was interrupted before the tool ran"
REASON_EXECUTE_STOPPED = "the run was interrupted while the approved tool was running; its outcome is unknown"
REASON_PROMPT_EXPIRED = "the prompt expired before it was answered"
REASON_PROMPT_SUPERSEDE = "the user moved on without answering this prompt"
REAP_BATCH = 100


class PromptBrokerError(RuntimeError):
    """Base exception for prompt lifecycle failures."""


class PromptNotFound(PromptBrokerError):
    pass


class TenantMismatch(PromptBrokerError):
    pass


class UserMismatch(PromptBrokerError):
    pass


class AlreadyResolved(PromptBrokerError):
    pass


class InvalidResponse(PromptBrokerError):
    pass


class PromptBroker:
    """Coordinates prompt storage, local waiters, validation and leases."""

    def __init__(
        self,
        store: PromptStore | None = None,
        suspensions: SuspensionStore | None = None,
        redis_client: Redis | None = None,
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        lease_ttl: float = DEFAULT_LEASE_TTL,
        renew_interval: float = DEFAULT_RENEW_INTERVAL,
        suspend_expiry: float = DEFAULT_SUSPEND_EXPIRY,
    ) -> None:
        if poll_interval <= 0 or lease_ttl <= 0 or renew_interval <= 0:
            raise ValueError("poll and lease intervals must be positive")
        if store is None:
            raise ValueError("prompt broker requires a durable prompt store")
        self.store = store
        self.suspensions = suspensions
        self.redis = redis_client
        self.poll_interval = poll_interval
        self.lease_ttl = lease_ttl
        self.renew_interval = renew_interval
        self.suspend_expiry = suspend_expiry
        self._mu = threading.RLock()
        self._waiters: dict[str, threading.Event] = {}
        self._validators: dict[str, Callable[[Any, Any], None]] = {}
        self._instance_id = str(uuid4())
        self._shutdown = threading.Event()
        if self.redis is not None:
            threading.Thread(target=self._run_subscriber, daemon=True, name="agent-prompt-subscriber").start()

    def close(self) -> None:
        """Stop this broker's optional Redis wake-up listener."""
        self._shutdown.set()

    def register_kind(self, kind: str, validate: Callable[[Any, Any], None]) -> None:
        with self._mu:
            self._validators[kind] = validate

    def session_prompts(self, session_id: str, statuses: list[str]) -> list[AgentPrompt]:
        return self.store.list_by_session(session_id, statuses)

    def await_prompt(
        self,
        spec: PromptSpec,
        *,
        canceled: threading.Event | None = None,
    ) -> PromptOutcome:
        prompt = spec.prompt
        if prompt is None:
            raise ValueError("agent prompt: nil prompt")
        delegation = _delegation.get()
        if delegation is not None:
            check_delegation(canceled)
        suspend_spec = spec.suspend
        timeout = spec.timeout
        fallback_timeout = spec.fallback_timeout
        if delegation is not None:
            if suspend_spec is None:
                raise ValueError("delegated prompts require a durable snapshot")
            fallback_timeout = 0
            timeout = 0
        prompt.assign_id()
        owner = str(uuid4())
        snapshot_saved = False
        if suspend_spec is not None:
            if not prompt.assistant_message_id:
                raise ValueError("agent prompt: a suspendable prompt needs an assistant message")
            if self.suspensions is None:
                if fallback_timeout <= 0:
                    raise PromptBrokerError("suspendable prompt requires a suspension store")
                timeout, suspend_spec = fallback_timeout, None
            else:
                prompt.suspendable = True
                try:
                    self.suspensions.save(AgentRunSuspension(
                        assistant_message_id=prompt.assistant_message_id,
                        tenant_id=prompt.tenant_id,
                        session_id=prompt.session_id,
                        prompt_id=prompt.id,
                        snapshot_version=suspend_spec.snapshot_version,
                        snapshot=suspend_spec.snapshot,
                    ))
                    snapshot_saved = True
                except Exception as exc:
                    if fallback_timeout <= 0:
                        raise PromptBrokerError("persist run state") from exc
                    logger.warning("persist run state of prompt %s; falling back to in-memory wait: %s", prompt.id, exc)
                    timeout, suspend_spec, prompt.suspendable = fallback_timeout, None, False

        if delegation is not None and delegation.register is not None:
            try:
                delegation.register(prompt)
            except Exception:
                if snapshot_saved:
                    self._drop_snapshot(prompt.assistant_message_id, prompt.id)
                raise

        prompt.status = PROMPT_PENDING
        prompt.owner_instance = owner
        prompt.lease_until = _now() + timedelta(seconds=self.lease_ttl)
        try:
            self.store.create(prompt)
        except Exception:
            if snapshot_saved:
                self._drop_snapshot(prompt.assistant_message_id, prompt.id)
            raise
        wake = threading.Event()
        with self._mu:
            self._waiters[prompt.id] = wake
        outcome: PromptOutcome | None = None
        try:
            if spec.emit is not None:
                try:
                    spec.emit(prompt)
                except Exception as exc:
                    self._close_as_owner(prompt.id, owner, PROMPT_CANCELED, "prompt could not be delivered")
                    raise PromptBrokerError("emit agent prompt") from exc

            deadline = time.monotonic() + max(timeout, 0)
            next_renewal = time.monotonic() + self.renew_interval
            while True:
                outcome = self._closed(prompt.id, owner)
                if outcome is not None:
                    return outcome
                now = time.monotonic()
                if canceled is not None and canceled.is_set():
                    outcome = self._close_as_owner(prompt.id, owner, PROMPT_CANCELED, "request canceled")
                    return outcome
                if now >= deadline:
                    if suspend_spec is not None:
                        outcome = self._suspend(prompt.id, owner)
                    else:
                        outcome = self._close_as_owner(prompt.id, owner, PROMPT_EXPIRED, spec.timeout_reason)
                    return outcome
                if now >= next_renewal:
                    try:
                        self.store.renew_lease(prompt.id, owner, _now() + timedelta(seconds=self.lease_ttl))
                    except Exception:
                        logger.warning("renew agent prompt lease %s failed", prompt.id, exc_info=True)
                    next_renewal = now + self.renew_interval
                wake.wait(min(self.poll_interval, max(0, deadline - now), max(0, next_renewal - now)))
                wake.clear()
        finally:
            with self._mu:
                if self._waiters.get(prompt.id) is wake:
                    del self._waiters[prompt.id]
            if snapshot_saved and (outcome is None or not outcome.suspended):
                row = self.store.get(prompt.id)
                if row is None or row.owner_instance == owner:
                    self._drop_snapshot(prompt.assistant_message_id, prompt.id)

    def resolve(self, request: ResolveRequest) -> PromptResolution:
        row = self.store.get(request.prompt_id)
        if row is None or (request.kind and row.kind != request.kind) or (request.session_id and row.session_id != request.session_id):
            raise PromptNotFound("agent prompt not found")
        if row.tenant_id != request.tenant_id:
            raise TenantMismatch("workspace mismatch for agent prompt")
        if row.user_id and row.user_id != request.user_id:
            raise UserMismatch("user mismatch for agent prompt")
        if not row.is_open():
            raise AlreadyResolved("agent prompt already resolved")
        with self._mu:
            validate = self._validators.get(row.kind)
        if validate is None:
            raise InvalidResponse(f"unsupported prompt kind {row.kind!r}")
        try:
            validate(row.request, request.response)
        except Exception as exc:
            raise InvalidResponse(str(exc)) from exc

        now = _now()
        if row.status == PROMPT_PENDING and row.suspendable and row.lease_until and row.lease_until < now:
            self._reap_pending(row)
            row = self.store.get(request.prompt_id)
            if row is None:
                raise PromptNotFound("agent prompt not found")
            if not row.is_open():
                raise AlreadyResolved("agent prompt already resolved")
        previous_lease = row.lease_until
        owner_gone = not row.owner_instance or (
            row.status == PROMPT_SUSPENDED and previous_lease is not None and previous_lease < now
        )
        owner, lease = str(uuid4()), now + timedelta(seconds=self.lease_ttl)
        common = dict(
            to_status=PROMPT_ANSWERED,
            response=request.response,
            resolved_by=request.user_id,
            resolved_at=now,
        )
        if self.store.transition(request.prompt_id, AgentPromptTransition(
            from_statuses=[PROMPT_SUSPENDED], unexpired_at=now,
            owner=owner, lease_until=lease, **common,
        )):
            row.status, row.response = PROMPT_ANSWERED, request.response
            row.resolved_by, row.resolved_at = request.user_id, now
            row.owner_instance, row.lease_until = owner, lease
            return PromptResolution(row, resume=True, owner_gone=owner_gone, owner_lease_until=previous_lease)
        if not self.store.transition(request.prompt_id, AgentPromptTransition(
            from_statuses=[PROMPT_PENDING], **common,
        )):
            raise AlreadyResolved("agent prompt already resolved")
        self._wake(request.prompt_id)
        row.status, row.response = PROMPT_ANSWERED, request.response
        row.resolved_by, row.resolved_at = request.user_id, now
        return PromptResolution(row)

    def consume(self, prompt_id: str, to_status: str, owner: str) -> bool:
        check_delegation()
        if to_status not in (PROMPT_EXECUTING, PROMPT_DONE):
            raise ValueError("consumption target must be executing or done")
        last_error: Exception | None = None
        for attempt, delay in enumerate((0.0, 0.1, 0.4)):
            if delay:
                time.sleep(delay)
            try:
                changed = self.store.transition(prompt_id, AgentPromptTransition(
                    from_statuses=[PROMPT_ANSWERED], to_status=to_status, expected_owner=owner,
                ))
                if changed or attempt == 0:
                    return changed
                # A previous write may have committed despite a lost response.
                break
            except Exception as exc:
                last_error = exc
        try:
            row = self.store.get(prompt_id)
        except Exception as read_error:
            if last_error is None:
                last_error = read_error
            row = None
        if last_error is not None:
            # Read after an ambiguous storage failure to avoid executing a
            # side effect twice when the database committed before disconnect.
            if row is None or row.owner_instance != owner:
                return False
            if row.status == to_status:
                return True
            if row.status != PROMPT_ANSWERED:
                return False
            reason = "could not persist prompt consumption; tool was not executed"
            try:
                self.store.transition(prompt_id, AgentPromptTransition(
                    from_statuses=[PROMPT_ANSWERED, PROMPT_EXECUTING],
                    to_status=PROMPT_FAILED, close_reason=reason, expected_owner=owner,
                ))
            except Exception:
                logger.warning("fail unconfirmed prompt consumption %s", prompt_id, exc_info=True)
            raise PromptBrokerError(f"consume agent prompt {prompt_id}") from last_error
        return False

    def mark_executed(self, prompt_id: str) -> None:
        if prompt_id:
            self.store.transition(prompt_id, AgentPromptTransition(
                from_statuses=[PROMPT_EXECUTING], to_status=PROMPT_DONE,
            ))

    def keep_lease(self, prompt_id: str, owner: str) -> Callable[[], None]:
        """Renew a resumed run's lease until stopped or ownership is lost."""
        stopped = threading.Event()

        def renew() -> None:
            while not stopped.wait(self.renew_interval):
                try:
                    if not self.store.renew_lease(
                        prompt_id, owner, _now() + timedelta(seconds=self.lease_ttl),
                    ):
                        return
                except Exception:
                    logger.warning("renew resumed prompt lease %s", prompt_id, exc_info=True)

        threading.Thread(target=renew, daemon=True, name=f"agent-prompt-lease-{prompt_id}").start()
        return stopped.set

    def fail(self, prompt_id: str, reason: str) -> None:
        self.store.transition(prompt_id, AgentPromptTransition(
            from_statuses=[PROMPT_ANSWERED, PROMPT_EXECUTING],
            to_status=PROMPT_FAILED, close_reason=reason,
        ))

    def reap(self, now: datetime | None = None, hooks: PromptRunHooks | None = None) -> int:
        """Take over abandoned waiters/runs and close expired suspensions."""
        now = now or _now()
        hooks = hooks or PromptRunHooks()
        reaped = 0
        pending = self.store.list_stale_leases([PROMPT_PENDING], now, REAP_BATCH)
        for row in pending:
            reaped += int(self._reap_pending_row(row, now, hooks))

        resuming = self.store.list_stale_leases([PROMPT_ANSWERED, PROMPT_EXECUTING], now, REAP_BATCH)
        for row in resuming:
            if row.status == PROMPT_ANSWERED and hooks.recover_answered is not None:
                if hooks.recover_answered(row):
                    continue
            try:
                state = self._run_state(row)
            except Exception:
                logger.warning("read run state of prompt %s; defer takeover", row.id, exc_info=True)
                continue
            if state is None:
                continue
            reason = REASON_EXECUTE_STOPPED if row.status == PROMPT_EXECUTING else REASON_RESUME_STOPPED
            reaped += int(self._close_run(
                row, state, [row.status], PROMPT_FAILED, reason, hooks, stale_before=now,
            ))

        expired = self.store.list_expired(now, REAP_BATCH)
        for row in expired:
            try:
                state = self._run_state(row)
            except Exception:
                logger.warning("read run state of expired prompt %s; defer close", row.id, exc_info=True)
                continue
            reaped += int(self._close_run(
                row, state, [PROMPT_SUSPENDED], PROMPT_EXPIRED, REASON_PROMPT_EXPIRED, hooks,
            ))
        return reaped

    def supersede_session(self, session_id: str, hooks: PromptRunHooks | None = None) -> int:
        """Close suspended prompts after the user starts a newer turn."""
        hooks = hooks or PromptRunHooks()
        rows = self.store.list_by_session(session_id, [PROMPT_SUSPENDED])
        closed = 0
        for row in rows:
            try:
                state = self._run_state(row)
            except Exception:
                logger.warning("read run state of superseded prompt %s; defer", row.id, exc_info=True)
                continue
            closed += int(self._close_run(
                row, state, [PROMPT_SUSPENDED], PROMPT_SUPERSEDED,
                REASON_PROMPT_SUPERSEDE, hooks,
            ))
        return closed

    def _suspend(self, prompt_id: str, owner: str) -> PromptOutcome:
        expires = _now() + timedelta(seconds=self.suspend_expiry) if self.suspend_expiry > 0 else None
        try:
            changed = self.store.transition(prompt_id, AgentPromptTransition(
                from_statuses=[PROMPT_PENDING], to_status=PROMPT_SUSPENDED,
                expires_at=expires, expected_owner=owner,
            ))
        except Exception:
            logger.warning("suspend agent prompt %s", prompt_id, exc_info=True)
            changed = False
        if not changed:
            closed = self._closed(prompt_id, owner)
            return closed or self._close_as_owner(prompt_id, owner, PROMPT_EXPIRED, "prompt could not be suspended")
        return PromptOutcome(
            prompt=AgentPrompt(id=prompt_id, status=PROMPT_SUSPENDED, expires_at=expires),
            suspended=True, expires_at=expires,
        )

    def _close_as_owner(self, prompt_id: str, owner: str, status: str, reason: str) -> PromptOutcome:
        try:
            changed = self.store.transition(prompt_id, AgentPromptTransition(
                from_statuses=[PROMPT_PENDING], to_status=status,
                close_reason=reason, expected_owner=owner,
            ))
        except Exception:
            logger.warning("close agent prompt %s", prompt_id, exc_info=True)
            changed = False
        if not changed:
            closed = self._closed(prompt_id, owner)
            if closed is not None:
                return closed
        return PromptOutcome(
            prompt=AgentPrompt(id=prompt_id, status=status, close_reason=reason),
            timed_out=status == PROMPT_EXPIRED,
            canceled=status == PROMPT_CANCELED,
            reason=reason,
        )

    def _closed(self, prompt_id: str, owner: str) -> PromptOutcome | None:
        row = self.store.get(prompt_id)
        if row is None or row.status == PROMPT_PENDING:
            return None
        if row.owner_instance != owner:
            return PromptOutcome(row, suspended=True, detached=True, expires_at=row.expires_at)
        if row.status == PROMPT_SUSPENDED:
            return PromptOutcome(row, suspended=True, expires_at=row.expires_at)
        return PromptOutcome(
            row,
            answered=row.status == PROMPT_ANSWERED,
            timed_out=row.status == PROMPT_EXPIRED,
            canceled=row.status == PROMPT_CANCELED,
            reason=row.close_reason,
        )

    def _wake(self, prompt_id: str) -> bool:
        with self._mu:
            waiter = self._waiters.get(prompt_id)
        if waiter is not None:
            waiter.set()
            return True
        if self.redis is None:
            return False
        payload = json.dumps({"prompt_id": prompt_id, "origin_id": self._instance_id})
        try:
            self.redis.publish(_pubsub_channel(), payload)
        except Exception:
            logger.warning("publish agent prompt wake for %s", prompt_id, exc_info=True)
        return False

    def _run_subscriber(self) -> None:
        channel = _pubsub_channel()
        backoff = 1.0
        while not self._shutdown.is_set():
            pubsub = self.redis.pubsub()
            try:
                pubsub.subscribe(channel)
                backoff = 1.0
                while not self._shutdown.is_set():
                    message = pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if message is None:
                        continue
                    try:
                        payload = json.loads(message["data"])
                        if payload.get("origin_id") != self._instance_id and isinstance(payload.get("prompt_id"), str):
                            self._wake_local(payload["prompt_id"])
                    except (TypeError, ValueError, AttributeError):
                        logger.warning("ignore malformed agent prompt wake payload")
            except Exception:
                if not self._shutdown.is_set():
                    logger.warning("agent prompt Redis subscriber disconnected", exc_info=True)
                    self._shutdown.wait(backoff)
                    backoff = min(backoff * 2, 30.0)
            finally:
                try:
                    pubsub.close()
                except Exception:
                    pass

    def _wake_local(self, prompt_id: str) -> bool:
        with self._mu:
            waiter = self._waiters.get(prompt_id)
        if waiter is None:
            return False
        waiter.set()
        return True

    def _drop_snapshot(self, message_id: str, prompt_id: str) -> None:
        if self.suspensions is not None:
            try:
                self.suspensions.delete(message_id, prompt_id)
            except Exception:
                logger.warning("drop run state for message %s", message_id, exc_info=True)

    def _reap_pending(self, row: AgentPrompt) -> bool:
        # A full sweep reaper with run-completion hooks is ported separately;
        # this path only transfers an orphaned suspendable wait for Resolve.
        now = _now()
        expiry = now + timedelta(seconds=self.suspend_expiry) if self.suspend_expiry > 0 else None
        return self.store.transition(row.id, AgentPromptTransition(
            from_statuses=[PROMPT_PENDING], to_status=PROMPT_SUSPENDED,
            expires_at=expiry, owner="", expected_owner=row.owner_instance,
            lease_before=now,
        ))

    def _reap_pending_row(
        self, row: AgentPrompt, now: datetime, hooks: PromptRunHooks,
    ) -> bool:
        try:
            state = self._run_state(row)
        except Exception:
            logger.warning("read run state of stale prompt %s; defer", row.id, exc_info=True)
            return False
        if state is None:
            changed = self.store.transition(row.id, AgentPromptTransition(
                from_statuses=[PROMPT_PENDING], to_status=PROMPT_EXPIRED,
                close_reason=REASON_OWNER_STOPPED,
                expected_owner=row.owner_instance, lease_before=now,
            ))
            if changed:
                row.status, row.close_reason = PROMPT_EXPIRED, REASON_OWNER_STOPPED
            return changed

        expiry = now + timedelta(seconds=self.suspend_expiry) if self.suspend_expiry > 0 else None
        changed = self.store.transition(row.id, AgentPromptTransition(
            from_statuses=[PROMPT_PENDING], to_status=PROMPT_SUSPENDED,
            expires_at=expiry, owner="", expected_owner=row.owner_instance,
            lease_before=now,
        ))
        if not changed:
            return False
        row.status, row.expires_at, row.owner_instance = PROMPT_SUSPENDED, expiry, ""
        if hooks.suspended is not None:
            try:
                hooks.suspended(row, state)
            except Exception:
                logger.warning("finish suspended run for message %s", row.assistant_message_id, exc_info=True)
        return True

    def _run_state(self, row: AgentPrompt) -> AgentRunSuspension | None:
        if not row.suspendable or not row.assistant_message_id or self.suspensions is None:
            return None
        state = self.suspensions.get(row.assistant_message_id)
        if state is None or state.prompt_id != row.id:
            return None
        return state

    def _close_run(
        self,
        row: AgentPrompt,
        state: AgentRunSuspension | None,
        from_statuses: list[str],
        to_status: str,
        reason: str,
        hooks: PromptRunHooks,
        *,
        stale_before: datetime | None = None,
    ) -> bool:
        transition = AgentPromptTransition(
            from_statuses=from_statuses, to_status=to_status, close_reason=reason,
        )
        if stale_before is not None:
            transition.expected_owner = row.owner_instance
            transition.lease_before = stale_before
        if not self.store.transition(row.id, transition):
            return False
        row.status, row.close_reason = to_status, reason
        if state is None:
            return True
        if hooks.closed is not None:
            try:
                hooks.closed(row, state, reason)
            except Exception:
                logger.warning("close run for message %s", row.assistant_message_id, exc_info=True)
        self._drop_snapshot(row.assistant_message_id, row.id)
        return True


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _pubsub_channel() -> str:
    base = "weknora:agent_prompt:wake"
    namespace = os.getenv("WEKNORA_REDIS_NAMESPACE", "").strip()
    return f"{base}:{namespace}" if namespace else base
