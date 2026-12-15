"""Parent-side admission and control operations for child-agent runs."""

from __future__ import annotations

import re
import uuid
from threading import Event

from rag_agentic.application.repository.agent_collaboration import (
    CollaborationClosed,
    CollaborationConflict,
    SQLAgentCollaborationStore,
)
from rag_agentic.models.agent_collaboration import CollaborationEvent, CollaborationGroup, CollaborationMember, CollaborationRun, CollaborationScope

_TASK_NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_MAX_TURN_CHILDREN = 16
_MAX_RUNS_PER_CHILD = 8
_MAX_MAIL_PER_CHILD = 64
_MAX_REQUESTS_PER_GROUP = 512
_MAX_INPUT_BYTES = 512 << 10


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
    """Implements idempotent parent commands over the durable collaboration store."""

    def __init__(self, store: SQLAgentCollaborationStore) -> None:
        self.store = store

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
