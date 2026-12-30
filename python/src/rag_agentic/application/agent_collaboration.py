"""Bind one agent turn to its durable parent collaboration lifecycle."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from threading import Event, Thread
from time import monotonic
from typing import Any, Protocol

from rag_agentic.agent.background import (
    BackgroundRun,
    NoticeInbox,
    SessionRef,
    acknowledge_persisted_notices,
)
from rag_agentic.agent.collaboration_runtime import (
    CollaborationChildBinding,
    CollaborationParentBinding,
    CollaborationTaskRuntime,
    CollaborationWork,
)
from rag_agentic.agent.mcp_catalog import MCPDirectoryTool, MCPRequestScope
from rag_agentic.agent.engine import AgentLoop, AgentTurnResult
from rag_agentic.agent.round_runner import AgentStreamEvent, RoundAction, ToolCallContext
from rag_agentic.agent.prompt_broker import PromptDelegation, prompt_delegation
from rag_agentic.agent.prompt_broker import PromptStore, SuspensionStore
from rag_agentic.agent.steer import SteerSink
from rag_agentic.models.agent import AgentState, ToolResult
from rag_agentic.models.agent_collaboration import (
    CollaborationPromptState,
    CollaborationResult,
    CollaborationScope,
    DelegatedTranscript,
)
from rag_agentic.models.api import Message, Options
from rag_agentic.models.agent_prompt import (
    PROMPT_ANSWERED,
    PROMPT_CANCELED,
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    PROMPT_DONE,
    PROMPT_EXECUTING,
    PROMPT_KIND_TOOL_APPROVAL,
    AgentPrompt,
    AgentPromptTransition,
    AgentRunSuspension,
)

_logger = logging.getLogger(__name__)
AfterTurnPersisted = Callable[[CollaborationWork, DelegatedTranscript, AgentTurnResult | None], None]


def _json_number(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _same_json_value(left: Any, right: Any) -> bool:
    left_number, right_number = _json_number(left), _json_number(right)
    if left_number is not None or right_number is not None:
        return left_number is not None and right_number is not None and left_number == right_number
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _same_json_value(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_json_value(a, b) for a, b in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


class DelegatedMCPCallGuard:
    """Fence a parent's duplicate while a child owns the matching MCP approval."""

    def __init__(self, runtime: CollaborationTaskRuntime, prompts: PromptStore) -> None:
        self.runtime = runtime
        self.prompts = prompts

    def check(
        self,
        scope: MCPRequestScope,
        target: MCPDirectoryTool,
        arguments: Mapping[str, Any],
        context: ToolCallContext,
    ) -> ToolResult | None:
        binding = context.collaboration
        if not isinstance(binding, CollaborationParentBinding):
            return None
        parent_scope = binding.scope
        if (
            scope.tenant_id != parent_scope.tenant_id
            or scope.principal != parent_scope.user_id
            or context.session_id != parent_scope.session_id
        ):
            return None
        binding.check()
        group = self.runtime.store.read(parent_scope)
        parent_message_id = group.parent_message_id or group.scope.id
        if context.message_id != parent_message_id:
            return None

        for member in group.members or []:
            if not member.runs:
                continue
            run = member.runs[-1]
            if (
                run.cancel_requested
                or not run.prompt_id
                or run.state not in {"queued", "running", "waiting"}
            ):
                continue
            prompt = self.prompts.get(run.prompt_id)
            if not self._matches(prompt, parent_scope, member.session_id, run, target, arguments):
                continue

            latest = self.runtime.store.read(parent_scope)
            now = self.runtime._clock()
            if latest.status != "active":
                raise RuntimeError("collaboration is closed")
            if (
                latest.parent_owner != binding.owner
                or latest.parent_message_id != group.parent_message_id
                or now > latest.parent_lease
            ):
                raise RuntimeError("collaboration changed; refresh its state")
            still_active = any(
                candidate.id == member.id
                and bool(candidate.runs)
                and candidate.runs[-1].id == run.id
                and candidate.runs[-1].prompt_id == prompt.id
                and not candidate.runs[-1].cancel_requested
                and candidate.runs[-1].state in {"queued", "running", "waiting"}
                for candidate in (latest.members or [])
            )
            if not still_active:
                continue
            prompt = self.prompts.get(run.prompt_id)
            if not self._matches(prompt, parent_scope, member.session_id, run, target, arguments):
                continue
            return ToolResult(
                success=False,
                error="A child task is already handling this call; wait for its result.",
                data={
                    "code": "delegated_call_in_progress",
                    "task_name": member.name,
                    "run_id": run.id,
                    "status": run.state,
                },
            )
        return None

    @staticmethod
    def _matches(prompt, scope, child_session_id, run, target, arguments) -> bool:
        if (
            prompt is None
            or prompt.kind != PROMPT_KIND_TOOL_APPROVAL
            or prompt.tenant_id != scope.tenant_id
            or prompt.user_id != scope.user_id
            or prompt.session_id != child_session_id
            or prompt.assistant_message_id != run.message_id
        ):
            return False
        request = prompt.request if isinstance(prompt.request, Mapping) else {}
        if (
            request.get("service_id") != target.service.id
            or request.get("mcp_tool_name") != target.definition.name
        ):
            return False
        response = prompt.response if isinstance(prompt.response, Mapping) else {}
        if prompt.status not in {
            PROMPT_PENDING, PROMPT_SUSPENDED, PROMPT_ANSWERED, PROMPT_EXECUTING,
        } and not (prompt.status == PROMPT_DONE and response.get("approved") is True):
            return False
        effective_args = request.get("args")
        modified = response.get("modified_args")
        if response.get("approved") is True and modified:
            effective_args = modified
        return _same_json_value(arguments, effective_args)


class _AgentTurnRunner(Protocol):
    def run_turn(self, messages: Sequence[Message], **kwargs: Any) -> AgentTurnResult: ...


class DelegatedTranscriptStore(Protocol):
    """Host-owned persistence boundary for delegated chat sessions.

    ``begin_turn`` creates a user message and an empty assistant message in the
    member's delegated session. ``resume_turn`` loads those existing messages
    using the run's persisted IDs. ``finish_turn`` updates the assistant row
    with answer, steps, references and usage, marks it complete unless the
    engine suspended on a durable prompt, and returns its live artifacts. The
    host remains responsible for session authorization and mapping these
    operations to its own repositories.
    """

    def begin_turn(self, work: CollaborationWork) -> DelegatedTranscript: ...

    def resume_turn(self, work: CollaborationWork) -> DelegatedTranscript: ...

    def finish_turn(
        self,
        work: CollaborationWork,
        transcript: DelegatedTranscript,
        turn: AgentTurnResult | None,
        *,
        suspended: bool,
        error: str = "",
        duration_ms: int = 0,
    ) -> Sequence[Mapping[str, Any]]: ...


class AgentCollaborationExecutor:
    """Own parent lease, cancellation propagation, and cleanup for one turn.

    The caller supplies the already configured agent loop and a JSON-safe
    request snapshot. User/session authorization and HTTP event delivery stay
    with the hosting application; no request credentials are persisted here.
    """

    def __init__(
        self,
        runtime: CollaborationTaskRuntime,
        *,
        resolve_agent: Callable[[str], str] | None = None,
        transcripts: DelegatedTranscriptStore | None = None,
        background_inbox: NoticeInbox | None = None,
        after_turn_persisted: AfterTurnPersisted | None = None,
    ) -> None:
        self.runtime = runtime
        self.resolve_agent = resolve_agent
        self.transcripts = transcripts
        self.background_inbox = background_inbox
        self.after_turn_persisted = after_turn_persisted

    def reconcile_child_prompts(
        self,
        scope: CollaborationScope,
        prompts: PromptStore,
        suspensions: SuspensionStore | None = None,
    ) -> None:
        """Reconcile durable child runs against prompt-store state after restarts.

        Wire this method as ``CollaborationTaskRuntime.reconcile`` with the
        application's prompt store. Prompt reads happen outside collaboration
        transactions; each observed transition is then committed by the runtime.
        """
        group = self.runtime.store.read(scope)
        for member in group.members or []:
            if not member.runs:
                continue
            run = member.runs[-1]
            if not run.prompt_id:
                continue
            prompt = prompts.get(run.prompt_id)
            if prompt is None:
                if group.status != "active" or run.cancel_requested:
                    if suspensions is not None:
                        suspensions.delete(run.message_id, run.prompt_id)
                    work = CollaborationWork(scope, member, run)
                    self.runtime.clear_cancelled_prompt(work)
                continue
            if (
                prompt.tenant_id != scope.tenant_id
                or prompt.user_id != scope.user_id
                or prompt.session_id != member.session_id
                or prompt.assistant_message_id != run.message_id
            ):
                raise ValueError("child prompt is outside the delegated run scope")
            if group.status != "active" or run.cancel_requested:
                prompts.transition(prompt.id, AgentPromptTransition(
                    from_statuses=[PROMPT_PENDING, PROMPT_SUSPENDED, PROMPT_ANSWERED],
                    to_status=PROMPT_CANCELED,
                    close_reason="delegated task canceled",
                ))
                if suspensions is not None:
                    suspensions.delete(prompt.assistant_message_id, prompt.id)
                self.runtime.clear_cancelled_prompt(CollaborationWork(scope, member, run))
                continue
            request = prompt.request if isinstance(prompt.request, Mapping) else {}
            response = prompt.response if isinstance(prompt.response, Mapping) else {}
            decision = response.get("decision", "")
            if not decision and isinstance(response.get("approved"), bool):
                decision = "approved" if response["approved"] else "rejected"
            state = CollaborationPromptState(
                id=prompt.id,
                kind=prompt.kind,
                status=prompt.status,
                tool_call_id=prompt.tool_call_id,
                service=str(request.get("service_name", request.get("service", ""))),
                tool=str(request.get("mcp_tool_name", request.get("tool", ""))),
                decision=str(decision) if not prompt.is_open() else "",
            )
            work = CollaborationWork(scope, member, run)
            self.runtime.reconcile_prompt(work, state)

    def run_parent_turn(
        self,
        engine: _AgentTurnRunner | AgentLoop,
        scope: CollaborationScope,
        messages: Sequence[Message],
        *,
        request_snapshot: Any,
        state: AgentState | None = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
    ) -> AgentTurnResult:
        """Run a parent turn while renewing and then settling its ownership lease."""
        # Snapshot serialization must fail before we claim durable execution.
        if not isinstance(request_snapshot, Mapping):
            raise TypeError("request_snapshot must be a JSON object")
        json.dumps(dict(request_snapshot), ensure_ascii=False, separators=(",", ":"))
        binding = self.runtime.acquire_parent(scope)
        lease_cancelled, stop_heartbeat = binding.start()
        turn_cancelled = Event()
        if cancellation_event is not None and cancellation_event.is_set():
            turn_cancelled.set()
        monitor_stop = Event()

        def monitor_cancellation() -> None:
            while not monitor_stop.wait(0.05):
                if lease_cancelled.is_set() or (
                    cancellation_event is not None and cancellation_event.is_set()
                ):
                    turn_cancelled.set()
                    return

        monitor = Thread(
            target=monitor_cancellation,
            name=f"agent-parent-cancel-{scope.id[:8]}",
            daemon=True,
        )
        monitor.start()
        try:
            result = engine.run_turn(
                messages,
                state=state,
                options=options,
                on_event=on_event,
                cancellation_event=turn_cancelled,
                steer_sink=steer_sink,
                background_run=background_run,
                collaboration=binding,
                collaboration_resolver=self.resolve_agent,
                suspend_request=request_snapshot,
                session_id=scope.session_id,
                message_id=scope.id,
            )
        except BaseException:
            binding.end()
            raise
        else:
            suspended = result.last_round is not None and result.last_round.action is RoundAction.SUSPENDED
            binding.end(suspended=suspended)
            return result
        finally:
            monitor_stop.set()
            monitor.join()
            stop_heartbeat()

    def run_child_turn(
        self,
        engine: _AgentTurnRunner | AgentLoop,
        work: CollaborationWork,
        messages: Sequence[Message],
        *,
        request_snapshot: Any = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
    ) -> CollaborationResult:
        """Run one lease-fenced child turn through the regular agent engine.

        Session/configuration authorization and prompt persistence belong to the
        hosting application. If the engine suspends, that integration must first
        persist a prompt through ``runtime.await_prompt``; an untracked suspension
        is rejected so the scheduler cannot mark it as resumable.
        """
        if not isinstance(request_snapshot, Mapping):
            raise TypeError("request_snapshot must be a JSON object")
        json.dumps(dict(request_snapshot), ensure_ascii=False, separators=(",", ":"))
        binding = CollaborationChildBinding(self.runtime, work)
        binding.check()
        transcript = self._begin_child_transcript(work)
        started_at = monotonic()
        def register_prompt(prompt) -> None:
            if (
                prompt.tenant_id != work.scope.tenant_id
                or prompt.session_id != work.member.session_id
                or prompt.assistant_message_id != self._message_id(work)
            ):
                raise ValueError("child prompt is outside the delegated run scope")
            binding.check()
            self.runtime.await_prompt(work, CollaborationPromptState(
                id=prompt.id,
                kind=prompt.kind,
                status=prompt.status,
                tool_call_id=prompt.tool_call_id,
                decision=str((prompt.response or {}).get("decision", ""))
                if isinstance(prompt.response, Mapping) else "",
            ))

        try:
            with prompt_delegation(PromptDelegation(register=register_prompt, check=binding.check)):
                turn = engine.run_turn(
                    messages,
                    options=options,
                    on_event=on_event,
                    cancellation_event=cancellation_event,
                    collaboration=binding,
                    suspend_request=request_snapshot,
                    session_id=work.member.session_id,
                    message_id=self._message_id(work),
                )
        except BaseException as exc:
            self._finish_child_transcript(binding, transcript, None, suspended=False, error=str(exc))
            raise
        duration_ms = max(0, round((monotonic() - started_at) * 1000))
        suspended = turn.last_round is not None and turn.last_round.action is RoundAction.SUSPENDED
        if suspended:
            group = self.runtime.store.read(work.scope)
            member = next((item for item in group.members or [] if item.id == work.member.id), None)
            current = member.runs[-1] if member is not None and member.runs else None
            if (
                current is None or current.id != work.run.id or current.owner != work.run.owner
                or current.state != "running" or not current.prompt_id
            ):
                raise RuntimeError("child turn suspended without a durable prompt")

        artifacts = self._finish_child_transcript(
            binding, transcript, turn, suspended=suspended, duration_ms=duration_ms
        )
        return self._child_result(turn, work, binding, suspended, artifacts=artifacts)

    def resume_child_turn(
        self,
        engine: AgentLoop,
        work: CollaborationWork,
        messages: Sequence[Message],
        *,
        prompt: AgentPrompt,
        suspension: AgentRunSuspension,
        answered_result: ToolResult,
        resume_blocked_tool: Callable[[Any, ToolResult], ToolResult] | None = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
    ) -> CollaborationResult:
        """Resume a child only from its matching answered prompt and snapshot."""
        if (
            prompt.status != PROMPT_ANSWERED
            or prompt.id != work.run.prompt_id
            or prompt.tenant_id != work.scope.tenant_id
            or prompt.user_id != work.scope.user_id
            or prompt.session_id != work.member.session_id
            or prompt.assistant_message_id != work.run.message_id
            or prompt.tool_call_id == ""
        ):
            raise ValueError("child approval is no longer resumable")
        if (
            suspension.assistant_message_id != work.run.message_id
            or suspension.tenant_id != work.scope.tenant_id
            or suspension.session_id != work.member.session_id
            or suspension.prompt_id != prompt.id
            or suspension.snapshot is None
        ):
            raise ValueError("child approval snapshot is missing or outside the delegated run")
        binding = CollaborationChildBinding(self.runtime, work)
        binding.check()
        transcript = self._resume_child_transcript(work)
        started_at = monotonic()
        try:
            with prompt_delegation(PromptDelegation(check=binding.check)):
                turn = engine.resume_turn(
                    suspension.snapshot,
                    messages,
                    answered_call_id=prompt.tool_call_id,
                    answered_result=answered_result,
                    resume_blocked_tool=resume_blocked_tool,
                    options=options,
                    on_event=on_event,
                    cancellation_event=cancellation_event,
                    collaboration=binding,
                    session_id=work.member.session_id,
                    message_id=self._message_id(work),
                )
        except BaseException as exc:
            self._finish_child_transcript(binding, transcript, None, suspended=False, error=str(exc))
            raise
        suspended = turn.last_round is not None and turn.last_round.action is RoundAction.SUSPENDED
        if suspended:
            group = self.runtime.store.read(work.scope)
            member = next((item for item in group.members or [] if item.id == work.member.id), None)
            current = member.runs[-1] if member is not None and member.runs else None
            if (
                current is None or current.id != work.run.id or current.owner != work.run.owner
                or current.state != "running" or not current.prompt_id
            ):
                raise RuntimeError("resumed child turn suspended without a durable prompt")
        duration_ms = max(0, round((monotonic() - started_at) * 1000))
        artifacts = self._finish_child_transcript(
            binding, transcript, turn, suspended=suspended, duration_ms=duration_ms
        )
        return self._child_result(turn, work, binding, suspended, artifacts=artifacts)

    def _begin_child_transcript(self, work: CollaborationWork) -> DelegatedTranscript | None:
        if self.transcripts is None:
            return None
        if work.run.message_id or work.run.user_message_id:
            raise ValueError("new child turn already has transcript message IDs")
        transcript = self.transcripts.begin_turn(work)
        self._validate_transcript(work, transcript)
        self.runtime.set_run_messages(work, transcript.user_message_id, transcript.assistant_message_id)
        # The worker's copy predates SetRunMessages; keep result and prompt
        # checks aligned with the IDs now persisted in the leased run.
        work.run.user_message_id = transcript.user_message_id
        work.run.message_id = transcript.assistant_message_id
        return transcript

    def _resume_child_transcript(self, work: CollaborationWork) -> DelegatedTranscript | None:
        if self.transcripts is None:
            return None
        if not work.run.message_id or not work.run.user_message_id:
            raise ValueError("resumed child run has no persisted transcript IDs")
        transcript = self.transcripts.resume_turn(work)
        self._validate_transcript(work, transcript)
        if (
            transcript.assistant_message_id != work.run.message_id
            or transcript.user_message_id != work.run.user_message_id
        ):
            raise ValueError("child transcript IDs do not match the delegated run")
        return transcript

    @staticmethod
    def _validate_transcript(work: CollaborationWork, transcript: DelegatedTranscript) -> None:
        if (
            transcript.session_id != work.member.session_id
            or not transcript.user_message_id
            or not transcript.assistant_message_id
            or transcript.user_message_id == transcript.assistant_message_id
        ):
            raise ValueError("child transcript is outside the delegated session")

    def _finish_child_transcript(
        self,
        binding: CollaborationChildBinding,
        transcript: DelegatedTranscript | None,
        turn: AgentTurnResult | None,
        *,
        suspended: bool,
        error: str = "",
        duration_ms: int = 0,
    ) -> list[Mapping[str, Any]]:
        if transcript is None or self.transcripts is None:
            return []
        # Match Go's ownership fence immediately before persisting the completed
        # transcript; a canceled or replaced worker must not overwrite it.
        binding.check()
        artifacts = self.transcripts.finish_turn(
            binding.work,
            transcript,
            turn,
            suspended=suspended,
            error=error,
            duration_ms=duration_ms,
        )
        if not suspended and turn is not None and self.background_inbox is not None:
            acknowledge_persisted_notices(
                self.background_inbox,
                SessionRef(binding.work.scope.tenant_id, transcript.session_id),
                turn.completion_steps,
                log=lambda message: _logger.warning("%s", message),
            )
        if not suspended and self.after_turn_persisted is not None:
            try:
                self.after_turn_persisted(binding.work, transcript, turn)
            except Exception:
                _logger.warning(
                    "post-persistence turn effects failed session_id=%s message_id=%s",
                    transcript.session_id,
                    transcript.assistant_message_id,
                    exc_info=True,
                )
        if not isinstance(artifacts, Sequence) or isinstance(artifacts, (str, bytes)):
            raise TypeError("transcript store must return a sequence of live artifacts")
        if any(not isinstance(artifact, Mapping) for artifact in artifacts):
            raise TypeError("transcript store artifacts must be objects")
        return [dict(artifact) for artifact in artifacts]

    @staticmethod
    def _message_id(work: CollaborationWork) -> str:
        return work.run.message_id

    @staticmethod
    def _child_result(
        turn,
        work: CollaborationWork,
        binding: CollaborationChildBinding,
        suspended: bool,
        *,
        artifacts: Sequence[Mapping[str, Any]] = (),
    ):
        state = turn.state
        steps = [*state.round_steps]
        if state.suspended_step is not None:
            steps.append(state.suspended_step)
        evidence: list[str] = []
        evidence_size = 0
        for step in steps:
            for call in step.tool_calls:
                success = call.result is not None and call.result.success
                line = f"tool {call.name}: success={str(success).lower()}\n"
                if evidence_size > 6000:
                    break
                evidence.append(line)
                evidence_size += len(line)
        references = 0
        for reference in state.knowledge_refs:
            if references >= 10:
                break
            title = getattr(reference, "knowledge_title", "")
            knowledge_id = getattr(reference, "knowledge_id", "")
            chunk_index = getattr(reference, "chunk_index", 0)
            if not isinstance(reference, dict):
                to_wire = getattr(reference, "to_wire", None)
                reference = to_wire() if callable(to_wire) else {}
            if isinstance(reference, dict):
                title = reference.get("knowledge_title", title)
                knowledge_id = reference.get("knowledge_id", knowledge_id)
                chunk_index = reference.get("chunk_index", chunk_index)
            evidence.append(f"reference: {title} (document {knowledge_id}, chunk {chunk_index})\n")
            references += 1

        return CollaborationResult(
            answer=state.final_answer,
            artifacts=[dict(artifact) for artifact in artifacts],
            truncated=bool(steps and steps[-1].truncated),
            evidence="".join(evidence),
            message_id=work.run.message_id,
            consumed_sequence=binding.seen or 0,
            suspended=suspended,
        )
