"""Turn-level ReAct orchestration built on the streamed round runner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import logging
from threading import Event
from uuid import uuid4

from rag_agentic.agent.background import BackgroundRun, background_notices_content
from rag_agentic.agent.round_runner import (
    AgentRoundRunner,
    AgentStreamEvent,
    RoundAction,
    RoundOutcome,
    StreamEventSinkError,
)
from rag_agentic.agent.empty_response_retry import EMPTY_RESPONSE_RETRY_NOTICE
from rag_agentic.agent.protocol_artifact import ProtocolArtifactError
from rag_agentic.agent.steer import SteerSink, sanitize_steer_content, steer_message_content
from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.models.agent import AgentState, AgentStep, BackgroundInjection
from rag_agentic.models.api import Message, Options


FINAL_SYNTHESIS_NOTICE = (
    '<runtime_event>{"source":"runtime","type":"final_synthesis","message":"Tool '
    "execution has ended for this run. Respond to the current task, including the "
    "latest user corrections and source restrictions in the conversation. Base "
    "claims on the evidence actually obtained; distinguish completed work from "
    "remaining work and explain any missing evidence. Use the user's requested "
    "language and format. Do not claim that an unperformed action "
    'succeeded."}</runtime_event>'
)
MAX_ITERATIONS_FALLBACK = "Sorry, I was unable to generate a complete answer."
DEFAULT_COMPLETION_BUDGET = 4096
MAX_STEER_OVERRUNS = 1
logger = logging.getLogger(__name__)


@dataclass
class AgentTurnResult:
    state: AgentState
    messages: list[Message]
    last_round: RoundOutcome | None = None
    completion_steps: list[AgentStep] = field(default_factory=list)


class AgentLoop:
    """Drive ReAct rounds until a final answer, cancellation, or round budget.

    ``max_iterations`` follows the Go config convention: negative means no
    round cap, zero synthesizes from the supplied conversation immediately,
    and a positive value caps the number of tool-bearing/continuation rounds.
    Each retry of an empty response stays within its current round budget.
    """

    def __init__(self, runner: AgentRoundRunner, *, max_iterations: int = 10) -> None:
        self.runner = runner
        self.max_iterations = max_iterations

    def run_turn(
        self,
        messages: Sequence[Message],
        *,
        state: AgentState | None = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
        session_id: str = "",
        message_id: str = "",
    ) -> AgentTurnResult:
        """Execute the turn and synthesize a text-only answer at the cap."""
        turn_state = state if state is not None else AgentState()
        conversation = list(messages)
        last_round = None
        pending_runtime_notice = ""
        allow_steer_overrun = False
        steer_overruns = 0
        before_model_request: Callable[[list[Message]], None] | None = None
        if steer_sink is not None or background_run is not None:
            def drain_before_model_request(transcript: list[Message]) -> None:
                if steer_sink is not None:
                    self._drain_steer_messages(
                        steer_sink,
                        turn_state,
                        transcript,
                        session_id=session_id,
                        message_id=message_id,
                        on_event=on_event,
                        cancellation_event=cancellation_event,
                    )
                if background_run is not None:
                    self._inject_background(
                        background_run,
                        turn_state,
                        transcript,
                        before_final=False,
                        cancellation_event=cancellation_event,
                    )

            before_model_request = drain_before_model_request

        while (
            self.max_iterations < 0
            or turn_state.current_round < self.max_iterations
            or allow_steer_overrun
        ):
            allow_steer_overrun = False
            if cancellation_event is not None and cancellation_event.is_set():
                return self._turn_result(turn_state, conversation, last_round, background_run)
            round_options = options
            if pending_runtime_notice:
                base_notice = options.runtime_notice if options is not None else ""
                combined_notice = "\n".join(
                    part for part in (base_notice, pending_runtime_notice) if part
                )
                round_options = (
                    replace(options, runtime_notice=combined_notice)
                    if options is not None
                    else Options(runtime_notice=combined_notice)
                )
                pending_runtime_notice = ""
            try:
                last_round = self.runner.run_round(
                    conversation,
                    turn_state,
                    options=round_options,
                    on_event=on_event,
                    cancellation_event=cancellation_event,
                    before_model_request=before_model_request,
                    background_run=background_run,
                )
            except Exception as exc:
                if (
                    not _has_tool_results(turn_state)
                    or isinstance(exc, (ProtocolArtifactError, StreamEventSinkError))
                    or cancellation_event is not None and cancellation_event.is_set()
                ):
                    raise
                try:
                    self._synthesize_final(
                        conversation,
                        turn_state,
                        options=options,
                        on_event=on_event,
                        cancellation_event=cancellation_event,
                    )
                except Exception as synthesis_error:
                    raise RuntimeError(
                        f"LLM call failed: {exc} (synthesis also failed: {synthesis_error})"
                    ) from exc
                return self._turn_result(turn_state, conversation, last_round, background_run)
            conversation = last_round.messages
            if last_round.action is RoundAction.RETRY_EMPTY:
                pending_runtime_notice = (
                    last_round.runtime_notice or EMPTY_RESPONSE_RETRY_NOTICE
                )
                continue
            if last_round.action is RoundAction.CANCELLED:
                return self._turn_result(turn_state, conversation, last_round, background_run)
            if last_round.action is RoundAction.SUSPENDED:
                return self._turn_result(turn_state, conversation, last_round, background_run)
            if last_round.action is RoundAction.FINISH:
                if (
                    (steer_sink is not None or background_run is not None)
                    and last_round.guard_reason == ""
                    and not last_round.verdict.empty_content
                    and last_round.response.finish_reason != "content_filter"
                ):
                    next_round = turn_state.current_round + 1
                    can_continue = (
                        self._within_iteration_budget(next_round)
                        or steer_overruns < MAX_STEER_OVERRUNS
                    )
                    if can_continue:
                        conversation.append(
                            Message(
                                role="assistant",
                                content=last_round.verdict.final_answer,
                                reasoning_content=last_round.response.reasoning_content,
                                reasoning_signature=last_round.response.reasoning_signature,
                                reasoning_metadata=last_round.response.reasoning_metadata,
                            )
                        )
                        injected = 0
                        if steer_sink is not None:
                            injected += self._drain_steer_messages(
                                steer_sink,
                                turn_state,
                                conversation,
                                session_id=session_id,
                                message_id=message_id,
                                on_event=on_event,
                                cancellation_event=cancellation_event,
                            )
                        if background_run is not None:
                            injected += self._inject_background(
                                background_run,
                                turn_state,
                                conversation,
                                before_final=True,
                                cancellation_event=cancellation_event,
                            )
                        if injected:
                            last_round.step.intermediate_answer = True
                            turn_state.is_complete = False
                            turn_state.final_answer = ""
                            turn_state.current_round += 1
                            if not self._within_iteration_budget(next_round):
                                steer_overruns += 1
                                allow_steer_overrun = True
                            continue
                return self._turn_result(turn_state, conversation, last_round, background_run)

        if cancellation_event is not None and cancellation_event.is_set():
            return self._turn_result(turn_state, conversation, last_round, background_run)
        self._synthesize_final(
            conversation,
            turn_state,
            options=options,
            on_event=on_event,
            cancellation_event=cancellation_event,
        )
        return self._turn_result(turn_state, conversation, last_round, background_run)

    @staticmethod
    def _turn_result(
        state: AgentState,
        messages: list[Message],
        last_round: RoundOutcome | None,
        background_run: BackgroundRun | None,
    ) -> AgentTurnResult:
        """Build the completion view, including any undelivered boundary data."""
        steps = list(state.round_steps)
        if state.suspended_step is not None:
            steps.append(state.suspended_step)
        seen_ids = list(background_run.take_seen() or []) if background_run is not None else []
        if state.pending_steer_messages or state.pending_background or seen_ids:
            steps.append(
                AgentStep(
                    iteration=state.current_round,
                    timestamp=datetime.now(timezone.utc),
                    user_messages_before=list(state.pending_steer_messages),
                    background_injections=[
                        BackgroundInjection(content=item.content, ack_ids=list(item.ack_ids))
                        for item in state.pending_background
                    ],
                    background_seen_ids=seen_ids,
                )
            )
        return AgentTurnResult(state, messages, last_round, completion_steps=steps)

    def _within_iteration_budget(self, round_number: int) -> bool:
        return self.max_iterations < 0 or round_number < self.max_iterations

    @staticmethod
    def _drain_steer_messages(
        sink: SteerSink,
        state: AgentState,
        messages: list[Message],
        *,
        session_id: str,
        message_id: str,
        on_event: Callable[[AgentStreamEvent], None] | None,
        cancellation_event: Event | None,
    ) -> int:
        """Persist queued user guidance before adding it to the model transcript."""
        try:
            events, _ = sink.poll_steer(
                session_id,
                message_id,
                0,
                cancellation_event=cancellation_event,
            )
        except Exception as exc:
            logger.warning("steer poll failed at round %d: %s", state.current_round + 1, exc)
            return 0
        if not events:
            return 0

        injected = 0
        for event in events:
            raw_content = event.get("content", "")
            content = sanitize_steer_content(raw_content if isinstance(raw_content, str) else "")
            if not content:
                continue
            steer_id = str(event.get("id", ""))
            try:
                user_message_id = sink.persist_steer_message(
                    session_id,
                    message_id,
                    steer_id,
                    content,
                    event.get("mentioned_items"),
                    str(event.get("channel", "")),
                    cancellation_event=cancellation_event,
                )
            except Exception as exc:
                logger.warning("steer persistence failed for %s: %s", steer_id, exc)
                break
            if not user_message_id:
                logger.warning("steer persistence failed for %s; leaving it pending", steer_id)
                break

            messages.append(Message(role="user", content=steer_message_content(content)))
            state.pending_steer_messages.append(user_message_id)
            injected += 1
            if on_event is not None:
                try:
                    on_event(
                        AgentStreamEvent(
                            kind="user_message_injected",
                            iteration=state.current_round,
                            event_id="injected-" + uuid4().hex,
                            data={
                                "steer_id": steer_id,
                                "message_id": message_id,
                                "user_message_id": user_message_id,
                                "content": content,
                            },
                        )
                    )
                except Exception:
                    # Go ignores event-bus failures after persistence succeeds.
                    pass
        return injected

    @staticmethod
    def _inject_background(
        run: BackgroundRun,
        state: AgentState,
        messages: list[Message],
        *,
        before_final: bool,
        cancellation_event: Event | None,
    ) -> int:
        """Append a run-scoped notice and retain its ack IDs for step replay."""
        try:
            delivery = (
                run.before_final(cancellation_event=cancellation_event)
                if before_final
                else run.round_start(cancellation_event=cancellation_event)
            )
        except Exception as exc:
            logger.warning(
                "background notices unavailable at round %d: %s",
                state.current_round + 1,
                exc,
            )
            return 0
        if not delivery.text.strip():
            return 0

        content = background_notices_content(delivery.text)
        messages.append(Message(role="user", content=content))
        state.pending_background.append(
            BackgroundInjection(content=content, ack_ids=list(delivery.ack_ids))
        )
        return 1

    def _synthesize_final(
        self,
        messages: list[Message],
        state: AgentState,
        *,
        options: Options | None,
        on_event: Callable[[AgentStreamEvent], None] | None,
        cancellation_event: Event | None,
    ) -> None:
        """Ask for a tool-free final answer after the ReAct round budget ends."""
        final_options = replace(
            options or Options(),
            runtime_notice=FINAL_SYNTHESIS_NOTICE,
            tools=[],
            tool_choice="none",
            thinking=False,
        )
        controller = self.runner.context_controller
        requested_budget = None
        try:
            if controller is not None:
                requested_budget = (
                    final_options.completion_budget()
                    or controller.completion_budget
                    or DEFAULT_COMPLETION_BUDGET
                )
                prepared, completion_budget = controller.prepare_final_answer(
                    messages,
                    FINAL_SYNTHESIS_NOTICE,
                    completion_budget=requested_budget,
                    cancellation_event=cancellation_event,
                )
                messages[:] = prepared
                final_options.max_completion_tokens = completion_budget
            response = self.runner.collect_response(
                messages,
                final_options,
                iteration=state.current_round,
                on_event=on_event,
                cancellation_event=cancellation_event,
                recover_protocol_artifact=False,
                independent_overflow_recovery=controller is not None,
                final_answer_completion_budget=requested_budget,
            )
            if response.usage.total_tokens > 0:
                state.turn_usage.accumulate(response.usage)
            answer = strip_think_blocks(response.content)
            if not answer:
                raise RuntimeError("final answer synthesis returned no visible content")
            state.final_answer = answer
            state.is_complete = True
        except Exception as exc:
            state.final_answer = MAX_ITERATIONS_FALLBACK
            state.is_complete = True
            raise RuntimeError("failed to synthesize final answer after max iterations") from exc


def _has_tool_results(state: AgentState) -> bool:
    return any(step.tool_calls for step in state.round_steps)
