"""Turn-level ReAct orchestration built on the streamed round runner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from threading import Event

from rag_agentic.agent.round_runner import (
    AgentRoundRunner,
    AgentStreamEvent,
    RoundAction,
    RoundOutcome,
    StreamEventSinkError,
)
from rag_agentic.agent.empty_response_retry import EMPTY_RESPONSE_RETRY_NOTICE
from rag_agentic.agent.protocol_artifact import ProtocolArtifactError
from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.models.agent import AgentState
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


@dataclass
class AgentTurnResult:
    state: AgentState
    messages: list[Message]
    last_round: RoundOutcome | None = None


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
    ) -> AgentTurnResult:
        """Execute the turn and synthesize a text-only answer at the cap."""
        turn_state = state if state is not None else AgentState()
        conversation = list(messages)
        last_round = None
        pending_runtime_notice = ""

        while self.max_iterations < 0 or turn_state.current_round < self.max_iterations:
            if cancellation_event is not None and cancellation_event.is_set():
                return AgentTurnResult(turn_state, conversation, last_round)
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
                return AgentTurnResult(turn_state, conversation, last_round)
            conversation = last_round.messages
            if last_round.action is RoundAction.RETRY_EMPTY:
                pending_runtime_notice = (
                    last_round.runtime_notice or EMPTY_RESPONSE_RETRY_NOTICE
                )
                continue
            if last_round.action is RoundAction.CANCELLED:
                return AgentTurnResult(turn_state, conversation, last_round)
            if last_round.action is RoundAction.FINISH:
                return AgentTurnResult(turn_state, conversation, last_round)

        if cancellation_event is not None and cancellation_event.is_set():
            return AgentTurnResult(turn_state, conversation, last_round)
        self._synthesize_final(
            conversation,
            turn_state,
            options=options,
            on_event=on_event,
            cancellation_event=cancellation_event,
        )
        return AgentTurnResult(turn_state, conversation, last_round)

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
