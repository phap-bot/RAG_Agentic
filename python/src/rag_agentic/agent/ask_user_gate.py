"""Interactive ask-user adapter over the durable agent prompt broker."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from rag_agentic.agent.prompt_broker import PromptBroker, PromptOutcome, PromptSpec, SuspendSpec
from rag_agentic.models.agent_prompt import (
    PROMPT_DONE,
    PROMPT_KIND_ASK_USER,
    AgentPrompt,
    PromptSuspension,
)
from rag_agentic.models.ask_user import AskUserPromptRequest, AskUserPromptResponse, validate_ask_user_response

logger = logging.getLogger(__name__)
AskUserEmitter = Callable[[dict[str, Any]], None]


@dataclass
class AskUserRequest:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str
    request_id: str
    tool_call_id: str
    question: AskUserPromptRequest
    emit: AskUserEmitter | None
    snapshot: Any = None
    snapshot_version: int = 0


@dataclass
class AskUserAnswer:
    prompt_id: str = ""
    answered: bool = False
    response: AskUserPromptResponse = field(default_factory=AskUserPromptResponse)
    reason: str = ""
    timed_out: bool = False
    canceled: bool = False
    suspended: PromptSuspension | None = None
    _owner_instance: str = ""
    _was_answered: bool = False


class AskUserGate:
    """Raise validated questions, restore answers and emit resolution events."""

    def __init__(self, broker: PromptBroker, *, timeout: float = 10 * 60, hot_wait: float = 30) -> None:
        if timeout <= 0 or hot_wait < 0:
            raise ValueError("ask-user timeout must be positive and hot wait non-negative")
        self.broker = broker
        self.timeout = timeout
        self.hot_wait = hot_wait
        self.broker.register_kind(PROMPT_KIND_ASK_USER, validate_ask_user_response)

    def ask_user(self, request: AskUserRequest) -> AskUserAnswer:
        if request.emit is None:
            raise ValueError("ask user requires an event emitter")
        request.question.validate()
        snapshot = _snapshot(request.snapshot)
        suspend = SuspendSpec(snapshot, request.snapshot_version) if snapshot is not None else None
        wait = self.hot_wait if suspend is not None else self.timeout
        prompt = AgentPrompt(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_id=request.session_id,
            assistant_message_id=request.assistant_message_id,
            request_id=request.request_id,
            kind=PROMPT_KIND_ASK_USER,
            tool_call_id=request.tool_call_id,
            request=request.question.to_wire(),
        )

        def emit(raised: AgentPrompt) -> None:
            wait_seconds = wait if raised.suspendable else self.timeout
            data = {
                "pending_id": raised.id,
                "kind": PROMPT_KIND_ASK_USER,
                "session_id": request.session_id,
                "assistant_message_id": request.assistant_message_id,
                "request": request.question.to_wire(),
                "timeout_seconds": max(int(wait_seconds), 1),
                "hot_wait_seconds": max(int(wait_seconds), 1),
                "suspendable": raised.suspendable,
                "requested_at_unix": int(datetime.now(timezone.utc).timestamp()),
                "tool_call_id": request.tool_call_id,
                "request_id": request.request_id,
            }
            request.emit(_event(
                raised.id + "-prompt-required", "agent_prompt_required", request.session_id,
                data, request.assistant_message_id, request.request_id,
            ))

        outcome = self.broker.await_prompt(PromptSpec(
            prompt=prompt,
            timeout=wait,
            timeout_reason="no answer in time",
            emit=emit,
            suspend=suspend,
            fallback_timeout=self.timeout,
        ))
        if outcome.suspended:
            if outcome.prompt is None:
                raise ValueError("suspended ask-user outcome is missing its prompt")
            return AskUserAnswer(
                prompt_id=outcome.prompt.id,
                suspended=PromptSuspension(
                    detached=outcome.detached,
                    prompt_id=outcome.prompt.id,
                    kind=PROMPT_KIND_ASK_USER,
                    expires_at=outcome.expires_at,
                ),
            )
        answer = _answer_from_outcome(outcome)
        self._consume_answer(answer, request.emit, request.session_id, request.assistant_message_id, request.request_id)
        return answer

    def resume_answer(self, prompt: AgentPrompt, emit: AskUserEmitter | None = None) -> AskUserAnswer:
        answer = _answer_from_outcome(PromptOutcome(prompt=prompt, answered=True))
        self._consume_answer(answer, emit, prompt.session_id, prompt.assistant_message_id, prompt.request_id)
        return answer

    def _consume_answer(
        self,
        answer: AskUserAnswer,
        emit: AskUserEmitter | None,
        session_id: str,
        assistant_message_id: str,
        request_id: str,
    ) -> None:
        consume_error = None
        try:
            consumed = self.broker.consume(answer.prompt_id, PROMPT_DONE, answer._owner_instance)
        except Exception as exc:
            logger.warning("could not confirm ask-user answer %s", answer.prompt_id, exc_info=True)
            consumed, consume_error = False, exc
        if not consumed and answer._was_answered:
            answer.answered = False
            answer.response = AskUserPromptResponse()
            answer.reason = "answer is no longer owned or was already consumed"
            if consume_error is None:
                answer.suspended = PromptSuspension(
                    prompt_id=answer.prompt_id, kind=PROMPT_KIND_ASK_USER, detached=True,
                )
                return
            answer.reason = "could not confirm the user answer"
        if emit is None:
            return
        response = answer.response.to_wire() if answer.answered else None
        emit(_event(
            answer.prompt_id + "-prompt-resolved", "agent_prompt_resolved", session_id,
            {
                "pending_id": answer.prompt_id,
                "kind": PROMPT_KIND_ASK_USER,
                "answered": answer.answered,
                "response": response,
                "reason": answer.reason,
                "timed_out": answer.timed_out,
                "canceled": answer.canceled,
            },
            assistant_message_id,
            request_id,
        ))


def _answer_from_outcome(outcome: PromptOutcome) -> AskUserAnswer:
    prompt = outcome.prompt
    if prompt is None:
        raise ValueError("ask-user outcome is missing its prompt")
    answer = AskUserAnswer(
        prompt_id=prompt.id,
        reason=outcome.reason,
        timed_out=outcome.timed_out,
        canceled=outcome.canceled,
        _owner_instance=prompt.owner_instance,
        _was_answered=outcome.answered,
    )
    if not outcome.answered:
        return answer
    response = prompt.response
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            response = None
    if not isinstance(response, dict):
        answer.reason = "unreadable answer"
        return answer
    try:
        answer.response = AskUserPromptResponse.from_wire(response)
    except ValueError:
        answer.reason = "unreadable answer"
        return answer
    answer.answered = not answer.response.declined
    if answer.response.declined:
        answer.reason = "the user declined to answer"
    return answer


def _event(
    event_id: str,
    event_type: str,
    session_id: str,
    data: dict[str, Any],
    assistant_message_id: str,
    request_id: str,
) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": event_type,
        "session_id": session_id,
        "data": data,
        "metadata": {"assistant_message_id": assistant_message_id},
        "request_id": request_id,
    }


def _snapshot(value: Any) -> Any:
    if isinstance(value, bytes | str):
        return json.loads(value)
    return value
