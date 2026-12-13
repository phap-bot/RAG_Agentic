"""Secure credential prompt lifecycle; prompt rows contain handles only."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from rag_agentic.agent.prompt_broker import PromptBroker, PromptOutcome, PromptSpec, ResolveRequest, SuspendSpec
from rag_agentic.models.agent_prompt import (
    PROMPT_DONE,
    PROMPT_KIND_SECURE_FORM,
    AgentPrompt,
    PromptSuspension,
)
from rag_agentic.models.secure_form import (
    SecureFormPromptRequest,
    SecureFormPromptResponse,
    validate_secure_form_response,
)

logger = logging.getLogger(__name__)
SecureFormEmitter = Callable[[dict[str, Any]], None]


@dataclass
class SecureFormRequest:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str
    request_id: str
    tool_call_id: str
    form: SecureFormPromptRequest
    emit: SecureFormEmitter | None
    snapshot: Any = None
    snapshot_version: int = 0


@dataclass
class SecureFormAnswer:
    prompt_id: str = ""
    answered: bool = False
    response: SecureFormPromptResponse = field(default_factory=SecureFormPromptResponse)
    reason: str = ""
    timed_out: bool = False
    canceled: bool = False
    suspended: PromptSuspension | None = None
    _owner_instance: str = ""
    _was_answered: bool = False


class SecureFormGate:
    """Show secure forms and accept only server-built credential handles."""

    def __init__(self, broker: PromptBroker, *, timeout: float = 10 * 60, hot_wait: float = 30) -> None:
        if timeout <= 0 or hot_wait < 0:
            raise ValueError("secure-form timeout must be positive and hot wait non-negative")
        self.broker = broker
        self.timeout = timeout
        self.hot_wait = hot_wait
        self.broker.register_kind(PROMPT_KIND_SECURE_FORM, validate_secure_form_response)

    def request_secure_form(self, request: SecureFormRequest) -> SecureFormAnswer:
        if request.emit is None:
            raise ValueError("secure form requires an event emitter")
        request.form.validate()
        suspend = _suspend_spec(request.snapshot, request.snapshot_version)
        wait = self.hot_wait if suspend is not None else self.timeout
        prompt = AgentPrompt(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_id=request.session_id,
            assistant_message_id=request.assistant_message_id,
            request_id=request.request_id,
            kind=PROMPT_KIND_SECURE_FORM,
            tool_call_id=request.tool_call_id,
            request=request.form.to_wire(),
        )

        def emit(raised: AgentPrompt) -> None:
            seconds = wait if raised.suspendable else self.timeout
            request.emit({
                "id": raised.id + "-prompt-required",
                "type": "agent_prompt_required",
                "session_id": request.session_id,
                "data": {
                    "pending_id": raised.id,
                    "kind": PROMPT_KIND_SECURE_FORM,
                    "session_id": request.session_id,
                    "assistant_message_id": request.assistant_message_id,
                    "request": request.form.to_wire(),
                    "timeout_seconds": max(int(seconds), 1),
                    "hot_wait_seconds": max(int(seconds), 1),
                    "suspendable": raised.suspendable,
                    "requested_at_unix": int(datetime.now(timezone.utc).timestamp()),
                    "tool_call_id": request.tool_call_id,
                    "request_id": request.request_id,
                },
                "metadata": {"assistant_message_id": request.assistant_message_id, "pending_id": raised.id},
                "request_id": request.request_id,
            })

        outcome = self.broker.await_prompt(PromptSpec(
            prompt=prompt,
            timeout=wait,
            timeout_reason="no credentials in time",
            emit=emit,
            suspend=suspend,
            fallback_timeout=self.timeout,
        ))
        if outcome.suspended:
            if outcome.prompt is None:
                raise ValueError("suspended secure-form outcome is missing its prompt")
            return SecureFormAnswer(
                prompt_id=outcome.prompt.id,
                suspended=PromptSuspension(
                    detached=outcome.detached,
                    prompt_id=outcome.prompt.id,
                    kind=PROMPT_KIND_SECURE_FORM,
                    expires_at=outcome.expires_at,
                ),
            )
        answer = _answer_from_outcome(outcome)
        self._consume_answer(answer, request.emit, request.session_id, request.assistant_message_id, request.request_id)
        return answer

    def resume_secure_form(self, prompt: AgentPrompt, emit: SecureFormEmitter | None = None) -> SecureFormAnswer:
        answer = _answer_from_outcome(PromptOutcome(prompt=prompt, answered=True))
        self._consume_answer(answer, emit, prompt.session_id, prompt.assistant_message_id, prompt.request_id)
        return answer

    def secure_form_prompt(self, prompt_id: str) -> AgentPrompt | None:
        return self.broker.store.get(prompt_id)

    def resolve_secure_form(self, request: ResolveRequest):
        """Endpoint-only resolver; generic approval endpoints must not answer this kind."""
        request.kind = PROMPT_KIND_SECURE_FORM
        return self.broker.resolve(request)

    def _consume_answer(
        self,
        answer: SecureFormAnswer,
        emit: SecureFormEmitter | None,
        session_id: str,
        assistant_message_id: str,
        request_id: str,
    ) -> None:
        consume_error = None
        try:
            consumed = self.broker.consume(answer.prompt_id, PROMPT_DONE, answer._owner_instance)
        except Exception as exc:
            logger.warning("could not confirm secure-form submission %s", answer.prompt_id, exc_info=True)
            consumed, consume_error = False, exc
        if not consumed and answer._was_answered:
            answer.answered = False
            answer.response = SecureFormPromptResponse()
            answer.reason = "answer is no longer owned or was already consumed"
            if consume_error is None:
                answer.suspended = PromptSuspension(
                    prompt_id=answer.prompt_id, kind=PROMPT_KIND_SECURE_FORM, detached=True,
                )
                return
            answer.reason = "could not confirm the submission"
        if emit is None:
            return
        emit({
            "id": answer.prompt_id + "-prompt-resolved",
            "type": "agent_prompt_resolved",
            "session_id": session_id,
            "data": {
                "pending_id": answer.prompt_id,
                "kind": PROMPT_KIND_SECURE_FORM,
                "answered": answer.answered,
                "response": answer.response.to_wire() if answer.answered else None,
                "reason": answer.reason,
                "timed_out": answer.timed_out,
                "canceled": answer.canceled,
            },
            "metadata": {"assistant_message_id": assistant_message_id},
            "request_id": request_id,
        })


def _answer_from_outcome(outcome: PromptOutcome) -> SecureFormAnswer:
    prompt = outcome.prompt
    if prompt is None:
        raise ValueError("secure-form outcome is missing its prompt")
    answer = SecureFormAnswer(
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
        answer.response = SecureFormPromptResponse.from_wire(response)
    except ValueError:
        answer.reason = "unreadable answer"
        return answer
    answer.answered = not answer.response.declined
    if answer.response.declined:
        answer.reason = "the user declined to provide credentials"
    return answer


def _suspend_spec(snapshot: Any, version: int) -> SuspendSpec | None:
    if snapshot is None:
        return None
    if isinstance(snapshot, bytes | str):
        snapshot = json.loads(snapshot)
    return SuspendSpec(snapshot, version)
