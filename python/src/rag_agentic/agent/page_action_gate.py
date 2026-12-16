"""Short lived browser action requests over the durable prompt broker."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Callable

from rag_agentic.agent.prompt_broker import PromptBroker, PromptOutcome, PromptSpec
from rag_agentic.models.agent_prompt import AgentPrompt, PROMPT_DONE, PROMPT_KIND_PAGE_ACTION
from rag_agentic.models.page_action import (
    PAGE_ACTION_MAX_RESPONSE,
    PageActionPromptRequest,
    PageActionPromptResponse,
    validate_page_action_response,
)

DEFAULT_PAGE_ACTION_TIMEOUT = 20.0
PageActionEmitter = Callable[[dict[str, Any]], None]


@dataclass
class PageActionRequest:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str
    request_id: str
    tool_call_id: str
    action: PageActionPromptRequest
    emit: PageActionEmitter | None
    timeout: float = 0.0
    cancellation_event: Event | None = None


@dataclass
class PageActionResult:
    answered: bool = False
    response: PageActionPromptResponse = field(default_factory=PageActionPromptResponse)
    reason: str = ""
    timed_out: bool = False
    canceled: bool = False


class PageActionGate:
    """Emit one browser action and accept its validated, single-use result."""

    def __init__(self, broker: PromptBroker) -> None:
        self.broker = broker
        self.broker.register_kind(PROMPT_KIND_PAGE_ACTION, validate_page_action_response)

    def request_page_action(self, request: PageActionRequest) -> PageActionResult:
        if request.emit is None:
            raise ValueError("page action requires an event emitter")
        request.action.validate()
        timeout = request.timeout if request.timeout > 0 else DEFAULT_PAGE_ACTION_TIMEOUT
        wire = request.action.to_wire()
        prompt = AgentPrompt(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_id=request.session_id,
            assistant_message_id=request.assistant_message_id,
            request_id=request.request_id,
            kind=PROMPT_KIND_PAGE_ACTION,
            tool_call_id=request.tool_call_id,
            request=wire,
        )

        def emit(raised: AgentPrompt) -> None:
            seconds = max(int(timeout), 1)
            request.emit({
                "id": raised.id + "-prompt-required",
                "type": "agent_prompt_required",
                "session_id": request.session_id,
                "data": {
                    "pending_id": raised.id,
                    "kind": PROMPT_KIND_PAGE_ACTION,
                    "session_id": request.session_id,
                    "assistant_message_id": request.assistant_message_id,
                    "request": wire,
                    "timeout_seconds": seconds,
                    "hot_wait_seconds": seconds,
                    "requested_at_unix": int(time.time()),
                    "tool_call_id": request.tool_call_id,
                    "request_id": request.request_id,
                },
                "metadata": {"assistant_message_id": request.assistant_message_id, "pending_id": raised.id},
                "request_id": request.request_id,
            })

        outcome = self.broker.await_prompt(PromptSpec(
            prompt=prompt,
            timeout=timeout,
            timeout_reason="the page did not respond",
            emit=emit,
        ), canceled=request.cancellation_event)
        return self._result(outcome)

    def _result(self, outcome: PromptOutcome) -> PageActionResult:
        result = PageActionResult(reason=outcome.reason, timed_out=outcome.timed_out, canceled=outcome.canceled)
        prompt = outcome.prompt
        if outcome.suspended or not outcome.answered or prompt is None:
            if outcome.suspended and not result.reason:
                result.reason = "the run was taken over"
            return result
        response = prompt.response
        if isinstance(response, str):
            try:
                if len(response.encode("utf-8")) > PAGE_ACTION_MAX_RESPONSE:
                    raise ValueError("response too large")
                response = json.loads(response)
            except (UnicodeError, json.JSONDecodeError, ValueError):
                result.reason = "unreadable page response"
                return result
        if not isinstance(response, dict):
            result.reason = "unreadable page response"
            return result
        try:
            parsed = PageActionPromptResponse.from_wire(response)
        except ValueError:
            result.reason = "unreadable page response"
            return result
        try:
            consumed = self.broker.consume(prompt.id, PROMPT_DONE, prompt.owner_instance)
        except Exception:
            result.reason = "the page response could not be confirmed"
            return result
        if not consumed:
            result.reason = "the page response was already used"
            return result
        result.answered = True
        result.response = parsed
        return result
