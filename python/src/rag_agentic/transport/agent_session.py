"""SSE transport for the Python agent session application service."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass, replace
import inspect
import json
import logging
from queue import Empty, Full, Queue
from threading import Event, Lock
from typing import Any, Protocol
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.responses import StreamingResponse

from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.session_agent import AgentSessionService
from rag_agentic.application.agent_turn_service import AgentTurnRequest
from rag_agentic.agent.round_runner import AgentStreamEvent


logger = logging.getLogger(__name__)
MAX_AGENT_REQUEST_BODY_BYTES = 100 * 1024 * 1024 * 4 // 3 + 2 * 1024 * 1024
_END = object()
_RESPONSE_TYPES = {
    "answer": "answer",
    "answer_reset": "progress",
    "thinking": "thinking",
    "progress": "progress",
    "tool_call": "tool_call",
    "tool_result": "tool_result",
    "tool_approval_required": "tool_approval_required",
    "tool_approval_resolved": "tool_approval_resolved",
    "agent_prompt_required": "agent_prompt_required",
    "agent_prompt_resolved": "agent_prompt_resolved",
    "mcp_oauth_required": "mcp_oauth_required",
    "mcp_oauth_resolved": "mcp_oauth_resolved",
    "context_compacted": "context_compacted",
    "user_message_injected": "user_message_injected",
}
_HOST_EVENT_CONTENT = {
    "tool_approval_required": "MCP tool requires human approval",
    "tool_approval_resolved": "MCP tool approval resolved",
    "mcp_oauth_required": "MCP service requires OAuth authorization",
    "mcp_oauth_resolved": "MCP OAuth authorization resolved",
}


@dataclass(frozen=True, slots=True)
class AgentTransportTurn:
    """Authorized request and prepared user row returned by the host resolver."""

    request: AgentTurnRequest
    user_content: str | None = None
    user_message: ConversationMessage | None = None
    engine_options: Mapping[str, Any] | None = None
    bind_event_sink: Callable[[Callable[[Mapping[str, Any]], bool]], None] | None = None


class AgentTurnResolver(Protocol):
    def __call__(
        self,
        principal: Any,
        session_id: str,
        body: Mapping[str, Any],
    ) -> AgentTransportTurn: ...


class AgentSessionEventChannel:
    """Bounded cross-thread agent event queue with client-disconnect cancellation."""

    def __init__(self, *, max_pending_events: int = 64) -> None:
        self.cancellation_event = Event()
        self._events: Queue[object] = Queue(maxsize=max(1, max_pending_events))
        self._lock = Lock()
        self._ended = False

    def emit(self, event: AgentStreamEvent | Mapping[str, Any]) -> bool:
        if isinstance(event, Mapping):
            return self.emit_host_event(event)
        response_type = _RESPONSE_TYPES.get(event.kind)
        if response_type is None:
            return True
        with self._lock:
            if self._ended:
                return False
        data = dict(event.data)
        if event.event_id:
            data.setdefault("event_id", event.event_id)
        data.setdefault("iteration", event.iteration)
        if event.kind == "answer_reset" or event.reset_answer:
            data["replace"] = True
        return self._put(
            {
                "id": event.event_id,
                "response_type": response_type,
                "content": event.content,
                "done": event.done,
                "data": data,
            }
        )

    def emit_host_event(self, event: Mapping[str, Any]) -> bool:
        response_type = _RESPONSE_TYPES.get(str(event.get("type") or ""))
        if response_type is None:
            return True
        with self._lock:
            if self._ended:
                return False
        raw_metadata = event.get("metadata")
        metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}
        raw_data = event.get("data")
        data = dict(raw_data) if isinstance(raw_data, Mapping) else {}
        assistant_message_id = metadata.get("assistant_message_id")
        if not assistant_message_id:
            assistant_message_id = data.get("assistant_message_id")
        return self._put(
            {
                "id": str(event.get("id") or ""),
                "response_type": response_type,
                "session_id": str(event.get("session_id") or ""),
                "assistant_message_id": str(assistant_message_id or ""),
                "content": str(event.get("content") or _HOST_EVENT_CONTENT.get(str(event.get("type") or ""), "")),
                "done": True,
                "data": data,
            }
        )

    def emit_error(self, content: str, session_id: str) -> None:
        with self._lock:
            if self._ended:
                return
        self._put(
            {
                "id": "agent-session-error",
                "response_type": "error",
                "session_id": session_id,
                "content": content,
                "done": True,
            }
        )

    def finish(self, session_id: str, assistant_message_id: str) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
        self._put(
            {
                "id": "",
                "response_type": "complete",
                "session_id": session_id,
                "assistant_message_id": assistant_message_id,
                "content": "",
                "done": True,
            }
        )
        self._put(_END)

    def next_event(self) -> Mapping[str, Any] | None:
        while not self.cancellation_event.is_set():
            try:
                item = self._events.get(timeout=0.1)
            except Empty:
                continue
            return None if item is _END else item  # type: ignore[return-value]
        return None

    def close(self) -> None:
        self.cancellation_event.set()
        with self._lock:
            self._ended = True

    def _put(self, item: object) -> bool:
        while not self.cancellation_event.is_set():
            try:
                self._events.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False


def create_agent_session_router(
    service: AgentSessionService,
    resolver: AgentTurnResolver,
    *,
    principal_dependency,
) -> APIRouter:
    """Create ``POST /agent-chat/{session_id}`` with injected host authorization."""
    router = APIRouter()

    @router.post("/agent-chat/{session_id}")
    async def agent_chat(
        session_id: str,
        request: Request,
        principal: Any = Depends(principal_dependency),
    ):
        if not session_id.strip():
            raise HTTPException(status_code=400, detail="session ID is required")
        body = await _read_json_body(request)
        try:
            if inspect.iscoroutinefunction(resolver):
                turn = await resolver(principal, session_id, body)
            else:
                turn = await asyncio.to_thread(resolver, principal, session_id, body)
                if inspect.isawaitable(turn):
                    turn = await turn
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Agent request resolution failed session_id=%s", session_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not isinstance(turn, AgentTransportTurn):
            raise HTTPException(status_code=500, detail="invalid agent resolver result")
        if turn.request.session_id != session_id:
            raise HTTPException(status_code=404, detail="session not found")
        resolved_request = turn.request
        if not resolved_request.message_id or not resolved_request.request_id:
            resolved_request = replace(
                resolved_request,
                message_id=resolved_request.message_id or str(uuid4()),
                request_id=resolved_request.request_id or str(uuid4()),
            )

        channel = AgentSessionEventChannel()
        if turn.bind_event_sink is not None:
            try:
                turn.bind_event_sink(channel.emit_host_event)
            except Exception as exc:
                logger.exception("Agent event sink binding failed session_id=%s", session_id)
                raise HTTPException(status_code=500, detail="could not bind agent event stream") from exc
        engine_options = dict(turn.engine_options or {})
        engine_options["cancellation_event"] = channel.cancellation_event

        def dispatch() -> None:
            try:
                service.run_request(
                    request.state.context if hasattr(request.state, "context") else request,
                    resolved_request,
                    user_content=turn.user_content,
                    user_message=turn.user_message,
                    on_event=channel.emit,
                    **engine_options,
                )
            except Exception as exc:
                logger.exception("Agent session dispatch failed session_id=%s", session_id)
                channel.emit_error(str(exc) or "Agent turn failed", session_id)
            finally:
                channel.finish(session_id, resolved_request.message_id)

        asyncio.create_task(asyncio.to_thread(dispatch))
        return StreamingResponse(
            _sse_body(channel, resolved_request.request_id or resolved_request.message_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router


async def _read_json_body(request: Request) -> Mapping[str, Any]:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_AGENT_REQUEST_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request body is too large")
        chunks.append(chunk)
    try:
        body = json.loads(b"".join(chunks) or b"{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="invalid JSON request body") from exc
    if not isinstance(body, Mapping):
        raise HTTPException(status_code=400, detail="request body must be a JSON object")
    return body


async def _sse_body(channel: AgentSessionEventChannel, request_id: str):
    try:
        while True:
            event = await asyncio.to_thread(channel.next_event)
            if event is None:
                break
            yield _encode_sse(event, request_id=request_id)
    finally:
        channel.close()


def _encode_sse(event: Mapping[str, Any], *, request_id: str = "") -> bytes:
    event_id = request_id or str(event.get("id") or "")
    payload = {
        "id": event_id,
        "response_type": str(event.get("response_type") or "message"),
        "content": event.get("content", ""),
        "done": bool(event.get("done", False)),
    }
    for name in ("session_id", "assistant_message_id"):
        if event.get(name) is not None:
            payload[name] = event[name]
    data = event.get("data")
    if isinstance(data, Mapping) and data:
        payload["data"] = data
    rendered = json.dumps(_jsonable(payload), ensure_ascii=False, separators=(",", ":"))
    identifier = f"id: {event_id}\n" if event_id else ""
    return f"{identifier}event: message\ndata: {rendered}\n\n".encode("utf-8")


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_wire"):
        return _jsonable(value.to_wire())
    return value


__all__ = [
    "AgentSessionEventChannel",
    "AgentTransportTurn",
    "AgentTurnResolver",
    "MAX_AGENT_REQUEST_BODY_BYTES",
    "create_agent_session_router",
]
