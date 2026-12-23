"""SSE transport for the Python KnowledgeQA session application service."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass, replace
import inspect
import json
import logging
from queue import Empty, Full, Queue
from threading import Event, Lock
from typing import Any, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.responses import StreamingResponse

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.knowledge_qa_request import (
    KnowledgeQASetupDependencies,
    KnowledgeQASetupRequest,
    KnowledgeQASetupSettings,
)
from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.session_knowledge_qa import KnowledgeQASessionService

logger = logging.getLogger(__name__)
MAX_QA_REQUEST_BODY_BYTES = 100 * 1024 * 1024 * 4 // 3 + 2 * 1024 * 1024
_END = object()


@dataclass(frozen=True, slots=True)
class KnowledgeQATransportTurn:
    """Resolved, caller-authorized dependencies for one HTTP turn."""

    request: KnowledgeQASetupRequest
    settings: KnowledgeQASetupSettings
    dependencies: KnowledgeQASetupDependencies
    user_content: str | None = None
    user_message: ConversationMessage | None = None


class KnowledgeQATurnResolver(Protocol):
    def __call__(
        self,
        principal: Any,
        session_id: str,
        body: Mapping[str, Any],
    ) -> KnowledgeQATransportTurn: ...


class KnowledgeQAEventChannel:
    """Bounded cross-thread event queue with request cancellation."""

    def __init__(self, *, max_pending_events: int = 64) -> None:
        self.cancellation_event = Event()
        self._events: Queue[object] = Queue(maxsize=max(1, max_pending_events))
        self._state_lock = Lock()
        self._ended = False

    def emit(self, event: ChatCompletionStreamEvent | Mapping[str, Any]) -> bool:
        """Queue one event; a terminal event closes the channel after itself."""
        terminal = _is_terminal(event)
        with self._state_lock:
            if self._ended:
                return False
            if terminal:
                self._ended = True
        if not self._put(event):
            return False
        if terminal:
            self._put(_END)
        return True

    def emit_error(self, content: str) -> None:
        self.emit(
            ChatCompletionStreamEvent(
                id="knowledge-qa-transport-error",
                type="error",
                session_id="",
                content=content,
                done=True,
            )
        )

    def next_event(self) -> ChatCompletionStreamEvent | Mapping[str, Any] | None:
        while not self.cancellation_event.is_set():
            try:
                item = self._events.get(timeout=0.1)
            except Empty:
                continue
            return None if item is _END else item  # type: ignore[return-value]
        return None

    def close(self) -> None:
        """Cancel producers when the client disconnects or stream finishes."""
        self.cancellation_event.set()
        with self._state_lock:
            self._ended = True

    def finish(self) -> None:
        """End a completed service dispatch even when it emitted no terminal event."""
        with self._state_lock:
            if self._ended:
                return
            self._ended = True
        self._put(
            ChatCompletionStreamEvent(
                id="",
                type="complete",
                session_id="",
                done=True,
            )
        )
        self._put(_END)

    def _put(self, item: object) -> bool:
        while not self.cancellation_event.is_set():
            try:
                self._events.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False


def create_knowledge_qa_router(
    service: KnowledgeQASessionService,
    resolver: KnowledgeQATurnResolver,
    *,
    principal_dependency,
) -> APIRouter:
    """Create ``POST /knowledge-chat/{session_id}`` using host auth/scope ports.

    The host resolver owns session authorization, model/KB access, agent
    resolution, and request-specific settings. This router owns bounded JSON
    intake, cancellation, service dispatch, and the SSE wire format.
    """
    router = APIRouter()

    @router.post("/knowledge-chat/{session_id}")
    async def knowledge_chat(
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
            logger.exception("KnowledgeQA request resolution failed session_id=%s", session_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not isinstance(turn, KnowledgeQATransportTurn):
            raise HTTPException(status_code=500, detail="invalid KnowledgeQA resolver result")
        if turn.request.session_id != session_id:
            raise HTTPException(status_code=404, detail="session not found")

        channel = KnowledgeQAEventChannel()
        qa_request = replace(
            turn.request,
            event_bus=channel,
            cancellation_event=channel.cancellation_event,
        )

        def dispatch() -> None:
            try:
                result = service.run_request(
                    request.state.context
                    if hasattr(request.state, "context")
                    else request,
                    qa_request,
                    turn.settings,
                    turn.dependencies,
                    user_content=turn.user_content,
                    user_message=turn.user_message,
                )
                error = result.plugin_error
                if error is not None:
                    channel.emit_error(error.description or str(error.err or "KnowledgeQA failed"))
            except Exception as exc:
                logger.exception("KnowledgeQA session dispatch failed session_id=%s", session_id)
                channel.emit_error(str(exc) or "KnowledgeQA failed")
            finally:
                channel.finish()

        asyncio.create_task(asyncio.to_thread(dispatch))
        return StreamingResponse(
            _sse_body(channel, turn.request.request_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return router


async def _read_json_body(request: Request) -> Mapping[str, Any]:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_QA_REQUEST_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request body is too large")
        chunks.append(chunk)
    try:
        body = json.loads(b"".join(chunks) or b"{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="invalid JSON request body") from exc
    if not isinstance(body, Mapping):
        raise HTTPException(status_code=400, detail="request body must be a JSON object")
    return body


async def _sse_body(channel: KnowledgeQAEventChannel, request_id: str):
    try:
        while True:
            event = await asyncio.to_thread(channel.next_event)
            if event is None:
                break
            yield _encode_sse(event, request_id=request_id)
    finally:
        channel.close()


def _encode_sse(
    event: ChatCompletionStreamEvent | Mapping[str, Any], *, request_id: str = ""
) -> bytes:
    if isinstance(event, ChatCompletionStreamEvent):
        event_id = request_id or event.id
        payload: dict[str, Any] = {
            "id": event_id,
            "response_type": _response_type(event.type),
            "content": event.content,
            "done": event.done,
        }
        event_data = {
            key: value for key, value in event.data.items() if key != "no_replay"
        }
        if event.id:
            event_data["event_id"] = event.id
        if event.truncated:
            event_data["truncated"] = True
        if event_data:
            payload["data"] = event_data
        if event.usage is not None:
            usage = event.usage.to_wire() if hasattr(event.usage, "to_wire") else event.usage
            payload["usage"] = _jsonable(usage)
    else:
        event_id = request_id or str(event.get("id") or "")
        event_type = str(event.get("response_type") or event.get("type") or "message")
        payload = {
            "id": event_id,
            "response_type": _response_type(event_type),
            "content": event.get("content", ""),
            "done": bool(event.get("done", False)),
        }
        for key in (
            "knowledge_references",
            "session_id",
            "assistant_message_id",
            "tool_calls",
            "usage",
            "finish_reason",
        ):
            if event.get(key) is not None:
                payload[key] = event[key]
        event_data = event.get("data")
        if isinstance(event_data, Mapping):
            safe_data = {key: value for key, value in event_data.items() if key != "no_replay"}
            if event.get("id"):
                safe_data.setdefault("event_id", event["id"])
            if safe_data:
                payload["data"] = safe_data
    data = json.dumps(_jsonable(payload), ensure_ascii=False, separators=(",", ":"))
    identifier = f"id: {event_id}\n" if event_id else ""
    return f"{identifier}event: message\ndata: {data}\n\n".encode("utf-8")


def _is_terminal(event: ChatCompletionStreamEvent | Mapping[str, Any]) -> bool:
    if isinstance(event, ChatCompletionStreamEvent):
        return event.done and event.type == "complete"
    event_type = event.get("response_type") or event.get("type")
    return event_type == "complete" and bool(event.get("done"))


def _response_type(event_type: str) -> str:
    """Map application event names to the Go StreamResponse wire enum."""
    return {
        "thought": "thinking",
        "final_answer": "answer",
    }.get(event_type, event_type)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_wire"):
        return _jsonable(value.to_wire())
    return value


__all__ = [
    "KnowledgeQATransportTurn",
    "KnowledgeQAEventChannel",
    "KnowledgeQATurnResolver",
    "MAX_QA_REQUEST_BODY_BYTES",
    "create_knowledge_qa_router",
]
