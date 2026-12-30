"""SSE transport for the Python agent session application service."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass, replace
import inspect
import json
import logging
from queue import Empty, Full, Queue
from threading import Event, Lock
from typing import Any, Protocol
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.responses import JSONResponse, StreamingResponse

from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.agent_steer_sink import (
    AgentStreamSteerSink,
    SteerMessageRepository,
    copy_steer_events,
    pending_steer_backlog,
)
from rag_agentic.application.session_agent import AgentSessionService
from rag_agentic.application.agent_turn_service import AgentTurnRequest
from rag_agentic.application.stream_manager import (
    StreamEvent,
    StreamManager,
)
from rag_agentic.agent.round_runner import AgentStreamEvent


logger = logging.getLogger(__name__)
MAX_AGENT_REQUEST_BODY_BYTES = 100 * 1024 * 1024 * 4 // 3 + 2 * 1024 * 1024
_END = object()
_RESPONSE_TYPES = {
    "answer": "answer",
    "answer_reset": "progress",
    "thinking": "thinking",
    "reflection": "reflection",
    "progress": "progress",
    "references": "references",
    "memory_recalled": "memory_recalled",
    "session_title": "session_title",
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
    "agent_query": "agent_query",
    "run_suspended": "run_suspended",
    "run_resumed": "run_resumed",
    "artifacts_pending": "artifacts_pending",
    "install_output": "install_output",
    "install_prompt": "install_prompt",
    "command_output": "command_output",
    "work_started": "work_started",
    "work_event": "work_event",
    "work_finished": "work_finished",
    "steer": "steer",
}
_HOST_EVENT_CONTENT = {
    "tool_approval_required": "MCP tool requires human approval",
    "tool_approval_resolved": "MCP tool approval resolved",
    "mcp_oauth_required": "MCP service requires OAuth authorization",
    "mcp_oauth_resolved": "MCP OAuth authorization resolved",
}
_REPLAY_DELTA_TYPES = {"answer", "thinking", "reflection"}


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


@dataclass(frozen=True, slots=True)
class AgentStreamReplayTarget:
    """Authorized message metadata needed to reopen a persisted agent stream."""

    request_id: str
    is_completed: bool = False


class AgentStreamReplayResolver(Protocol):
    def __call__(
        self, principal: Any, session_id: str, message_id: str
    ) -> AgentStreamReplayTarget: ...


class AgentFollowUpResolver(Protocol):
    """Rebuild an authorized turn and apply the queued message's mentions."""

    def __call__(
        self,
        principal: Any,
        previous_request: AgentTurnRequest,
        steer_event: StreamEvent,
    ) -> AgentTransportTurn: ...


class AgentSessionEventChannel:
    """Bounded cross-thread agent event queue with client-disconnect cancellation."""

    def __init__(
        self,
        *,
        max_pending_events: int = 64,
        stream_manager: StreamManager | None = None,
        session_id: str = "",
        message_id: str = "",
        persist_only: bool = False,
    ) -> None:
        self.cancellation_event = Event()
        self._events: Queue[object] = Queue(maxsize=max(1, max_pending_events))
        self._lock = Lock()
        self._ended = False
        self._stream_manager = stream_manager
        self._session_id = session_id
        self._message_id = message_id
        self._persist_only = persist_only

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
                "content": str(
                    event.get("content")
                    or _HOST_EVENT_CONTENT.get(str(event.get("type") or ""), "")
                ),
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
        if isinstance(item, Mapping) and self._stream_manager is not None:
            data = item.get("data")
            try:
                self._stream_manager.append_event(
                    self._session_id,
                    self._message_id,
                    StreamEvent(
                        id=str(item.get("id") or ""),
                        type=str(item.get("response_type") or "message"),
                        content=str(item.get("content") or ""),
                        done=bool(item.get("done", False)),
                        data=dict(data) if isinstance(data, Mapping) else {},
                    ),
                )
            except Exception:
                logger.exception(
                    "Could not persist agent stream event session_id=%s message_id=%s",
                    self._session_id,
                    self._message_id,
                )
        if self._persist_only:
            return True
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
    stream_manager: StreamManager | None = None,
    replay_resolver: AgentStreamReplayResolver | None = None,
    message_repository: SteerMessageRepository | None = None,
    follow_up_resolver: AgentFollowUpResolver | None = None,
) -> APIRouter:
    """Create the agent session routes with injected host authorization.

    The optional follow-up resolver must rebuild a complete authorized turn
    from the parent request and queued steer event. When omitted, pending
    backlog stays durable for a host-managed recovery path.
    """
    if replay_resolver is not None and stream_manager is None:
        raise ValueError("stream replay requires a stream manager")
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
            logger.exception(
                "Agent request resolution failed session_id=%s", session_id
            )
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

        channel = AgentSessionEventChannel(
            stream_manager=stream_manager,
            session_id=session_id,
            message_id=resolved_request.message_id,
        )
        if turn.bind_event_sink is not None:
            try:
                turn.bind_event_sink(channel.emit_host_event)
            except Exception as exc:
                logger.exception(
                    "Agent event sink binding failed session_id=%s", session_id
                )
                raise HTTPException(
                    status_code=500, detail="could not bind agent event stream"
                ) from exc
        if stream_manager is not None:
            try:
                active_message_id, _active_request_id = stream_manager.get_live_run(
                    session_id
                )
            except Exception as exc:
                logger.exception(
                    "Agent live-run lookup failed session_id=%s", session_id
                )
                raise HTTPException(
                    status_code=500, detail="could not check live agent run"
                ) from exc
            if active_message_id and active_message_id != resolved_request.message_id:
                raise HTTPException(
                    status_code=409, detail="session already has a live agent run"
                )
        engine_options = dict(turn.engine_options or {})
        if stream_manager is not None and message_repository is not None:
            engine_options.setdefault(
                "steer_sink",
                AgentStreamSteerSink(
                    stream_manager,
                    resolved_request.request_id,
                    message_repository,
                ),
            )
        engine_options["cancellation_event"] = channel.cancellation_event
        turn = replace(turn, engine_options=engine_options)

        run_context = (
            request.state.context if hasattr(request.state, "context") else request
        )

        async def dispatch() -> None:
            claimed_message_ids: list[str] = []

            async def run_turn(
                current_turn: AgentTransportTurn,
                event_channel: AgentSessionEventChannel,
                *,
                parent_message_id: str = "",
                parent_request_id: str = "",
                parent_steer_id: str = "",
                parent_injected_ids: tuple[str, ...] | set[str] = (),
                carry_over: tuple[StreamEvent, ...] = (),
            ) -> Any:
                current_request = current_turn.request
                current_options = dict(current_turn.engine_options or {})
                if stream_manager is not None and message_repository is not None:
                    current_options.setdefault(
                        "steer_sink",
                        AgentStreamSteerSink(
                            stream_manager,
                            current_request.request_id,
                            message_repository,
                        ),
                    )
                current_sink = current_options.get("steer_sink")

                if stream_manager is not None:

                    def on_turn_ready(prepared_request: AgentTurnRequest) -> None:
                        if parent_message_id:
                            claimed = False
                            try:
                                stream_manager.claim_live_run(
                                    prepared_request.session_id,
                                    prepared_request.message_id,
                                    prepared_request.request_id,
                                )
                                claimed = True
                                claimed_message_ids.append(prepared_request.message_id)
                                late = pending_steer_backlog(
                                    stream_manager,
                                    session_id,
                                    parent_message_id,
                                    parent_injected_ids,
                                )
                                to_copy = [
                                    event
                                    for event in carry_over
                                    if event.id != parent_steer_id
                                ]
                                seen = {event.id for event in to_copy}
                                to_copy.extend(
                                    event
                                    for event in late
                                    if event.id != parent_steer_id
                                    and event.id not in seen
                                )
                                if to_copy:
                                    stream_manager.append_steer_events(
                                        session_id,
                                        prepared_request.message_id,
                                        copy_steer_events(to_copy),
                                    )
                            except Exception:
                                if claimed:
                                    try:
                                        stream_manager.drop_message_streams(
                                            session_id, [prepared_request.message_id]
                                        )
                                    finally:
                                        stream_manager.claim_live_run(
                                            session_id,
                                            parent_message_id,
                                            parent_request_id,
                                        )
                                    if (
                                        prepared_request.message_id
                                        in claimed_message_ids
                                    ):
                                        claimed_message_ids.remove(
                                            prepared_request.message_id
                                        )
                                raise
                            old_events = pending_steer_backlog(
                                stream_manager,
                                session_id,
                                parent_message_id,
                                parent_injected_ids,
                            )
                            for old_event in old_events:
                                marker: dict[str, Any] = {"consumed": True}
                                if old_event.id == parent_steer_id:
                                    marker["user_message_id"] = (
                                        prepared_request.user_message_id
                                    )
                                try:
                                    stream_manager.update_steer_event_data(
                                        session_id,
                                        parent_message_id,
                                        old_event.id,
                                        marker,
                                    )
                                except Exception:
                                    logger.warning(
                                        "Agent steer carry-over mark failed session_id=%s steer_id=%s",
                                        session_id,
                                        old_event.id,
                                        exc_info=True,
                                    )
                        else:
                            stream_manager.set_live_run(
                                prepared_request.session_id,
                                prepared_request.message_id,
                                prepared_request.request_id,
                            )
                            claimed_message_ids.append(prepared_request.message_id)

                    current_options["on_turn_ready"] = on_turn_ready
                if current_turn.bind_event_sink is not None:
                    current_turn.bind_event_sink(event_channel.emit_host_event)
                current_options["cancellation_event"] = channel.cancellation_event
                result = await asyncio.to_thread(
                    service.run_request,
                    run_context,
                    current_request,
                    user_content=current_turn.user_content,
                    user_message=current_turn.user_message,
                    on_event=event_channel.emit,
                    **current_options,
                )
                return current_sink, result

            async def make_follow_up(
                previous: AgentTransportTurn, event: StreamEvent
            ) -> AgentTransportTurn:
                if inspect.iscoroutinefunction(follow_up_resolver):
                    resolved = await follow_up_resolver(
                        principal, previous.request, event
                    )
                else:
                    resolved = await asyncio.to_thread(
                        follow_up_resolver, principal, previous.request, event
                    )
                    if inspect.isawaitable(resolved):
                        resolved = await resolved
                if not isinstance(resolved, AgentTransportTurn):
                    raise TypeError("invalid agent follow-up resolver result")
                if resolved.request.session_id != session_id:
                    raise ValueError("follow-up resolver returned another session")
                request_id = str(uuid4())
                follow_up_request = replace(
                    resolved.request,
                    message_id=(
                        resolved.request.message_id
                        if resolved.request.message_id
                        and resolved.request.message_id != previous.request.message_id
                        else str(uuid4())
                    ),
                    request_id=request_id,
                    user_message_id="",
                    state=None,
                    image_urls=(),
                    image_description="",
                    attachments=(),
                    staged_attachments=(),
                    quoted_context="",
                )
                channel_name = event.data.get("channel")
                mentions = event.data.get("mentioned_items")
                mentioned_items = (
                    tuple(
                        {
                            key: item.get(key, "")
                            for key in (
                                "id",
                                "name",
                                "type",
                                "kb_type",
                                "kb_id",
                                "kb_name",
                                "service_id",
                                "skill_name",
                            )
                        }
                        for item in mentions
                        if isinstance(item, Mapping)
                    )
                    if isinstance(mentions, Sequence)
                    and not isinstance(mentions, (str, bytes, bytearray))
                    else ()
                )
                follow_up_message = ConversationMessage(
                    id="",
                    session_id=session_id,
                    role="user",
                    content=event.content,
                    request_id=request_id,
                    mentioned_items=mentioned_items,
                    channel=(
                        channel_name
                        if isinstance(channel_name, str) and channel_name.strip()
                        else "web"
                    ),
                    is_completed=True,
                )
                return replace(
                    resolved,
                    request=follow_up_request,
                    user_content=event.content,
                    user_message=follow_up_message,
                )

            current_turn = turn
            current_sink = engine_options.get("steer_sink")
            try:
                try:
                    current_sink, _result = await run_turn(turn, channel)
                except Exception as exc:
                    logger.exception(
                        "Agent session dispatch failed session_id=%s", session_id
                    )
                    channel.emit_error(str(exc) or "Agent turn failed", session_id)
                current_turn = turn
                while (
                    stream_manager is not None
                    and follow_up_resolver is not None
                    and not channel.cancellation_event.is_set()
                ):
                    injected = (
                        current_sink.injected_ids()
                        if hasattr(current_sink, "injected_ids")
                        else ()
                    )
                    backlog = pending_steer_backlog(
                        stream_manager,
                        session_id,
                        current_turn.request.message_id,
                        injected,
                    )
                    if not backlog:
                        backlog = pending_steer_backlog(
                            stream_manager,
                            session_id,
                            current_turn.request.message_id,
                            injected,
                        )
                    if not backlog:
                        break
                    first, *remaining = backlog
                    handed_off = False
                    for attempt in range(2):
                        try:
                            next_turn = await make_follow_up(current_turn, first)
                            next_request = next_turn.request
                            follow_up_channel = AgentSessionEventChannel(
                                stream_manager=stream_manager,
                                session_id=session_id,
                                message_id=next_request.message_id,
                                persist_only=True,
                            )
                            previous_turn = current_turn
                            try:
                                current_sink, _result = await run_turn(
                                    next_turn,
                                    follow_up_channel,
                                    parent_message_id=previous_turn.request.message_id,
                                    parent_request_id=previous_turn.request.request_id,
                                    parent_steer_id=first.id,
                                    parent_injected_ids=set(injected),
                                    carry_over=tuple(remaining),
                                )
                            except Exception:
                                active_id, _active_request_id = (
                                    stream_manager.get_live_run(session_id)
                                )
                                if active_id == next_request.message_id:
                                    follow_up_channel.finish(
                                        session_id, next_request.message_id
                                    )
                                raise
                            follow_up_channel.finish(
                                session_id, next_request.message_id
                            )
                            current_turn = next_turn
                            handed_off = True
                            break
                        except Exception as exc:
                            logger.warning(
                                "Agent steer follow-up attempt %d failed session_id=%s message_id=%s",
                                attempt + 1,
                                session_id,
                                current_turn.request.message_id,
                                exc_info=True,
                            )
                            try:
                                active_id, _active_request_id = (
                                    stream_manager.get_live_run(session_id)
                                )
                            except Exception:
                                active_id = ""
                            if (
                                attempt == 0
                                and active_id == current_turn.request.message_id
                            ):
                                continue
                            channel.emit_error(
                                str(exc) or "Agent follow-up failed", session_id
                            )
                            break
                    if not handed_off:
                        break
                if stream_manager is not None and channel.cancellation_event.is_set():
                    injected = (
                        current_sink.injected_ids()
                        if hasattr(current_sink, "injected_ids")
                        else ()
                    )
                    for pending in pending_steer_backlog(
                        stream_manager,
                        session_id,
                        current_turn.request.message_id,
                        injected,
                    ):
                        try:
                            stream_manager.update_steer_event_data(
                                session_id,
                                current_turn.request.message_id,
                                pending.id,
                                {"consumed": True, "dropped": True},
                            )
                        except Exception:
                            logger.warning(
                                "Agent stopped steer drop mark failed session_id=%s steer_id=%s",
                                session_id,
                                pending.id,
                                exc_info=True,
                            )
            except Exception as exc:
                logger.exception(
                    "Agent session dispatch failed session_id=%s", session_id
                )
                channel.emit_error(str(exc) or "Agent turn failed", session_id)
            finally:
                if stream_manager is not None:
                    for message_id in reversed(claimed_message_ids):
                        try:
                            stream_manager.clear_live_run(session_id, message_id)
                        except Exception:
                            logger.exception(
                                "Agent live-run clear failed session_id=%s message_id=%s",
                                session_id,
                                message_id,
                            )
                channel.finish(session_id, resolved_request.message_id)

        asyncio.create_task(dispatch())
        return StreamingResponse(
            _sse_body(
                channel, resolved_request.request_id or resolved_request.message_id
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if stream_manager is not None and replay_resolver is not None:

        @router.get("/sessions/continue-stream/{session_id}")
        async def continue_agent_stream(
            session_id: str,
            request: Request,
            principal: Any = Depends(principal_dependency),
        ):
            message_id = request.query_params.get("message_id", "").strip()
            if not session_id.strip() or not message_id:
                raise HTTPException(
                    status_code=400, detail="session ID and message ID are required"
                )
            try:
                if inspect.iscoroutinefunction(replay_resolver):
                    target = await replay_resolver(principal, session_id, message_id)
                else:
                    target = await asyncio.to_thread(
                        replay_resolver, principal, session_id, message_id
                    )
                    if inspect.isawaitable(target):
                        target = await target
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception(
                    "Agent stream replay resolution failed session_id=%s", session_id
                )
                raise HTTPException(
                    status_code=404, detail="session or message not found"
                ) from exc
            if not isinstance(target, AgentStreamReplayTarget):
                raise HTTPException(
                    status_code=404, detail="session or message not found"
                )
            try:
                events, offset = await asyncio.to_thread(
                    stream_manager.get_events, session_id, message_id, 0
                )
            except Exception as exc:
                logger.exception(
                    "Agent stream replay lookup failed session_id=%s", session_id
                )
                raise HTTPException(
                    status_code=500, detail="could not read stream events"
                ) from exc
            if not events:
                raise HTTPException(status_code=404, detail="no stream events found")
            pending_id = request.query_params.get("resume_pending_id", "")
            if pending_id and not target.is_completed:
                ready = any(
                    (
                        event.type == "agent_query"
                        and event.data.get("resume_pending_id") == pending_id
                    )
                    or (
                        event.type == "run_resumed"
                        and event.data.get("pending_id") == pending_id
                    )
                    for event in events
                )
                if not ready:
                    return JSONResponse(
                        status_code=409,
                        content={
                            "success": False,
                            "error": "The resumed stream is not ready yet",
                        },
                    )
            return StreamingResponse(
                _continue_agent_stream_body(
                    request,
                    stream_manager,
                    session_id,
                    message_id,
                    target.request_id,
                    events,
                    offset,
                ),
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
        raise HTTPException(
            status_code=400, detail="invalid JSON request body"
        ) from exc
    if not isinstance(body, Mapping):
        raise HTTPException(
            status_code=400, detail="request body must be a JSON object"
        )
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


async def _continue_agent_stream_body(
    request: Request,
    stream_manager: StreamManager,
    session_id: str,
    message_id: str,
    request_id: str,
    events: list[StreamEvent],
    offset: int,
):
    last_heartbeat = asyncio.get_running_loop().time()
    current_events = events
    current_offset = offset
    try:
        while True:
            for event in _coalesce_replay_events(current_events):
                yield _encode_stored_event(event, request_id)
            if any(event.type == "complete" for event in current_events):
                return
            if await request.is_disconnected():
                return
            try:
                current_events, new_offset = await asyncio.to_thread(
                    stream_manager.get_events, session_id, message_id, current_offset
                )
            except Exception:
                logger.exception(
                    "Agent stream polling failed session_id=%s", session_id
                )
                return
            current_offset = new_offset
            if not current_events:
                now = asyncio.get_running_loop().time()
                if now - last_heartbeat >= 10:
                    yield _encode_sse(
                        {"response_type": "heartbeat"}, request_id=request_id
                    )
                    last_heartbeat = now
                await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        return


def _coalesce_replay_events(events: list[StreamEvent]) -> list[StreamEvent]:
    if len(events) < 2:
        return events
    output: list[StreamEvent] = []
    for event in events:
        if (
            output
            and event.type in _REPLAY_DELTA_TYPES
            and not event.done
            and output[-1].type == event.type
            and output[-1].id == event.id
            and not output[-1].done
        ):
            previous = output[-1]
            previous.content += event.content
            previous.timestamp = event.timestamp
            previous.data = {**previous.data, **event.data}
        else:
            output.append(
                replace(event, data=dict(event.data))
                if event.type in _REPLAY_DELTA_TYPES and not event.done
                else event
            )
    return output


def _encode_stored_event(event: StreamEvent, request_id: str) -> bytes:
    payload: dict[str, Any] = {
        "id": request_id,
        "response_type": event.type,
        "content": event.content,
        "done": event.done,
    }
    if event.type == "agent_query":
        for field_name in ("session_id", "assistant_message_id"):
            value = event.data.get(field_name)
            if isinstance(value, str):
                payload[field_name] = value
    if event.data:
        payload["data"] = event.data
    if event.usage is not None:
        payload["usage"] = event.usage
    rendered = json.dumps(_jsonable(payload), ensure_ascii=False, separators=(",", ":"))
    return f"id: {request_id}\nevent: message\ndata: {rendered}\n\n".encode("utf-8")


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
    "AgentFollowUpResolver",
    "AgentSessionEventChannel",
    "AgentStreamReplayResolver",
    "AgentStreamReplayTarget",
    "AgentTransportTurn",
    "AgentTurnResolver",
    "MAX_AGENT_REQUEST_BODY_BYTES",
    "create_agent_session_router",
]
