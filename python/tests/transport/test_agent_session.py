from dataclasses import replace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.agent.round_runner import AgentStreamEvent
from rag_agentic.application.agent_turn_service import AgentTurnRequest
from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.stream_manager import (
    MemoryStreamManager,
    StreamEvent,
)
from rag_agentic.models.api import Message
from rag_agentic.transport.agent_session import (
    AgentSessionEventChannel,
    AgentStreamReplayTarget,
    AgentTransportTurn,
    create_agent_session_router,
)


class SessionService:
    def __init__(self):
        self.calls = []

    def run_request(
        self,
        context,
        request,
        *,
        user_content=None,
        user_message=None,
        **engine_options,
    ):
        on_turn_ready = engine_options.get("on_turn_ready")
        if on_turn_ready is not None:
            on_turn_ready(request)
        self.calls.append(
            (context, request, user_content, user_message, engine_options)
        )
        engine_options["on_event"](
            AgentStreamEvent(
                kind="answer",
                content="Streaming answer",
                done=True,
                iteration=2,
                event_id="answer-event",
            )
        )
        return object()


def _turn(session_id="session-agent"):
    return AgentTransportTurn(
        request=AgentTurnRequest(
            messages=(Message(role="user", content="Question"),),
            caller_tenant_id=23,
            session_id=session_id,
            request_id="request-agent",
            message_id="assistant-agent",
        ),
        user_content="Question with metadata",
        engine_options={"runtime_tool_sets": ()},
    )


def test_agent_route_streams_events_and_passes_authorized_turn():
    service = SessionService()
    principal = object()
    resolved = []

    async def resolve(caller, session_id, body):
        resolved.append((caller, session_id, body))
        return _turn(session_id)

    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            service,
            resolve,
            principal_dependency=lambda: principal,
        )
    )

    response = TestClient(app).post(
        "/agent-chat/session-agent",
        json={"query": "question", "tool_names": ["search_knowledge"]},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        "id: request-agent\nevent: message\ndata: "
        '{"id":"request-agent","response_type":"answer",'
        '"content":"Streaming answer","done":true,"data":'
        '{"event_id":"answer-event","iteration":2}}\n\n'
        "id: request-agent\nevent: message\ndata: "
        '{"id":"request-agent","response_type":"complete",'
        '"content":"","done":true,"session_id":"session-agent",'
        '"assistant_message_id":"assistant-agent"}\n\n'
    )
    assert resolved == [
        (
            principal,
            "session-agent",
            {"query": "question", "tool_names": ["search_knowledge"]},
        )
    ]
    assert len(service.calls) == 1
    assert service.calls[0][1].message_id == "assistant-agent"
    assert service.calls[0][2] == "Question with metadata"
    assert service.calls[0][4]["cancellation_event"] is not None


def test_agent_route_rejects_resolver_session_mismatch():
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            SessionService(),
            lambda _principal, _session_id, _body: _turn("other-session"),
            principal_dependency=lambda: object(),
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 404
    assert response.json() == {"detail": "session not found"}


def test_agent_route_rejects_non_object_json():
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            SessionService(),
            lambda _principal, _session_id, _body: _turn(),
            principal_dependency=lambda: object(),
        )
    )

    response = TestClient(app).post(
        "/agent-chat/session-agent",
        content='["query"]',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "request body must be a JSON object"}


def test_agent_route_forwards_prompt_events_bound_by_the_resolver():
    class PromptService:
        emit = None

        def run_request(self, *_args, **_kwargs):
            assert self.emit is not None
            for event_type in (
                "tool_approval_required",
                "tool_approval_resolved",
                "agent_prompt_required",
                "agent_prompt_resolved",
                "mcp_oauth_required",
                "mcp_oauth_resolved",
            ):
                self.emit(
                    {
                        "id": f"{event_type}-1",
                        "type": event_type,
                        "session_id": "session-agent",
                        "metadata": {"assistant_message_id": "assistant-agent"},
                        "data": {"pending_id": event_type, "tool_name": "write_file"},
                    }
                )

    service = PromptService()
    turn = _turn()
    turn = AgentTransportTurn(
        request=turn.request,
        bind_event_sink=lambda emit: setattr(service, "emit", emit),
    )
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            service,
            lambda _principal, _session_id, _body: turn,
            principal_dependency=lambda: object(),
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 200
    for event_type in (
        "tool_approval_required",
        "tool_approval_resolved",
        "agent_prompt_required",
        "agent_prompt_resolved",
        "mcp_oauth_required",
        "mcp_oauth_resolved",
    ):
        assert f'"response_type":"{event_type}"' in response.text
        assert f'"pending_id":"{event_type}"' in response.text
    assert '"content":"MCP tool requires human approval"' in response.text
    assert '"content":"MCP tool approval resolved"' in response.text
    assert '"content":"MCP service requires OAuth authorization"' in response.text
    assert '"content":"MCP OAuth authorization resolved"' in response.text
    assert (
        '"session_id":"session-agent","assistant_message_id":"assistant-agent"'
        in response.text
    )


def test_agent_route_persists_events_and_continue_stream_replays_them():
    service = SessionService()
    streams = MemoryStreamManager()
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            service,
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
            replay_resolver=lambda _principal, _session_id, _message_id: (
                AgentStreamReplayTarget(request_id="request-agent", is_completed=True)
            ),
        )
    )
    client = TestClient(app)

    response = client.post("/agent-chat/session-agent", json={})

    assert response.status_code == 200
    stored, next_offset = streams.get_events("session-agent", "assistant-agent", 0)
    assert [event.type for event in stored] == ["answer", "complete"]
    assert next_offset == 2
    replay = client.get(
        "/sessions/continue-stream/session-agent?message_id=assistant-agent"
    )
    assert replay.status_code == 200
    assert '"response_type":"answer"' in replay.text
    assert '"response_type":"complete"' in replay.text
    assert replay.text.count('"id":"request-agent"') == 2


def test_agent_route_claims_live_run_before_dispatch_and_clears_it_afterward():
    streams = MemoryStreamManager()

    class LiveRunObservingService(SessionService):
        def run_request(self, context, request, **kwargs):
            result = super().run_request(context, request, **kwargs)
            assert streams.get_live_run(request.session_id) == (
                request.message_id,
                request.request_id,
            )
            return result

    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            LiveRunObservingService(),
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 200
    assert streams.get_live_run("session-agent") == ("", "")


def test_agent_route_rejects_a_second_live_run_without_replacing_the_first():
    streams = MemoryStreamManager()
    streams.set_live_run("session-agent", "assistant-active", "request-active")
    service = SessionService()
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            service,
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 409
    assert not service.calls
    assert streams.get_live_run("session-agent") == (
        "assistant-active",
        "request-active",
    )


def test_agent_route_hands_unconsumed_steer_to_a_persisted_follow_up_run():
    class Messages:
        def __init__(self):
            self.rows = {}

        def create_message(self, message):
            saved = replace(message, id=message.id or f"row-{len(self.rows) + 1}")
            self.rows[saved.id] = saved
            return saved

        def delete_message(self, _session_id, message_id):
            return self.rows.pop(message_id, None) is not None

    class FailOnceCarryOverStreams(MemoryStreamManager):
        def __init__(self):
            super().__init__()
            self.failed_carry_over = False

        def append_steer_events(self, session_id, message_id, events):
            if message_id == "assistant-follow-up" and not self.failed_carry_over:
                self.failed_carry_over = True
                raise RuntimeError("temporary stream write failure")
            return super().append_steer_events(session_id, message_id, events)

    streams = FailOnceCarryOverStreams()
    messages = Messages()

    class FollowUpService:
        def __init__(self):
            self.requests = []
            self.carried_messages = []

        def run_request(
            self,
            _context,
            request,
            *,
            user_content=None,
            user_message=None,
            on_event,
            **engine_options,
        ):
            saved_user = messages.create_message(
                user_message
                or ConversationMessage(
                    "",
                    request.session_id,
                    "user",
                    user_content or "",
                    request_id=request.request_id,
                )
            )
            saved_assistant = messages.create_message(
                ConversationMessage(
                    request.message_id,
                    request.session_id,
                    "assistant",
                    "",
                    request_id=request.request_id,
                )
            )
            prepared = replace(
                request,
                message_id=saved_assistant.id,
                user_message_id=saved_user.id,
            )
            try:
                engine_options["on_turn_ready"](prepared)
            except Exception:
                messages.delete_message(request.session_id, saved_assistant.id)
                messages.delete_message(request.session_id, saved_user.id)
                raise
            self.requests.append((prepared, user_content, user_message))
            on_event(
                AgentStreamEvent(
                    kind="answer", content="done", done=True, event_id="answer"
                )
            )
            if len(self.requests) == 1:
                streams.append_steer_events(
                    request.session_id,
                    request.message_id,
                    [
                        StreamEvent(
                            id="steer-first",
                            type="steer",
                            content="first queued ask",
                            done=True,
                            data={"delivery": "after", "channel": "web"},
                        ),
                        StreamEvent(
                            id="steer-carry",
                            type="steer",
                            content="second queued ask",
                            done=True,
                            data={"delivery": "after", "channel": "api"},
                        ),
                    ],
                )
            else:
                sink = engine_options["steer_sink"]
                streams.update_steer_event_data(
                    request.session_id,
                    request.message_id,
                    "steer-carry",
                    {"delivery": "inject"},
                )
                pending, _offset = sink.poll_steer(
                    request.session_id, request.message_id, 0
                )
                self.carried_messages.extend(item["id"] for item in pending)
                sink.persist_steer_message(
                    request.session_id,
                    request.message_id,
                    "steer-carry",
                    "second queued ask",
                    None,
                    "api",
                )

    service = FollowUpService()

    resolved_follow_ups = []

    def resolve_follow_up(_principal, previous, event):
        resolved_follow_ups.append(event.id)
        return AgentTransportTurn(
            request=replace(
                previous,
                messages=(Message(role="user", content=event.content),),
                message_id="assistant-follow-up",
                request_id="temporary-follow-up-id",
            ),
        )

    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            service,
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
            message_repository=messages,
            follow_up_resolver=resolve_follow_up,
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 200
    assert len(service.requests) == 2
    assert resolved_follow_ups == ["steer-first", "steer-first"]
    first, second = service.requests
    assert first[0].message_id == "assistant-agent"
    assert second[0].message_id == "assistant-follow-up"
    assert second[1] == "first queued ask"
    assert second[2].content == "first queued ask"
    assert second[2].channel == "web"
    assert service.carried_messages == ["steer-carry"]
    old_events, _ = streams.get_steer_events("session-agent", "assistant-agent", 0)
    assert [event.data["consumed"] for event in old_events] == [True, True]
    assert old_events[0].data["user_message_id"] == second[0].user_message_id
    assert messages.rows[second[0].user_message_id].content == "first queued ask"
    assert streams.get_live_run("session-agent") == ("", "")


def test_agent_route_leaves_backlog_pending_when_follow_up_resolution_fails():
    streams = MemoryStreamManager()

    class BacklogService(SessionService):
        def run_request(self, context, request, **kwargs):
            result = super().run_request(context, request, **kwargs)
            streams.append_steer_events(
                request.session_id,
                request.message_id,
                [
                    StreamEvent(
                        id="steer-pending",
                        type="steer",
                        content="continue this work",
                        done=True,
                        data={"delivery": "after"},
                    )
                ],
            )
            return result

    def fail_follow_up(_principal, _previous, _event):
        attempts.append("resolve")
        raise RuntimeError("authorization lookup failed")

    attempts = []
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            BacklogService(),
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
            follow_up_resolver=fail_follow_up,
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 200
    assert '"response_type":"error"' in response.text
    assert attempts == ["resolve", "resolve"]
    events, _offset = streams.get_steer_events("session-agent", "assistant-agent", 0)
    assert len(events) == 1
    assert events[0].data.get("consumed") is not True
    assert streams.get_live_run("session-agent") == ("", "")


def test_continue_stream_rejects_missing_stream_and_checks_resume_readiness():
    streams = MemoryStreamManager()
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            SessionService(),
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
            replay_resolver=lambda _principal, _session_id, _message_id: (
                AgentStreamReplayTarget(request_id="request-agent", is_completed=False)
            ),
        )
    )
    client = TestClient(app)

    missing = client.get(
        "/sessions/continue-stream/session-agent?message_id=assistant-agent"
    )
    assert missing.status_code == 404

    streams.append_event(
        "session-agent",
        "assistant-agent",
        StreamEvent(
            id="query", type="agent_query", data={"resume_pending_id": "pending-1"}
        ),
    )
    streams.append_event(
        "session-agent",
        "assistant-agent",
        StreamEvent(id="complete", type="complete", done=True),
    )
    not_ready = client.get(
        "/sessions/continue-stream/session-agent?message_id=assistant-agent&resume_pending_id=pending-2"
    )
    assert not_ready.status_code == 409
    ready = client.get(
        "/sessions/continue-stream/session-agent?message_id=assistant-agent&resume_pending_id=pending-1"
    )
    assert ready.status_code == 200
    assert '"response_type":"agent_query"' in ready.text


def test_continue_stream_coalesces_replay_chunks_without_mutating_stored_events():
    streams = MemoryStreamManager()
    for event in (
        StreamEvent(id="answer-1", type="answer", content="first ", data={"part": 1}),
        StreamEvent(id="answer-1", type="answer", content="second", data={"part": 2}),
        StreamEvent(id="complete", type="complete", done=True),
    ):
        streams.append_event("session-agent", "assistant-agent", event)
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            SessionService(),
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
            replay_resolver=lambda _principal, _session_id, _message_id: (
                AgentStreamReplayTarget(request_id="request-agent", is_completed=True)
            ),
        )
    )

    response = TestClient(app).get(
        "/sessions/continue-stream/session-agent?message_id=assistant-agent"
    )

    assert response.status_code == 200
    assert '"content":"first second"' in response.text
    assert '"data":{"part":2}' in response.text
    stored, _ = streams.get_events("session-agent", "assistant-agent", 0)
    assert [event.content for event in stored[:2]] == ["first ", "second"]
    assert [event.data for event in stored[:2]] == [{"part": 1}, {"part": 2}]


def test_agent_route_injects_stream_steer_sink_when_message_repository_is_available():
    class Messages:
        def __init__(self):
            self.created = []

        def create_message(self, message):
            from dataclasses import replace

            saved = replace(message, id=f"user-{len(self.created) + 1}")
            self.created.append(saved)
            return saved

        def delete_message(self, _session_id, _message_id):
            return True

    class SteeringService(SessionService):
        def run_request(
            self,
            context,
            request,
            *,
            user_content=None,
            user_message=None,
            **engine_options,
        ):
            streams.append_steer_events(
                request.session_id,
                request.message_id,
                [
                    StreamEvent(
                        id="steer-1", type="steer", content="add evidence", done=True
                    )
                ],
            )
            sink = engine_options["steer_sink"]
            events, _ = sink.poll_steer(request.session_id, request.message_id, 0)
            assert events[0]["id"] == "steer-1"
            assert (
                sink.persist_steer_message(
                    request.session_id,
                    request.message_id,
                    "steer-1",
                    "add evidence",
                    None,
                    "web",
                )
                == "user-1"
            )
            super().run_request(
                context,
                request,
                user_content=user_content,
                user_message=user_message,
                **{
                    key: value
                    for key, value in engine_options.items()
                    if key != "steer_sink"
                },
            )

    streams = MemoryStreamManager()
    messages = Messages()
    app = FastAPI()
    app.include_router(
        create_agent_session_router(
            SteeringService(),
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
            stream_manager=streams,
            message_repository=messages,
        )
    )

    response = TestClient(app).post("/agent-chat/session-agent", json={})

    assert response.status_code == 200
    assert len(messages.created) == 1
    assert messages.created[0].request_id == "request-agent"
    stored, _ = streams.get_steer_events("session-agent", "assistant-agent", 0)
    assert stored[0].data["consumed"] is True
    assert stored[0].data["user_message_id"] == "user-1"


def test_agent_event_channel_maps_resets_to_replace_progress_events():
    channel = AgentSessionEventChannel()
    assert channel.emit(
        AgentStreamEvent(kind="answer_reset", iteration=3, event_id="answer-event")
    )

    event = channel.next_event()

    assert event is not None
    assert event["response_type"] == "progress"
    assert event["data"] == {
        "event_id": "answer-event",
        "iteration": 3,
        "replace": True,
    }
    assert channel.emit(
        AgentStreamEvent(
            kind="tool_call",
            content="Calling tool: search",
            event_id="call-1-tool-hint",
            data={"tool_call_id": "call-1", "tool_name": "search"},
        )
    )
    assert channel.emit(
        AgentStreamEvent(
            kind="tool_result",
            content="Found result",
            event_id="call-1-tool-result",
            data={"tool_call_id": "call-1", "success": True},
        )
    )
    call_event = channel.next_event()
    result_event = channel.next_event()
    assert call_event is not None and call_event["response_type"] == "tool_call"
    assert result_event is not None and result_event["response_type"] == "tool_result"
    channel.close()


def test_agent_event_channel_forwards_reflection_and_agent_metadata_events():
    channel = AgentSessionEventChannel()
    for event_type in (
        "reflection",
        "references",
        "memory_recalled",
        "session_title",
        "agent_query",
        "run_suspended",
        "run_resumed",
        "artifacts_pending",
        "install_output",
        "install_prompt",
        "command_output",
        "work_started",
        "work_event",
        "work_finished",
        "steer",
    ):
        assert channel.emit_host_event(
            {"type": event_type, "data": {"kind": event_type}}
        )

    events = [channel.next_event() for _ in range(15)]
    assert [event["response_type"] for event in events if event is not None] == [
        "reflection",
        "references",
        "memory_recalled",
        "session_title",
        "agent_query",
        "run_suspended",
        "run_resumed",
        "artifacts_pending",
        "install_output",
        "install_prompt",
        "command_output",
        "work_started",
        "work_event",
        "work_finished",
        "steer",
    ]
    channel.close()
