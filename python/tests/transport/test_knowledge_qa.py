from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_model_selection import ChatModelRequestPolicy
from rag_agentic.application.knowledge_qa_request import KnowledgeQASetupRequest
from rag_agentic.application.knowledge_scope_resolution import KnowledgeScopeRequest
from rag_agentic.transport.knowledge_qa import (
    KnowledgeQAEventChannel,
    KnowledgeQATransportTurn,
    _encode_sse,
    create_knowledge_qa_router,
)


class SessionService:
    def __init__(self):
        self.calls = []

    def run_request(
        self,
        context,
        request,
        settings,
        dependencies,
        *,
        user_content=None,
        user_message=None,
    ):
        self.calls.append((context, request, settings, dependencies, user_content, user_message))
        request.event_bus.emit(
            ChatCompletionStreamEvent(
                id="event-1",
                type="final_answer",
                session_id=request.session_id,
                content="Answer",
                done=True,
                truncated=True,
                data={"no_replay": True},
            )
        )
        return SimpleNamespace(plugin_error=None)


class EmptySessionService:
    def run_request(self, *_args, **_kwargs):
        return SimpleNamespace(plugin_error=None)


def _turn(session_id="session-1"):
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(session_tenant_id=17),
        model_policy=ChatModelRequestPolicy(request_model_id="model-1"),
        session_id=session_id,
        request_id="request-1",
        session_tenant_id=17,
        session_owner_id="owner-1",
        query="question",
    )
    return KnowledgeQATransportTurn(
        request=request,
        settings=object(),
        dependencies=object(),
        user_content="question with metadata",
    )


def test_knowledge_qa_route_streams_sse_and_passes_authorized_turn():
    service = SessionService()
    principal = object()
    seen = []

    async def resolve(caller, session_id, body):
        seen.append((caller, session_id, body))
        return _turn(session_id)

    app = FastAPI()
    app.include_router(
        create_knowledge_qa_router(
            service,
            resolve,
            principal_dependency=lambda: principal,
        )
    )

    response = TestClient(app).post(
        "/knowledge-chat/session-1",
        json={"query": "question", "web_search": False},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'id: request-1\nevent: message\ndata: '
        '{"id":"request-1","response_type":"answer",'
        '"content":"Answer","done":true,"data":'
        '{"event_id":"event-1","truncated":true}}\n\n'
        'id: request-1\nevent: message\ndata: '
        '{"id":"request-1","response_type":"complete","content":"","done":true}\n\n'
    )
    assert seen == [(principal, "session-1", {"query": "question", "web_search": False})]
    assert len(service.calls) == 1
    assert service.calls[0][1].cancellation_event is not None
    assert service.calls[0][4] == "question with metadata"


def test_knowledge_qa_route_rejects_resolver_session_mismatch():
    app = FastAPI()
    app.include_router(
        create_knowledge_qa_router(
            SessionService(),
            lambda _principal, _session_id, _body: _turn("other-session"),
            principal_dependency=lambda: object(),
        )
    )

    response = TestClient(app).post("/knowledge-chat/session-1", json={})

    assert response.status_code == 404
    assert response.json() == {"detail": "session not found"}


def test_knowledge_qa_route_rejects_non_object_json():
    app = FastAPI()
    app.include_router(
        create_knowledge_qa_router(
            SessionService(),
            lambda _principal, _session_id, _body: _turn(),
            principal_dependency=lambda: object(),
        )
    )

    response = TestClient(app).post(
        "/knowledge-chat/session-1",
        content='["query"]',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "request body must be a JSON object"}


def test_knowledge_qa_route_closes_when_service_emits_no_events():
    app = FastAPI()
    app.include_router(
        create_knowledge_qa_router(
            EmptySessionService(),
            lambda _principal, session_id, _body: _turn(session_id),
            principal_dependency=lambda: object(),
        )
    )

    response = TestClient(app).post("/knowledge-chat/session-1", json={})

    assert response.status_code == 200
    assert response.text == (
        'id: request-1\nevent: message\ndata: '
        '{"id":"request-1","response_type":"complete","content":"","done":true}\n\n'
    )


def test_event_channel_close_wakes_a_waiting_consumer():
    channel = KnowledgeQAEventChannel()
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiting = executor.submit(channel.next_event)
        channel.close()
        assert waiting.result(timeout=1) is None


def test_mapping_event_keeps_stream_response_fields_and_nested_data():
    payload = _encode_sse(
        {
            "id": "answer-event",
            "response_type": "answer",
            "content": "partial",
            "done": True,
            "finish_reason": "length",
            "data": {"truncated": True, "no_replay": True},
        },
        request_id="request-1",
    )

    assert payload == (
        b'id: request-1\nevent: message\ndata: '
        b'{"id":"request-1","response_type":"answer","content":"partial",'
        b'"done":true,"finish_reason":"length","data":'
        b'{"truncated":true,"event_id":"answer-event"}}\n\n'
    )
