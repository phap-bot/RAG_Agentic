from dataclasses import dataclass
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.agent_steer_service import AgentSteerService
from rag_agentic.application.stream_manager import MemoryStreamManager
from rag_agentic.transport.agent_steer import create_agent_steer_router


@dataclass
class Session:
    kind: str = ""


@dataclass
class Message:
    is_completed: bool = False
    run_state: str = ""


class Sessions:
    def get_owned_session(self, principal, session_id):
        assert principal == "authorized-user"
        assert session_id == "session-1"
        return Session()


class Messages:
    def get_message(self, session_id, message_id):
        return Message()


def _client():
    streams = MemoryStreamManager()
    streams.set_live_run("session-1", "assistant-1", "request-1")
    service = AgentSteerService(streams, Sessions(), Messages())
    app = FastAPI()
    app.include_router(
        create_agent_steer_router(
            service, principal_dependency=lambda: "authorized-user"
        )
    )
    return TestClient(app), streams


def test_steer_http_routes_submit_list_promote_and_delete():
    client, _streams = _client()
    steer_id = str(uuid4())

    submitted = client.post(
        "/sessions/session-1/steer",
        json={"query": "follow up", "steer_id": steer_id, "delivery": "after"},
    )
    assert submitted.status_code == 200
    assert submitted.json()["status"] == "queued"
    assert submitted.json()["assistant_message_id"] == "assistant-1"

    listed = client.get("/sessions/session-1/steer")
    assert listed.status_code == 200
    assert listed.json()["items"] == [
        {
            "steer_id": steer_id,
            "content": "follow up",
            "delivery": "after",
            "mentioned_items": [],
        }
    ]

    promoted = client.post(f"/sessions/session-1/steer/{steer_id}/inject", json={})
    assert promoted.status_code == 200
    assert promoted.json()["delivery"] == "inject"

    deleted = client.delete(f"/sessions/session-1/steer/{steer_id}")
    assert deleted.status_code == 200
    assert deleted.json()["removed"] is True


def test_steer_http_routes_validate_body_and_surface_domain_status_codes():
    client, _streams = _client()

    invalid_json = client.post(
        "/sessions/session-1/steer",
        content="{",
        headers={"content-type": "application/json"},
    )
    assert invalid_json.status_code == 400
    assert invalid_json.json()["detail"] == "invalid JSON request body"

    invalid_body = client.post("/sessions/session-1/steer", json=["bad"])
    assert invalid_body.status_code == 400
    invalid_delivery = client.post(
        "/sessions/session-1/steer", json={"query": "hello", "delivery": "later"}
    )
    assert invalid_delivery.status_code == 400


def test_steer_http_routes_reject_unauthorized_session_lookup():
    class MissingSession:
        def get_owned_session(self, principal, session_id):
            raise RuntimeError("not owner")

    streams = MemoryStreamManager()
    service = AgentSteerService(streams, MissingSession(), Messages())
    app = FastAPI()
    app.include_router(
        create_agent_steer_router(service, principal_dependency=lambda: "other-user")
    )
    response = TestClient(app).get("/sessions/session-1/steer")
    assert response.status_code == 404
