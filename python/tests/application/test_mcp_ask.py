from __future__ import annotations

import pytest

from rag_agentic.application.mcp_ask import (
    AskEndpoint,
    AskExecution,
    AskReference,
    AskSession,
    MCPAskService,
)


class Agents:
    def __init__(self, *, allowed: bool = True) -> None:
        self.allowed = allowed
        self.lookups: list[tuple[int, str]] = []

    def get_endpoint_agent(self, tenant_id: int, agent_id: str):
        self.lookups.append((tenant_id, agent_id))
        return {"id": agent_id, "config": {"kb_selection_mode": "none"}}

    def is_endpoint_agent_allowed(self, agent, tenant_id: int) -> bool:
        return self.allowed


class Knowledge:
    def __init__(self) -> None:
        self.selected: list[tuple[str, ...]] = []
        self.allowed_calls = 0

    def select_knowledge_bases(self, endpoint, selectors):
        self.selected.append(tuple(selectors))
        return ["resolved-kb"]

    def allowed_knowledge_bases(self, endpoint):
        self.allowed_calls += 1
        return ["endpoint-kb"]


class Sessions:
    def __init__(self) -> None:
        self.records: dict[str, AskSession] = {}
        self.created: list[tuple[int, str, str, str]] = []

    def endpoint_owner_id(self, tenant_id: int, endpoint_id: str) -> str:
        return f"mcp:{tenant_id}:{endpoint_id}"

    def get_session(self, tenant_id: int, session_id: str):
        return self.records.get(session_id)

    def create_session(self, tenant_id, title, description, owner_id):
        self.created.append((tenant_id, title, description, owner_id))
        session = AskSession("new-session", tenant_id, owner_id)
        self.records[session.id] = session
        return session


class Runner:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        return AskExecution(
            "The answer.",
            (AskReference("kb-1", "Docs", "chunk-1", 0.8, "An excerpt"),),
        )


def make_service(*, agent_allowed: bool = True):
    agents, knowledge, sessions, runner = Agents(allowed=agent_allowed), Knowledge(), Sessions(), Runner()
    return MCPAskService(agents, knowledge, sessions, runner), agents, knowledge, sessions, runner


def test_ask_uses_endpoint_agent_fallback_scope_and_disables_web_search():
    service, agents, knowledge, sessions, runner = make_service()
    response = service.ask(AskEndpoint(4, "ep-1", "Docs"), "  What changed?  ")

    assert agents.lookups == [(4, "builtin-quick-answer")]
    assert knowledge.allowed_calls == 1
    assert sessions.created == [
        (4, "What changed?", "MCP endpoint Docs", "mcp:4:ep-1")
    ]
    assert runner.calls[0]["question"] == "What changed?"
    assert runner.calls[0]["knowledge_base_ids"] == ("endpoint-kb",)
    assert runner.calls[0]["web_search_enabled"] is False
    assert response.structured_content()["session_id"] == "new-session"
    assert "[1] Docs (document kb-1)" in response.text_content()


def test_explicit_knowledge_selectors_take_precedence_over_endpoint_defaults():
    service, _, knowledge, _, runner = make_service()
    endpoint = AskEndpoint(4, "ep-1", "Docs", knowledge_base_ids=("endpoint-kb",), restrict_knowledge_bases=True)

    service.ask(endpoint, "question", knowledge_base_ids=("  Finance  ", ""))

    assert knowledge.selected == [("Finance",)]
    assert knowledge.allowed_calls == 0
    assert runner.calls[0]["knowledge_base_ids"] == ("resolved-kb",)


def test_follow_up_session_must_belong_to_this_endpoint():
    service, _, _, sessions, runner = make_service()
    sessions.records["foreign"] = AskSession("foreign", 4, "mcp:4:other-endpoint")

    with pytest.raises(ValueError, match="was not found on this endpoint"):
        service.ask(AskEndpoint(4, "ep-1", "Docs"), "question", session_id="foreign")

    assert runner.calls == []


def test_agent_not_allowed_by_endpoint_is_rejected_before_session_creation():
    service, _, _, sessions, runner = make_service(agent_allowed=False)

    with pytest.raises(ValueError, match="not available"):
        service.ask(AskEndpoint(4, "ep-1", "Docs"), "question")

    assert sessions.created == []
    assert runner.calls == []


def test_question_is_required_before_any_access_port_is_called():
    service, agents, _, sessions, runner = make_service()

    with pytest.raises(ValueError, match="question is required"):
        service.ask(AskEndpoint(4, "ep-1", "Docs"), " \n ")

    assert agents.lookups == []
    assert sessions.created == []
    assert runner.calls == []


def test_session_title_is_limited_by_unicode_code_points():
    service, _, _, sessions, _ = make_service()
    question = "🙂" * 61

    service.ask(AskEndpoint(4, "ep-1", "Docs"), question)

    assert sessions.created[0][1] == "🙂" * 60
