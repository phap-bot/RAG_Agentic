from threading import Event

import pytest

from rag_agentic.agent.page_action_gate import PageActionResult
from rag_agentic.agent.page_navigation_tools import (
    TOOL_OPEN_PAGE,
    TOOL_VIEW_PAGE,
    OpenPageToolContext,
    TargetRead,
    bind_page_navigation_tools,
)
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.page_action import PageActionPromptResponse


def call_context(call_id="call-1", *, message_id="message-1", cancellation_event=None):
    return ToolCallContext(
        tool_call_id=call_id,
        iteration=0,
        session_id="session-1",
        message_id=message_id,
        cancellation_event=cancellation_event,
    )


class FakePageGate:
    def __init__(self, result=None, error=None):
        self.result = result or PageActionResult(
            answered=True,
            response=PageActionPromptResponse(location="Settings / General", snapshot='select "Font" = "System"'),
        )
        self.error = error
        self.requests = []

    def request_page_action(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.result


def reader_fixture():
    calls = []
    responses = {
        ("knowledge_base.get", "kb-1"): {"name": "Handbook"},
        ("knowledge.get", "doc-1"): {"knowledge_base_id": "kb-1", "title": "Leave policy"},
        ("knowledge.get", "doc-other"): {"knowledge_base_id": "kb-2", "title": "Other"},
        ("wiki.get_page", "leave"): {"title": "Leave"},
        ("agent.get", "agent-1"): {"name": "Support bot"},
        ("model.get", "m-1"): {"display_name": "Qwen"},
        ("mcp_service.get", "mcp-1"): {"name": "Jira"},
        ("automation.get", "auto-1"): {"name": "Morning digest"},
    }

    def read(operation, params):
        calls.append((operation, dict(params)))
        lookup_key = {
            "knowledge_base.get": "knowledge_base_id", "knowledge.get": "knowledge_id", "wiki.get_page": "slug",
            "agent.get": "agent_id", "model.get": "model_id", "mcp_service.get": "mcp_service_id",
            "automation.get": "automation_id",
        }[operation]
        value = params[lookup_key]
        return responses[(operation, value)]

    return read, calls


def test_checked_page_links_resolve_names_and_read_targets_as_user():
    read, calls = reader_fixture()
    tools = bind_page_navigation_tools(None, OpenPageToolContext(tenant_id=7, user_id="u1", session_id="s1", read_target=read))

    cases = [
        ({"page": "knowledge_base", "knowledge_base_id": "kb-1", "knowledge_id": "doc-1"},
         {"page": "knowledge_base", "label": "Handbook", "detail": "Leave policy", "knowledge_id": "doc-1"}),
        ({"page": "wiki", "knowledge_base_id": "kb-1", "wiki_slug": "leave"},
         {"page": "wiki", "label": "Handbook", "detail": "Leave", "wiki_slug": "leave"}),
        ({"page": "agent_editor", "agent_id": "agent-1", "section": "knowledge"},
         {"page": "agent_editor", "label": "Support bot", "section": "knowledge"}),
        ({"page": "settings_models", "model_id": "m-1"},
         {"page": "settings_models", "label": "Models", "detail": "Qwen", "model_id": "m-1"}),
        ({"page": "mcp_services", "mcp_service_id": "mcp-1"},
         {"page": "mcp_services", "detail": "Jira", "mcp_service_id": "mcp-1"}),
        ({"page": "settings", "section": "system-global", "panel": "users"},
         {"page": "settings", "detail": "System Settings / User management", "section": "system-global", "panel": "users"}),
        ({"page": "toolbox", "section": "skills"},
         {"page": "toolbox", "label": "Toolbox", "detail": "Skill Management"}),
        ({"page": "agents"}, {"page": "agents", "label": "Agents"}),
        ({"page": "knowledge_bases"}, {"page": "knowledge_bases", "label": "Knowledge bases"}),
        ({"page": "organizations"}, {"page": "organizations", "label": "Shared spaces"}),
        ({"page": "automations", "automation_id": "auto-1"},
         {"page": "automations", "label": "Automations", "detail": "Morning digest"}),
    ]
    for args, expected in cases:
        result = tools.handlers[TOOL_OPEN_PAGE].execute_with_context(args, call_context())
        assert result.success is True, result.error
        assert "Nothing was opened or saved" in result.output
        for key, value in expected.items():
            assert result.data[key] == value

    assert len(calls) == 8
    assert all(params for _, params in calls)
    assert all("api_key" not in str(params) for _, params in calls)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"page": "knowledge_base"}, "knowledge_base_id is required"),
        ({"page": "agent_editor", "agent_id": "agent-1", "section": "danger"}, "section must be one of"),
        ({"page": "settings", "section": "knowledge"}, "section for page settings must be one of"),
        ({"page": "settings", "section": "members", "panel": "users"}, "panel applies only"),
        ({"page": "settings", "section": "system-global", "panel": "billing"}, "panel must be one of"),
        ({"page": "agents", "agent_id": "agent-1"}, "does not apply"),
        ({"page": "unknown"}, "page must be one of"),
        ({"page": "settings_models", "model_id": "m-1", "model_draft": {"type": "chat"}}, "not both"),
        ({"page": "mcp_services", "mcp_service_draft": {"name": "x", "transport_type": "stdio", "url": "https://a.test"}}, "stdio"),
        ({"page": "settings_models", "model_draft": {"type": "chat", "api_key": "secret"}}, "take no API keys"),
        ({"page": "settings_models", "model_draft": {"type": "chat", "base_url": "file:///etc/passwd"}}, "http(s) URL"),
        ({"page": "mcp_services", "mcp_service_draft": {"name": "x", "transport_type": "sse", "url": "https://user:pw@a.test"}}, "user name or password"),
        ({"page": "mcp_services", "mcp_service_draft": {"name": "x", "transport_type": "sse", "url": "https://a.test", "api_key_header": "X-Key"}}, "api_key only"),
        ({"page": "agents", "unexpected": True}, "unknown field"),
    ],
)
def test_invalid_or_unsafe_page_links_fail_before_reading(args, message):
    read, calls = reader_fixture()
    tools = bind_page_navigation_tools(None, OpenPageToolContext(tenant_id=7, user_id="u1", session_id="s1", read_target=read))
    result = tools.handlers[TOOL_OPEN_PAGE].execute_with_context(args, call_context())
    assert result.success is False
    assert message in result.error
    assert calls == []


def test_document_scope_admin_role_and_target_visibility_are_enforced():
    read, calls = reader_fixture()
    tools = bind_page_navigation_tools(None, OpenPageToolContext(
        tenant_id=7, user_id="u1", session_id="s1", read_target=read,
        enforce_admin_role=True, is_admin=False,
    ))
    for args in (
        {"page": "settings_models", "model_draft": {"type": "chat"}},
        {"page": "mcp_services", "mcp_service_id": "mcp-1"},
    ):
        result = tools.handlers[TOOL_OPEN_PAGE].execute_with_context(args, call_context())
        assert result.success is False
        assert "only workspace admins" in result.error
    assert calls == []

    wrong_base = tools.handlers[TOOL_OPEN_PAGE].execute_with_context(
        {"page": "knowledge_base", "knowledge_base_id": "kb-1", "knowledge_id": "doc-other"}, call_context(),
    )
    assert wrong_base.success is False
    assert "not a document of that knowledge base" in wrong_base.error

    invisible = bind_page_navigation_tools(None, OpenPageToolContext(
        tenant_id=7, user_id="u1", session_id="s1",
        read_target=lambda *_: TargetRead(status=404, error_message="not found"),
    )).handlers[TOOL_OPEN_PAGE].execute_with_context(
        {"page": "agent_editor", "agent_id": "private-agent"}, call_context(),
    )
    assert invisible.success is False
    assert "not visible to the user (agent.get, HTTP 404)" in invisible.error


def test_drafts_are_trimmed_limited_and_never_read_or_include_credentials():
    tools = bind_page_navigation_tools(None, OpenPageToolContext(tenant_id=1, user_id="u", session_id="s"))
    model = tools.handlers[TOOL_OPEN_PAGE].execute_with_context(
        {"page": "settings_models", "model_draft": {"type": " chat ", "model_name": " qwen "}}, call_context(),
    )
    assert model.success is True
    assert model.data["detail"] == "New model: qwen"
    assert model.data["model_draft"] == {"type": "chat", "model_name": "qwen"}

    service = tools.handlers[TOOL_OPEN_PAGE].execute_with_context(
        {"page": "mcp_services", "mcp_service_draft": {
            "name": " Jira ", "transport_type": " http-streamable ", "url": " https://mcp.test/mcp ",
            "auth_type": "api_key", "api_key_header": "X-Jira-Key",
        }},
        call_context(),
    )
    assert service.success is True
    assert service.data["detail"] == "New service: Jira"
    assert service.data["mcp_service_draft"]["url"] == "https://mcp.test/mcp"
    assert "api_key" not in service.data["mcp_service_draft"]


def test_view_page_navigates_with_checked_target_and_returns_quoted_snapshot():
    read, _ = reader_fixture()
    gate = FakePageGate()
    events = []
    cancellation = Event()
    tools = bind_page_navigation_tools(gate, OpenPageToolContext(
        tenant_id=7, user_id="u1", session_id="s1", read_target=read,
        attended=True, emit=events.append, request_id="request-1",
    ))
    result = tools.handlers[TOOL_VIEW_PAGE].execute_with_context(
        {"page": "agent_editor", "agent_id": "agent-1", "section": "tools"},
        call_context("view-call", message_id="assistant-message", cancellation_event=cancellation),
    )

    assert result.success is True
    assert result.data["navigated"] is True
    assert "Opened Support bot" in result.output
    assert 'select "Font" = "System"' in result.output
    request = gate.requests[0]
    assert request.action.to_wire() == {
        "action": "navigate", "target": {"page": "agent_editor", "agent_id": "agent-1", "section": "tools"},
    }
    assert (request.tenant_id, request.user_id, request.session_id) == (7, "u1", "session-1")
    assert request.assistant_message_id == "assistant-message"
    assert request.request_id == "request-1"
    assert request.tool_call_id == "view-call"
    assert request.cancellation_event is cancellation


@pytest.mark.parametrize(
    ("gate", "context", "message"),
    [
        (FakePageGate(PageActionResult(reason="the page did not respond", timed_out=True)), OpenPageToolContext(tenant_id=1, user_id="u", session_id="s", attended=True, emit=lambda _: None), "did not answer"),
        (FakePageGate(PageActionResult(answered=True, response=PageActionPromptResponse(declined=True))), OpenPageToolContext(tenant_id=1, user_id="u", session_id="s", attended=True, emit=lambda _: None), "could not be opened"),
        (FakePageGate(PageActionResult(answered=True, response=PageActionPromptResponse(stayed=True))), OpenPageToolContext(tenant_id=1, user_id="u", session_id="s", attended=True, emit=lambda _: None), "unsaved changes"),
        (FakePageGate(error=RuntimeError("broker down")), OpenPageToolContext(tenant_id=1, user_id="u", session_id="s", attended=True, emit=lambda _: None), "broker down"),
    ],
)
def test_view_page_failure_still_offers_checked_link(gate, context, message):
    tools = bind_page_navigation_tools(gate, context)
    result = tools.handlers[TOOL_VIEW_PAGE].execute_with_context({"page": "settings"}, call_context())
    assert result.success is True
    assert message in result.output
    assert "button to open Settings" in result.output
    assert result.data.get("navigated") is None


def test_view_schema_removes_drafts_note_and_rejects_them_at_runtime():
    tools = bind_page_navigation_tools(FakePageGate(), OpenPageToolContext(tenant_id=1, user_id="u", session_id="s"))
    definitions = {item.function.name: item.function.parameters for item in tools.definitions}
    assert set(tools.handlers) == {TOOL_OPEN_PAGE, TOOL_VIEW_PAGE}
    assert "note" not in definitions[TOOL_VIEW_PAGE]["properties"]
    assert "model_draft" not in definitions[TOOL_VIEW_PAGE]["properties"]
    assert "mcp_service_draft" not in definitions[TOOL_VIEW_PAGE]["properties"]
    for args in (
        {"page": "settings_models", "model_draft": {"type": "chat"}},
        {"page": "settings", "note": "open this"},
    ):
        result = tools.handlers[TOOL_VIEW_PAGE].execute_with_context(args, call_context())
        assert result.success is False
        assert "takes no draft or note" in result.error


def test_view_page_is_not_registered_without_a_browser_actor():
    tools = bind_page_navigation_tools(None, OpenPageToolContext(tenant_id=1, user_id="u", session_id="s"))
    assert set(tools.handlers) == {TOOL_OPEN_PAGE}
    assert [tool.function.name for tool in tools.definitions] == [TOOL_OPEN_PAGE]


def test_chinese_page_labels_use_context_language():
    tools = bind_page_navigation_tools(None, OpenPageToolContext(
        tenant_id=1, user_id="u", session_id="s", language="zh-CN",
    ))
    result = tools.handlers[TOOL_OPEN_PAGE].execute_with_context({"page": "settings"}, call_context())
    assert result.data["label"] == "设置"
