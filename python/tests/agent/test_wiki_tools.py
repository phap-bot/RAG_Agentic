from rag_agentic.agent.engine import AgentLoop
from rag_agentic.agent.round_runner import AgentRoundRunner, ToolCallContext
from rag_agentic.agent.wiki_scope import WikiSearchTarget
from rag_agentic.agent.wiki_tools import bind_wiki_tools_from_targets
from rag_agentic.models.api import FunctionCall, LLMToolCall, Message
from rag_agentic.models.stream import ResponseType, StreamResponse


class WikiAgentServiceStub:
    def __init__(self):
        self.read_calls = []

    def search_pages(self, knowledge_base_id, pattern, limit):
        if knowledge_base_id == "kb-2" and pattern == "needle":
            return [{
                "knowledge_base_id": "kb-2",
                "slug": "shared/page",
                "title": "Search match",
                "page_type": "concept",
                "content": "needle in this page",
                "summary": "match",
                "source_refs": [],
                "out_links": [],
                "in_links": [],
            }][:limit]
        return []

    def search_pages_literal(self, knowledge_base_id, query, limit):
        return self.search_pages(knowledge_base_id, query, limit)

    def get_page_by_slug(self, knowledge_base_id, slug):
        self.read_calls.append((knowledge_base_id, slug))
        if slug != "shared/page":
            return None
        return {
            "knowledge_base_id": knowledge_base_id,
            "tenant_id": 1,
            "slug": slug,
            "title": f"Page in {knowledge_base_id}",
            "page_type": "concept",
            "content": f"content from {knowledge_base_id}",
            "summary": "summary",
            "source_refs": [],
            "out_links": [],
            "in_links": [],
        }

    def get_index_view(self, knowledge_base_id, limit):
        return None

    def list_issues(self, knowledge_base_id, slug, status):
        return []

    def update_issue_status(self, knowledge_base_id, issue_id, status):
        return None

    def create_issue(self, issue):
        return issue

    def create_page(self, page):
        return page

    def update_page(self, page, *, allow_shrink=False):
        return page

    def repair_content_links(self, knowledge_base_id, slug, content):
        return content, False

    def inject_cross_links(self, knowledge_base_id, slugs):
        return None

    def rebuild_index_page(self, knowledge_base_id):
        return None

    def update_auto_linked_content(self, page):
        return page

    def delete_page(self, knowledge_base_id, slug):
        return None


class ScriptedChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        yield from self.responses.pop(0)


def _answer(content="", *, calls=None, finish="stop"):
    return StreamResponse(
        response_type=ResponseType.ANSWER,
        content=content,
        tool_calls=calls,
        done=True,
        finish_reason=finish,
    )


def test_search_and_read_share_one_runtime_scope_and_route_resolver():
    service = WikiAgentServiceStub()
    tools = bind_wiki_tools_from_targets(
        service,
        service,
        [
            WikiSearchTarget("knowledge_base", "kb-1"),
            WikiSearchTarget("knowledge_base", "kb-2"),
            WikiSearchTarget("knowledge_base", "kb-outside"),
        ],
        ["kb-1", "kb-2"],
    )

    assert [tool.function.name for tool in tools.definitions] == ["wiki_search", "wiki_read_page"]
    assert set(tools.handlers) == {"wiki_search", "wiki_read_page"}
    assert tools.search_tools.tool.routes is tools.routes
    assert tools.read_tools.tool.routes is tools.routes
    assert [scope.knowledge_base_id for scope in tools.scopes] == ["kb-1", "kb-2"]

    searched = tools.handlers["wiki_search"].execute_with_context(
        {"query": "needle"}, ToolCallContext("search-call", 1)
    )
    read = tools.handlers["wiki_read_page"].execute_with_context(
        {"slugs": ["shared/page"]}, ToolCallContext("read-call", 2)
    )

    assert searched.success and "shared/page" in searched.output
    assert read.success
    assert read.data["ambiguous_slugs"] == {"shared/page": ["kb-2", "kb-1"]}
    assert service.read_calls[:2] == [("kb-2", "shared/page"), ("kb-1", "shared/page")]


def test_aggregated_wiki_tools_are_disabled_when_no_server_scope_resolves():
    service = WikiAgentServiceStub()
    tools = bind_wiki_tools_from_targets(
        service,
        service,
        [WikiSearchTarget("knowledge", "kb-1")],
        ["kb-1"],
    )

    assert tools.definitions == []
    assert tools.handlers == {}
    assert tools.scopes == ()


def test_issue_reading_is_added_only_when_service_and_agent_allowlist_include_it():
    service = WikiAgentServiceStub()
    targets = [WikiSearchTarget("knowledge_base", "kb-2")]
    allowed = ["wiki_search", "wiki_read_page", "wiki_read_issue"]
    tools = bind_wiki_tools_from_targets(
        service, service, targets, ["kb-2"], issue_service=service,
        allowed_tool_names=allowed,
    )
    denied = bind_wiki_tools_from_targets(
        service, service, targets, ["kb-2"], issue_service=service,
        allowed_tool_names=["wiki_search"],
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_read_page", "wiki_read_issue"
    ]
    assert set(denied.handlers) == {"wiki_search"}


def test_issue_flagging_is_added_only_when_service_and_agent_allowlist_include_it():
    service = WikiAgentServiceStub()
    targets = [WikiSearchTarget("knowledge_base", "kb-2")]
    enabled = bind_wiki_tools_from_targets(
        service,
        service,
        targets,
        ["kb-2"],
        flag_issue_service=service,
        allowed_tool_names=["wiki_search", "wiki_read_page", "wiki_flag_issue"],
    )
    denied = bind_wiki_tools_from_targets(
        service,
        service,
        targets,
        ["kb-2"],
        flag_issue_service=service,
        allowed_tool_names=["wiki_search"],
    )

    assert [tool.function.name for tool in enabled.definitions] == [
        "wiki_search", "wiki_read_page", "wiki_flag_issue"
    ]
    assert "wiki_flag_issue" in enabled.handlers
    assert set(denied.handlers) == {"wiki_search"}


def test_page_writing_is_added_only_when_service_and_agent_allowlist_include_it():
    service = WikiAgentServiceStub()
    targets = [WikiSearchTarget("knowledge_base", "kb-2")]
    enabled = bind_wiki_tools_from_targets(
        service,
        service,
        targets,
        ["kb-2"],
        write_page_service=service,
        allowed_tool_names=["wiki_search", "wiki_read_page", "wiki_write_page"],
    )
    denied = bind_wiki_tools_from_targets(
        service,
        service,
        targets,
        ["kb-2"],
        write_page_service=service,
        allowed_tool_names=["wiki_search"],
    )

    assert [tool.function.name for tool in enabled.definitions] == [
        "wiki_search", "wiki_read_page", "wiki_write_page"
    ]
    assert "wiki_write_page" in enabled.handlers
    assert set(denied.handlers) == {"wiki_search"}


def test_page_deletion_is_added_only_when_service_and_agent_allowlist_include_it():
    service = WikiAgentServiceStub()
    targets = [WikiSearchTarget("knowledge_base", "kb-2")]
    enabled = bind_wiki_tools_from_targets(
        service,
        service,
        targets,
        ["kb-2"],
        delete_page_service=service,
        allowed_tool_names=["wiki_search", "wiki_read_page", "wiki_delete_page"],
    )
    denied = bind_wiki_tools_from_targets(
        service,
        service,
        targets,
        ["kb-2"],
        delete_page_service=service,
        allowed_tool_names=["wiki_search"],
    )

    assert [tool.function.name for tool in enabled.definitions] == [
        "wiki_search", "wiki_read_page", "wiki_delete_page"
    ]
    assert "wiki_delete_page" in enabled.handlers
    assert set(denied.handlers) == {"wiki_search"}


def test_exact_text_replacement_uses_authorized_runtime_registration():
    service = WikiAgentServiceStub()
    tools = bind_wiki_tools_from_targets(
        service,
        service,
        [WikiSearchTarget("knowledge_base", "kb-2")],
        ["kb-2"],
        replace_text_service=service,
        allowed_tool_names=["wiki_search", "wiki_replace_text"],
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_replace_text"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_replace_text"}


def test_page_rename_uses_authorized_runtime_registration():
    service = WikiAgentServiceStub()
    tools = bind_wiki_tools_from_targets(
        service,
        service,
        [WikiSearchTarget("knowledge_base", "kb-2")],
        ["kb-2"],
        rename_page_service=service,
        allowed_tool_names=["wiki_search", "wiki_rename_page"],
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_rename_page"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_rename_page"}


def test_issue_status_updates_use_authorized_runtime_registration():
    service = WikiAgentServiceStub()
    tools = bind_wiki_tools_from_targets(
        service,
        service,
        [WikiSearchTarget("knowledge_base", "kb-2")],
        ["kb-2"],
        update_issue_service=service,
        allowed_tool_names=["wiki_search", "wiki_update_issue"],
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_update_issue"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_update_issue"}


def test_aggregated_wiki_tool_set_runs_through_agent_loop_runtime_composition():
    service = WikiAgentServiceStub()
    tools = bind_wiki_tools_from_targets(
        service,
        service,
        [WikiSearchTarget("knowledge_base", "kb-2")],
        ["kb-2"],
    )
    call = LLMToolCall(
        id="search-call",
        type="function",
        function=FunctionCall(name="wiki_search", arguments='{"query":"needle"}'),
    )
    chat = ScriptedChat([
        [_answer("searching", calls=[call], finish="tool_calls")],
        [_answer("found the page")],
    ])
    loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2)

    result = loop.run_turn(
        [Message(role="user", content="Find the wiki page")],
        runtime_tool_sets=[tools],
    )

    assert result.state.final_answer == "found the page"
    assert [tool.function.name for tool in chat.calls[0][1].tools] == [
        "wiki_search", "wiki_read_page"
    ]
    assert any(message.role == "tool" and "shared/page" in message.content for message in chat.calls[1][0])
