from datetime import datetime, timezone
from threading import Event

from rag_agentic.agent.search_conversations_tool import (
    CONVERSATION_SEARCH_SNIPPET_RUNES,
    MAX_CONVERSATION_SEARCH_LIMIT,
    ConversationSearchItem,
    SearchConversationsToolSet,
    TOOL_SEARCH_CONVERSATIONS,
)


class Messages:
    def __init__(self, items=(), error=None):
        self.items = list(items)
        self.error = error
        self.calls = []

    def search_messages(self, query, *, tenant_id, owner_id, limit):
        self.calls.append((query, tenant_id, owner_id, limit))
        if self.error:
            raise self.error
        return self.items[:limit]


def _item(session_id="old-session", question="Earlier question", answer="Earlier answer", title="Old chat"):
    return ConversationSearchItem(
        session_id=session_id,
        session_title=title,
        created_at=datetime(2025, 5, 6, tzinfo=timezone.utc),
        query_content=question,
        answer_content=answer,
    )


def _context(event=None):
    return type("Context", (), {"cancellation_event": event})()


def test_search_conversations_binds_owner_and_excludes_current_session():
    messages = Messages([_item("current"), _item("past", title='Old "chat"')])
    tools = SearchConversationsToolSet(
        messages, tenant_id=6, owner_id="authenticated-user", current_session_id="current"
    )

    result = tools.handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": "  old configuration "}, _context()
    )

    assert result.success
    assert messages.calls == [("old configuration", 6, "authenticated-user", 7)]
    assert 'session="Old &quot;chat&quot;" date="2025-05-06"' in result.output
    assert "Earlier question" in result.output and "Earlier answer" in result.output
    assert result.data == {"query": "old configuration", "matches": 1}


def test_search_conversations_truncates_question_and_answer_independently():
    messages = Messages([_item(question="Q" * 500, answer="A" * 500)])
    tools = SearchConversationsToolSet(messages, tenant_id=1, owner_id="user", current_session_id="current")

    result = tools.handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": "configuration"}, _context()
    )

    assert "Q" * CONVERSATION_SEARCH_SNIPPET_RUNES + "…" in result.output
    assert "A" * CONVERSATION_SEARCH_SNIPPET_RUNES + "…" in result.output


def test_search_conversations_reports_no_match_and_clamps_limit():
    messages = Messages([_item(str(index)) for index in range(20)])
    tools = SearchConversationsToolSet(messages, tenant_id=1, owner_id="user", current_session_id="current")

    result = tools.handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": "deployment", "limit": 100}, _context()
    )
    no_match = SearchConversationsToolSet(
        Messages([_item("current")]), tenant_id=1, owner_id="user", current_session_id="current"
    ).handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": "deployment"}, _context()
    )

    assert messages.calls == [("deployment", 1, "user", MAX_CONVERSATION_SEARCH_LIMIT + 2)]
    assert result.data["matches"] == MAX_CONVERSATION_SEARCH_LIMIT
    assert no_match.data["matches"] == 0
    assert "Do not assume it was discussed before" in no_match.output


def test_search_conversations_rejects_blank_query_unavailable_and_search_errors():
    active = SearchConversationsToolSet(Messages(), tenant_id=1, owner_id="user", current_session_id="current")
    absent = SearchConversationsToolSet(None, tenant_id=1, owner_id="user", current_session_id="current")
    broken = SearchConversationsToolSet(
        Messages(error=RuntimeError("index offline")), tenant_id=1, owner_id="user", current_session_id="current"
    )

    blank = active.handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": " "}, _context()
    )
    unavailable = absent._tool.execute({"query": "old topic"})
    failed = broken.handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": "old topic"}, _context()
    )
    event = Event()
    event.set()
    cancelled = active.handlers[TOOL_SEARCH_CONVERSATIONS].execute_with_context(
        {"query": "old topic"}, _context(event)
    )

    assert not blank.success and blank.error == "query is required"
    assert "not available" in unavailable.error
    assert not failed.success and "index offline" in failed.error
    assert cancelled.error == "conversation search cancelled"


def test_search_conversations_is_not_registered_without_owner_scope():
    messages = Messages()
    tools = SearchConversationsToolSet(messages, tenant_id=1, owner_id="", current_session_id="current")

    assert tools.definitions == []
    assert tools.handlers == {}
