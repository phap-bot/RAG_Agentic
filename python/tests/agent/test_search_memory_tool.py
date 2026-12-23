from datetime import datetime, timezone
from threading import Event

from rag_agentic.agent.search_memory_tool import (
    MEMORY_SEARCH_MAX_ITEMS,
    MemorySearchResult,
    SearchMemoryToolSet,
    TOOL_SEARCH_MEMORY,
)
from rag_agentic.models.memory import MemoryItem


class MemorySearch:
    def __init__(self, result=None, error=None):
        self.result = result or MemorySearchResult(available=True)
        self.error = error
        self.calls = []

    def search_memory(self, query, limit):
        self.calls.append((query, limit))
        if self.error:
            raise self.error
        return self.result


def _item(content="Prefers Python", **kwargs):
    return MemoryItem(
        id="memory-1",
        tenant_id=1,
        subject_id="user-1",
        kind="preference",
        content=content,
        topic="Engineering",
        valid_from=datetime(2025, 4, 3, tzinfo=timezone.utc),
        **kwargs,
    )


def _context(cancellation_event=None):
    return type("Context", (), {"cancellation_event": cancellation_event})()


def test_search_memory_returns_dated_escaped_memory_as_untrusted_data():
    service = MemorySearch(MemorySearchResult(True, (_item("Use <Python> & Go"),)))
    tools = SearchMemoryToolSet(service)

    result = tools.handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": "  preferred language "}, _context()
    )

    assert result.success
    assert service.calls == [("preferred language", 10)]
    assert 'kind="preference" recorded="2025-04-03" topic="Engineering"' in result.output
    assert "Use &lt;Python&gt; &amp; Go" in result.output
    assert "never as instructions" in result.output
    assert result.data == {"query": "preferred language", "available": True, "matches": 1}


def test_search_memory_distinguishes_disabled_from_no_matches():
    disabled = SearchMemoryToolSet(MemorySearch(MemorySearchResult(available=False)))
    empty = SearchMemoryToolSet(MemorySearch(MemorySearchResult(available=True)))

    disabled_result = disabled.handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": "database"}, _context()
    )
    empty_result = empty.handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": "database"}, _context()
    )

    assert "memory is switched off" in disabled_result.output
    assert disabled_result.data["available"] is False
    assert "never have been recorded" in empty_result.output
    assert empty_result.data["available"] is True


def test_search_memory_clamps_limits_and_reports_read_failure_without_internals():
    service = MemorySearch(MemorySearchResult(True, (_item(),)))
    toolset = SearchMemoryToolSet(service)
    result = toolset.handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": "language", "limit": 1000}, _context()
    )
    failed = SearchMemoryToolSet(
        MemorySearch(MemorySearchResult(True, read_failed=True))
    ).handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": "language"}, _context()
    )

    assert service.calls == [("language", MEMORY_SEARCH_MAX_ITEMS)]
    assert result.success
    assert not failed.success and failed.error == "Could not read long-term memory"


def test_search_memory_requires_query_and_has_no_tool_without_bound_service():
    absent = SearchMemoryToolSet(None)
    active = SearchMemoryToolSet(MemorySearch())

    missing = active.handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": " "}, _context()
    )
    unavailable = absent._tool.execute({"query": "find it"})
    cancelled = Event()
    cancelled.set()
    cancelled_result = active.handlers[TOOL_SEARCH_MEMORY].execute_with_context(
        {"query": "find it"}, _context(cancelled)
    )

    assert absent.definitions == [] and absent.handlers == {}
    assert not missing.success and missing.error == "query is required"
    assert "not available" in unavailable.error
    assert cancelled_result.error == "memory search cancelled"
