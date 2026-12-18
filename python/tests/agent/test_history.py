from rag_agentic.agent.history import (
    HISTORICAL_RETRIEVAL_MARKER,
    history_as_sent,
    redact_history_retrieval_results,
)
from rag_agentic.models.api import Message


def test_history_redacts_current_and_retired_kb_retrieval_tools():
    history = [
        Message(role="user", content="Find the answer"),
        Message(role="tool", name="search_knowledge", tool_call_id="call-1", content="old chunks", turn_id="turn-1"),
        Message(role="tool", name="wiki_read_source_doc", tool_call_id="call-2", content="old wiki source"),
        Message(role="tool", name="calculator", tool_call_id="call-3", content="2"),
    ]

    result = redact_history_retrieval_results(history)

    assert result[0] is history[0]
    assert result[1] == Message(
        role="tool", content=HISTORICAL_RETRIEVAL_MARKER, name="search_knowledge",
        tool_call_id="call-1", turn_id="turn-1",
    )
    assert result[2].content == HISTORICAL_RETRIEVAL_MARKER
    assert result[3] is history[3]
    assert history[1].content == "old chunks"


def test_history_policy_can_retain_retrieval_payloads_when_explicitly_enabled():
    history = [Message(role="tool", name="read_document", content="current source")]

    default_result = history_as_sent(history)
    retained_result = history_as_sent(history, retain_retrieval_history=True)

    assert default_result[0].content == HISTORICAL_RETRIEVAL_MARKER
    assert retained_result == history
    assert retained_result is not history
