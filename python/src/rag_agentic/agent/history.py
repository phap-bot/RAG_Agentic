"""Apply retrieval freshness policy when replaying earlier Agent turns.

This mirrors ``HistoryAsSent`` in ``internal/agent/observe.go``. Historical
retrieval output is mutable evidence and may no longer match the current KB;
fresh searches should supply current evidence unless the caller opts in to
retaining that output.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag_agentic.models.api import Message


KB_RESULT_TOOL_NAMES = frozenset({
    "search_knowledge",
    "read_document",
    "list_documents",
    "query_knowledge_graph",
    "wiki_search",
    "wiki_read_page",
    # Retired names remain present in stored histories.
    "knowledge_search",
    "grep_chunks",
    "list_knowledge_chunks",
    "get_document_info",
    "wiki_read_source_doc",
})

HISTORICAL_RETRIEVAL_MARKER = (
    "[Previous retrieval result omitted — knowledge base may have changed. "
    "Please perform a fresh search.]"
)


def redact_history_retrieval_results(history: Sequence[Message]) -> list[Message]:
    """Replace past KB/Wiki tool payloads with a short freshness marker."""
    return [
        Message(
            role=message.role,
            content=HISTORICAL_RETRIEVAL_MARKER,
            tool_call_id=message.tool_call_id,
            name=message.name,
            turn_id=message.turn_id,
        )
        if message.role == "tool" and message.name in KB_RESULT_TOOL_NAMES
        else message
        for message in history
    ]


def history_as_sent(history: Sequence[Message], retain_retrieval_history: bool = False) -> list[Message]:
    """Return the exact history policy to use for a model request."""
    if retain_retrieval_history:
        return list(history)
    return redact_history_retrieval_results(history)
