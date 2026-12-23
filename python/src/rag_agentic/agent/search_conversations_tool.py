"""Agent-facing search over the caller's previous conversation exchanges."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import html
import logging
from typing import Protocol

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


logger = logging.getLogger(__name__)

TOOL_SEARCH_CONVERSATIONS = "search_conversations"
DEFAULT_CONVERSATION_SEARCH_LIMIT = 5
MAX_CONVERSATION_SEARCH_LIMIT = 8
CONVERSATION_SEARCH_SNIPPET_RUNES = 400

_DESCRIPTION = """Search this user's own past conversations with the assistant.

Use this when the user refers to something discussed before that is not in the current conversation. Do not use it when the answer is in documents, in the current conversation, or is a general question with no reference to the past.

Matching exchanges include the session title, date, user's question, and assistant's answer. Only this user's own conversations are searched. Past answers may be outdated; prefer current documents when they disagree."""
_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "What to look for in past conversations, in the user's own words"},
        "limit": {"type": "integer", "description": "Maximum exchanges to return (default 5, max 8)"},
    },
    "required": ["query"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class ConversationSearchItem:
    session_id: str
    session_title: str
    created_at: datetime
    query_content: str
    answer_content: str


class ConversationSearchService(Protocol):
    """Search messages only inside the owner scope supplied by the runtime."""

    def search_messages(
        self, query: str, *, owner_id: str, limit: int
    ) -> Sequence[ConversationSearchItem]: ...


class SearchConversationsToolSet:
    """Bind search to a principal and omit the active session from results."""

    def __init__(
        self,
        message_service: ConversationSearchService | None,
        *,
        owner_id: str,
        current_session_id: str,
    ) -> None:
        self._tool = SearchConversationsTool(message_service, owner_id, current_session_id)
        self.definitions = (
            [Tool(type="function", function=FunctionDef(TOOL_SEARCH_CONVERSATIONS, _DESCRIPTION, _TOOL_PARAMETERS))]
            if message_service is not None and owner_id
            else []
        )
        self.handlers = (
            {TOOL_SEARCH_CONVERSATIONS: _SearchConversationsHandler(self._tool)}
            if self.definitions
            else {}
        )


class SearchConversationsTool:
    def __init__(
        self,
        message_service: ConversationSearchService | None,
        owner_id: str,
        current_session_id: str,
    ) -> None:
        self._message_service = message_service
        self._owner_id = owner_id
        self._current_session_id = current_session_id

    def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        raw_query = arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return ToolResult(success=False, error="query is required")
        query = raw_query.strip()
        if self._message_service is None:
            return ToolResult(success=False, error="conversation history search is not available")
        limit = _limit(arguments.get("limit", 0))
        try:
            # Overfetch so excluding the active conversation does not empty a
            # requested page when it is highly ranked by the search backend.
            items = self._message_service.search_messages(
                query,
                owner_id=self._owner_id,
                limit=limit + 2,
            )
        except Exception as exc:
            logger.warning("conversation search failed for owner-scoped request", exc_info=True)
            return ToolResult(success=False, error=f"Conversation search failed: {exc}")

        lines = ["<past_conversations>"]
        found = 0
        for item in items:
            if found >= limit:
                break
            if item is None or item.session_id == self._current_session_id:
                continue
            found += 1
            date = item.created_at.strftime("%Y-%m-%d")
            lines.append(
                f'<exchange session="{html.escape(item.session_title, quote=True)}" date="{date}">'
            )
            question = _snippet(item.query_content)
            answer = _snippet(item.answer_content)
            if question:
                lines.append(f"<user>{html.escape(question)}</user>")
            if answer:
                lines.append(f"<assistant>{html.escape(answer)}</assistant>")
            lines.append("</exchange>")
        lines.append("</past_conversations>")
        if found == 0:
            return ToolResult(
                success=True,
                output=(
                    "<past_conversations />\n"
                    "Nothing in this user's past conversations matches. Do not assume it was discussed before."
                ),
                data={"query": query, "matches": 0},
            )
        return ToolResult(
            success=True,
            output="\n".join(lines),
            data={"query": query, "matches": found},
        )


class _SearchConversationsHandler:
    def __init__(self, tool: SearchConversationsTool) -> None:
        self._tool = tool

    def execute_with_context(self, arguments: Mapping[str, object], context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="conversation search cancelled")
        return self._tool.execute(arguments)


def _limit(value: object) -> int:
    if value is None or (type(value) is int and value <= 0):
        return DEFAULT_CONVERSATION_SEARCH_LIMIT
    if type(value) is not int:
        return DEFAULT_CONVERSATION_SEARCH_LIMIT
    return min(value, MAX_CONVERSATION_SEARCH_LIMIT)


def _snippet(value: str) -> str:
    text = value.strip()
    if len(text) <= CONVERSATION_SEARCH_SNIPPET_RUNES:
        return text
    return text[:CONVERSATION_SEARCH_SNIPPET_RUNES] + "…"


__all__ = [
    "CONVERSATION_SEARCH_SNIPPET_RUNES",
    "DEFAULT_CONVERSATION_SEARCH_LIMIT",
    "MAX_CONVERSATION_SEARCH_LIMIT",
    "TOOL_SEARCH_CONVERSATIONS",
    "ConversationSearchItem",
    "ConversationSearchService",
    "SearchConversationsTool",
    "SearchConversationsToolSet",
]
