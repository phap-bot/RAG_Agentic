from datetime import datetime, timedelta, timezone

from rag_agentic.application.chat_load_history import ChatLoadHistoryPlugin
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import EventManager
from rag_agentic.application.query_understanding import StoredConversationMessage


class Reader:
    def __init__(self, messages=(), error=None):
        self.messages = list(messages)
        self.error = error
        self.calls = []

    def get_recent_messages_by_session(self, session_id, limit):
        self.calls.append((session_id, limit))
        if self.error:
            raise self.error
        return self.messages

    def get_message(self, session_id, message_id):
        return None

    def update_message_images(self, session_id, message_id, images):
        pass


def test_loads_bounded_complete_turns_and_marks_state_loaded():
    now = datetime.now(timezone.utc)
    reader = Reader(
        [
            StoredConversationMessage("r1", "user", "old", now),
            StoredConversationMessage("r1", "assistant", "answer old", now),
            StoredConversationMessage("r2", "user", "recent", now + timedelta(seconds=1)),
            StoredConversationMessage("r2", "assistant", "answer recent", now + timedelta(seconds=1)),
            StoredConversationMessage("r3", "user", "incomplete", now + timedelta(seconds=2)),
        ]
    )
    manager = EventManager()
    ChatLoadHistoryPlugin(manager, reader)
    chat = ChatManage(session_id="s1", max_rounds=1)
    assert manager.trigger(None, "load_history", chat) is None
    assert [(turn.query, turn.answer) for turn in chat.history] == [("recent", "answer recent")]
    assert reader.calls == [("s1", 12)]
    assert chat.history_loaded is True


def test_loaded_turn_keeps_assistant_knowledge_references_for_merge():
    at = datetime.now(timezone.utc)
    references = ({"id": "chunk-1", "content": "supporting evidence"},)
    reader = Reader(
        [
            StoredConversationMessage("r1", "user", "prior question", at),
            StoredConversationMessage(
                "r1", "assistant", "prior answer", at,
                knowledge_references=references,
            ),
        ]
    )
    chat = ChatManage(session_id="s1", max_rounds=1)

    assert ChatLoadHistoryPlugin(None, reader).on_event(
        None, "load_history", chat, lambda: None
    ) is None
    assert chat.history[0].knowledge_references == references


def test_disabled_or_already_loaded_history_does_not_read_again():
    reader = Reader()
    plugin = ChatLoadHistoryPlugin(None, reader)
    plugin.on_event(None, "load_history", ChatManage(max_rounds=0), lambda: None)
    plugin.on_event(None, "load_history", ChatManage(max_rounds=3, history_loaded=True), lambda: None)
    assert reader.calls == []


def test_history_read_error_is_best_effort_and_does_not_mark_loaded():
    reader = Reader(error=OSError("offline"))
    chat = ChatManage(session_id="s1", max_rounds=3)
    continued = []
    result = ChatLoadHistoryPlugin(None, reader).on_event(
        None, "load_history", chat, lambda: continued.append(True)
    )
    assert result is None
    assert chat.history_loaded is False
    assert continued == [True]
