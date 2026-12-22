from dataclasses import dataclass

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_memory_recall import ChatMemoryRecallPlugin
from rag_agentic.application.chat_pipeline import EventManager


@dataclass
class Item:
    id: str
    kind: str
    content: str


@dataclass
class Recall:
    prompt: str
    items: list


class MemoryService:
    def __init__(self, recall=None, error=None):
        self.value = recall or Recall("", [])
        self.error = error
        self.queries = []

    def recall(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.value


def test_memory_recall_sets_prompt_projects_used_items_and_emits_best_effort():
    service = MemoryService(
        Recall("About the user:\nUses Python", [Item("m1", "profile", "Uses Python"), None])
    )
    emitted = []
    manager = EventManager()
    ChatMemoryRecallPlugin(manager, service, emit_recalled=lambda *args: emitted.append(args))
    chat = ChatManage(session_id="s1", query="which language?")
    assert manager.trigger(None, "memory_recall", chat) is None
    assert service.queries == ["which language?"]
    assert chat.memory_prompt == "About the user:\nUses Python"
    assert chat.used_memories == [{"id": "m1", "kind": "profile", "content": "Uses Python"}]
    assert emitted == [("s1", chat.used_memories)]


def test_empty_memory_and_missing_service_continue_without_mutation():
    chat = ChatManage(memory_prompt="existing")
    ChatMemoryRecallPlugin(None, MemoryService(), emit_recalled=lambda *args: None).on_event(
        None, "memory_recall", chat, lambda: None
    )
    assert chat.memory_prompt == "existing"
    ChatMemoryRecallPlugin(None, None).on_event(None, "memory_recall", chat, lambda: None)


def test_service_and_event_errors_are_best_effort():
    chat = ChatManage(query="q", session_id="s")
    called = []
    plugin = ChatMemoryRecallPlugin(
        None,
        MemoryService(Recall("memory", [Item("m", "fact", "value")])),
        emit_recalled=lambda *_: (_ for _ in ()).throw(OSError("event bus down")),
    )
    assert plugin.on_event(None, "memory_recall", chat, lambda: called.append(True)) is None
    assert called == [True]
    broken = ChatMemoryRecallPlugin(None, MemoryService(error=OSError("db down")))
    assert broken.on_event(None, "memory_recall", chat, lambda: None) is None
