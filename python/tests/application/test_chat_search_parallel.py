from threading import Event

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import ERR_SEARCH_NOTHING, EventManager, PluginError
from rag_agentic.application.chat_search_parallel import ChatSearchParallelPlugin
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(identifier, content):
    return SearchHit(identifier, PassageSource(content), 0.5)


def test_runs_chunk_and_entity_stages_concurrently_then_deduplicates():
    entered = {"chunk": Event(), "entity": Event()}

    def chunk(_ctx, stage, state):
        entered["chunk"].set()
        assert entered["entity"].wait(1)
        state.search_result = [hit("chunk", "same passage"), hit("unique", "other")]
        return None

    def entity(_ctx, stage, state):
        entered["entity"].set()
        assert entered["chunk"].wait(1)
        state.search_result = [hit("entity", "same passage")]
        return None

    manager = EventManager()
    ChatSearchParallelPlugin(manager, chunk, entity)
    chat = ChatManage(entity=["company"])
    assert manager.trigger(None, "chunk_search_parallel", chat) is None
    assert [row.id for row in chat.search_result] == ["chunk", "unique"]


def test_entity_stage_skips_without_entities_and_chunk_error_is_returned():
    cause = RuntimeError("search unavailable")
    chunk_error = PluginError("Failed to search", "search_failed", cause)
    called = []

    def chunk(_ctx, stage, state):
        return chunk_error

    def entity(_ctx, stage, state):
        called.append(True)
        return None

    chat = ChatManage()
    error = ChatSearchParallelPlugin(None, chunk, entity).on_event(
        None, "chunk_search_parallel", chat, lambda: None
    )
    assert error is chunk_error
    assert called == []


def test_returns_nothing_error_when_both_searches_are_empty():
    plugin = ChatSearchParallelPlugin(None, lambda *args: ERR_SEARCH_NOTHING, lambda *args: None)
    chat = ChatManage(entity=["company"])
    assert plugin.on_event(None, "chunk_search_parallel", chat, lambda: None) is ERR_SEARCH_NOTHING


def test_non_retrieval_intent_skips_both_searches():
    called = []
    plugin = ChatSearchParallelPlugin(
        None,
        lambda *args: called.append("chunk"),
        lambda *args: called.append("entity"),
    )
    chat = ChatManage(intent="direct_answer")
    plugin.on_event(None, "chunk_search_parallel", chat, lambda: called.append("next"))
    assert called == ["next"]
