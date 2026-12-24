from rag_agentic.application.chat_manage import ChatManage, RetrievalTruncation
from rag_agentic.application.chat_merge_orchestration import ChatMergeResult
from rag_agentic.application.chat_merge_plugin import ChatMergePlugin
from rag_agentic.application.chat_pipeline import EventManager
from rag_agentic.application.chat_load_history import ChatLoadHistoryPlugin
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource
from rag_agentic.application.query_understanding import StoredConversationMessage


class Orchestrator:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def merge(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def test_merge_plugin_updates_state_and_preserves_earlier_rerank_cut():
    merged_hit = SearchHit("merged", PassageSource("merged content"), 0.9)
    orchestrator = Orchestrator(ChatMergeResult((merged_hit,), 12))
    manager = EventManager()
    plugin = ChatMergePlugin(manager, orchestrator)
    chat = ChatManage(
        tenant_id=7,
        session_id="session",
        query="current question",
        rewrite_query="rewritten question",
        rerank_top_k=3,
        search_result=[SearchHit("search", PassageSource("search"), 0.2)],
        truncation=RetrievalTruncation("rerank", 20),
    )
    assert manager.trigger(None, "chunk_merge", chat) is None

    assert plugin.activation_events() == ["chunk_merge"]
    assert chat.merge_result == [merged_hit]
    assert chat.truncation == RetrievalTruncation("rerank", 20)
    args, kwargs = orchestrator.calls[0]
    assert args == (7, chat.search_result, chat.rerank_result)
    assert kwargs["rerank_top_k"] == 3
    assert kwargs["query"] == "current question"
    assert kwargs["rewrite_query"] == "rewritten question"


def test_merge_plugin_adapts_persisted_history_references():
    orchestrator = Orchestrator(ChatMergeResult(()))
    chat = ChatManage(
        query="prior topic",
        history=[
            {
                "query": "old",
                "answer": "answer",
                "knowledge_references": [
                    {
                        "id": "chunk-1",
                        "content": "prior topic details",
                        "knowledge_id": "doc-1",
                        "knowledge_base_id": "kb-1",
                        "score": 0.8,
                    }
                ],
            }
        ],
    )

    assert ChatMergePlugin(None, orchestrator).on_event(
        None, "chunk_merge", chat, lambda: None
    ) is None

    history = orchestrator.calls[0][1]["history"]
    assert len(history) == 1
    assert history[0].knowledge_references == (
        SearchHit(
            id="chunk-1",
            passage=PassageSource("prior topic details"),
            score=0.8,
            knowledge_id="doc-1",
            knowledge_base_id="kb-1",
        ),
    )


def test_loaded_history_references_reach_merge_plugin_end_to_end():
    from datetime import datetime, timezone

    class Reader:
        def get_recent_messages_by_session(self, _session_id, _limit):
            at = datetime.now(timezone.utc)
            return (
                StoredConversationMessage("turn-1", "user", "prior topic", at),
                StoredConversationMessage(
                    "turn-1",
                    "assistant",
                    "prior answer",
                    at,
                    knowledge_references=(
                        {
                            "id": "historical-chunk",
                            "content": "prior topic details",
                            "knowledge_id": "doc-1",
                            "knowledge_base_id": "kb-1",
                        },
                    ),
                ),
            )

    manager = EventManager()
    ChatLoadHistoryPlugin(manager, Reader())
    orchestrator = Orchestrator(ChatMergeResult(()))
    ChatMergePlugin(manager, orchestrator)
    chat = ChatManage(
        session_id="session",
        max_rounds=1,
        query="prior topic",
        rewrite_query="prior topic",
    )

    assert manager.trigger(None, "load_history", chat) is None
    assert manager.trigger(None, "chunk_merge", chat) is None
    history = orchestrator.calls[0][1]["history"]
    assert history[0].knowledge_references[0].id == "historical-chunk"
    assert history[0].knowledge_references[0].passage.content == "prior topic details"


def test_merge_plugin_records_merge_fallback_truncation():
    orchestrator = Orchestrator(ChatMergeResult((), 11))
    chat = ChatManage(query="question")

    assert ChatMergePlugin(None, orchestrator).on_event(
        None, "chunk_merge", chat, lambda: None
    ) is None
    assert chat.truncation == RetrievalTruncation("merge", 11)


def test_merge_plugin_skips_non_retrieval_intents():
    orchestrator = Orchestrator(ChatMergeResult(()))
    chat = ChatManage(intent="greeting")
    continued = []

    assert ChatMergePlugin(None, orchestrator).on_event(
        None, "chunk_merge", chat, lambda: continued.append(True)
    ) is None
    assert continued == [True]
    assert orchestrator.calls == []
