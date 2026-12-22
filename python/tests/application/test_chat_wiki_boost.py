from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_wiki_boost import ChatWikiBoostPlugin
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class KnowledgeBaseService:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def get_knowledge_base_by_id_only(self, knowledge_base_id):
        self.calls.append(knowledge_base_id)
        return self.records.get(knowledge_base_id)


def hit(identifier, chunk_type, score):
    return SearchHit(identifier, PassageSource(identifier), score, chunk_type=chunk_type)


def test_wiki_boost_runs_after_rerank_checks_wiki_kb_and_stable_sorts():
    service = KnowledgeBaseService({"kb": {"wiki_enabled": True}})
    chat = ChatManage(
        search_targets=[KnowledgeSearchTarget("kb", 1)],
        rerank_result=[hit("ordinary", "text", 0.9), hit("wiki", "wiki_page", 0.8)],
    )
    stages = []
    result = ChatWikiBoostPlugin(None, service).on_event(
        None, "chunk_rerank", chat,
        lambda: (stages.append("rerank") or None),
    )
    assert result is None
    assert stages == ["rerank"]
    assert [row.id for row in chat.rerank_result] == ["wiki", "ordinary"]
    assert chat.rerank_result[0].score == 1.04


def test_non_wiki_results_skip_kb_lookup_and_existing_errors_propagate():
    service = KnowledgeBaseService({"kb": {"wiki_enabled": True}})
    chat = ChatManage(
        search_targets=[KnowledgeSearchTarget("kb", 1)],
        rerank_result=[hit("ordinary", "text", 0.5)],
    )
    plugin = ChatWikiBoostPlugin(None, service)
    assert plugin.on_event(None, "chunk_rerank", chat, lambda: None) is None
    assert service.calls == []
    error = RuntimeError("rerank failed")
    assert plugin.on_event(None, "chunk_rerank", chat, lambda: error) is error


def test_wiki_chunks_are_not_boosted_when_no_target_kb_has_wiki_enabled():
    service = KnowledgeBaseService({"kb": {"wiki_enabled": False}})
    chat = ChatManage(
        search_targets=[KnowledgeSearchTarget("kb", 1)],
        rerank_result=[hit("wiki", "wiki_page", 0.8)],
    )
    ChatWikiBoostPlugin(None, service).on_event(None, "chunk_rerank", chat, lambda: None)
    assert chat.rerank_result[0].score == 0.8
