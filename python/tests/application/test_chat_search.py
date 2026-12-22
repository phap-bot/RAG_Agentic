from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import ERR_SEARCH_NOTHING, EventManager
from rag_agentic.application.chat_search import ChatSearchPlugin
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_service import KnowledgeSearchResult, SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(identifier):
    return SearchHit(identifier, PassageSource(identifier), 0.5)


class SearchService:
    def __init__(self, results=None, error=None):
        self.results = results or {}
        self.error = error
        self.calls = []

    def search(self, tenant_id, knowledge_base_id, params, **kwargs):
        self.calls.append((tenant_id, knowledge_base_id, params, kwargs))
        if self.error:
            raise self.error
        return KnowledgeSearchResult(tuple(self.results.get(knowledge_base_id, ())))


def test_search_runs_targets_and_web_in_parallel_with_scoped_params():
    service = SearchService({"kb-a": [hit("a")], "kb-b": [hit("b")]})
    web_calls = []

    def web_search(query, chat):
        web_calls.append(query)
        return [hit("web")]

    manager = EventManager()
    ChatSearchPlugin(manager, service, web_search=web_search)
    chat = ChatManage(
        tenant_id=9,
        rewrite_query=" rewritten ",
        embedding_top_k=12,
        vector_threshold=0.2,
        keyword_threshold=0.3,
        disable_keywords_match=True,
        search_targets=[
            KnowledgeSearchTarget("kb-a", 4, target_type="knowledge", knowledge_ids=("doc",), tag_ids=("tag",)),
            KnowledgeSearchTarget("kb-b", 9, disable_recall_thresholds=True),
        ],
        web_search_enabled=True,
    )
    assert manager.trigger(None, "chunk_search", chat) is None
    assert {result.id for result in chat.search_result} == {"a", "b", "web"}
    assert web_calls == ["rewritten"]
    params_by_kb = {call[1]: call[2] for call in service.calls}
    assert params_by_kb["kb-a"].knowledge_ids == ("doc",)
    assert params_by_kb["kb-a"].tag_ids == ("tag",)
    assert params_by_kb["kb-a"].disable_keywords_match is True
    assert params_by_kb["kb-b"].vector_threshold == 0
    assert all(call[3]["model_tenant_id"] == 9 for call in service.calls)


def test_web_only_search_works_without_knowledge_targets():
    chat = ChatManage(web_search_enabled=True)
    plugin = ChatSearchPlugin(None, SearchService(), web_search=lambda query, state: [hit("web")])
    assert plugin.on_event(None, "chunk_search", chat, lambda: None) is None
    assert [result.id for result in chat.search_result] == ["web"]


def test_empty_targets_without_web_search_returns_search_nothing():
    chat = ChatManage()
    plugin = ChatSearchPlugin(None, SearchService())
    assert plugin.on_event(None, "chunk_search", chat, lambda: None) is ERR_SEARCH_NOTHING


def test_all_target_failures_return_search_error():
    plugin = ChatSearchPlugin(None, SearchService(error=OSError("offline")))
    chat = ChatManage(search_targets=[KnowledgeSearchTarget("kb", 1)])
    error = plugin.on_event(None, "chunk_search", chat, lambda: None)
    assert error.error_type == "search_failed"
    assert str(error.err) == "offline"
