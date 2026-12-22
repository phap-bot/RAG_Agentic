from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_web_fetch import ChatWebFetchPlugin
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(identifier, source="web_search", content="snippet"):
    return SearchHit(
        id=identifier,
        passage=PassageSource(content),
        score=0.8,
        knowledge_source=source,
    )


def test_fetches_only_top_n_reranked_web_results_and_replaces_snippets():
    calls = []

    def fetch(provider_id, url, timeout):
        calls.append((provider_id, url, timeout))
        return f"page:{url}"

    chat = ChatManage(
        web_search_enabled=True,
        web_fetch_enabled=True,
        web_search_provider_id="provider",
        web_fetch_top_n=1,
        rerank_result=[hit("https://a"), hit("https://b"), hit("doc", "knowledge")],
    )
    assert ChatWebFetchPlugin(None, fetch).on_event(
        None, "web_fetch", chat, lambda: None
    ) is None
    assert calls == [("provider", "https://a", 15)]
    assert [result.passage.content for result in chat.rerank_result] == [
        "page:https://a", "snippet", "snippet"
    ]


def test_failed_fetch_keeps_original_snippet_and_continues():
    def fetch(provider_id, url, timeout):
        raise OSError("offline")

    chat = ChatManage(
        web_search_enabled=True,
        web_fetch_enabled=True,
        rerank_result=[hit("https://a")],
    )
    called = []
    assert ChatWebFetchPlugin(None, fetch).on_event(
        None, "web_fetch", chat, lambda: called.append(True)
    ) is None
    assert chat.rerank_result[0].passage.content == "snippet"
    assert called == [True]


def test_disabled_fetch_is_a_noop():
    calls = []
    chat = ChatManage(web_search_enabled=True, rerank_result=[hit("https://a")])
    ChatWebFetchPlugin(None, lambda *args: calls.append(args)).on_event(
        None, "web_fetch", chat, lambda: None
    )
    assert calls == []
