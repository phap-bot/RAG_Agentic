from threading import Event

from rag_agentic.application.chat_entity_search import (
    MATCH_TYPE_GRAPH,
    MAX_ENTITY_CHUNKS,
    ChatEntitySearchPlugin,
)
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(identifier, content=None, *, knowledge_base_id="kb", knowledge_id="doc"):
    return SearchHit(
        id=identifier,
        passage=PassageSource(content or identifier),
        score=0.9,
        knowledge_base_id=knowledge_base_id,
        knowledge_id=knowledge_id,
        match_type=1,
    )


def test_uses_only_enabled_scoped_targets_and_whole_kb_supersedes_file_targets():
    calls = []

    def resolve(target, entities, cancellation):
        calls.append((target.knowledge_base_id, target.target_type, entities, cancellation))
        return [hit(target.knowledge_base_id, knowledge_base_id=target.knowledge_base_id)]

    cancelled = Event()
    chat = ChatManage(
        entity=["Acme"],
        entity_kb_ids=["kb-a", "kb-b"],
        search_targets=[
            KnowledgeSearchTarget("kb-a", 1, "knowledge_base"),
            KnowledgeSearchTarget("kb-a", 1, "knowledge", knowledge_ids=("doc",)),
            KnowledgeSearchTarget("kb-b", 1, "knowledge", knowledge_ids=("doc-2",)),
            KnowledgeSearchTarget("disabled", 1, "knowledge_base"),
        ],
        cancellation_event=cancelled,
    )
    ChatEntitySearchPlugin(None, resolve).on_event(
        None, "entity_search", chat, lambda: None
    )
    assert {(row[0], row[1]) for row in calls} == {
        ("kb-a", "knowledge_base"), ("kb-b", "knowledge")
    }
    assert all(row[2] == ("Acme",) and row[3] is cancelled for row in calls)
    assert {row.knowledge_base_id for row in chat.search_result} == {"kb-a", "kb-b"}
    assert all(row.match_type == MATCH_TYPE_GRAPH and row.score == 0 for row in chat.search_result)


def test_existing_hits_and_duplicate_graph_ids_are_removed():
    chat = ChatManage(
        entity=["entity"],
        entity_kb_ids=["kb"],
        search_targets=[KnowledgeSearchTarget("kb", 1)],
        search_result=[hit("seen")],
    )
    plugin = ChatEntitySearchPlugin(None, lambda *args: [hit("seen"), hit("new"), hit("new")])
    plugin.on_event(None, "entity_search", chat, lambda: None)
    assert [row.id for row in chat.search_result] == ["seen", "new"]
    assert chat.search_result[0].score == 0.9
    assert chat.search_result[1].score == 0


def test_graph_chunk_count_is_bounded():
    chat = ChatManage(
        entity=["entity"],
        entity_kb_ids=["kb"],
        search_targets=[KnowledgeSearchTarget("kb", 1)],
    )
    plugin = ChatEntitySearchPlugin(None, lambda *args: [hit(str(i)) for i in range(MAX_ENTITY_CHUNKS + 5)])
    plugin.on_event(None, "entity_search", chat, lambda: None)
    assert len(chat.search_result) == MAX_ENTITY_CHUNKS


def test_no_entities_or_graph_enabled_targets_is_noop():
    calls = []
    plugin = ChatEntitySearchPlugin(None, lambda *args: calls.append(args))
    chat = ChatManage(search_targets=[KnowledgeSearchTarget("kb", 1)])
    assert plugin.on_event(None, "entity_search", chat, lambda: None) is None
    assert calls == []
    chat.entity = ["entity"]
    assert plugin.on_event(None, "entity_search", chat, lambda: None) is None
    assert calls == []
