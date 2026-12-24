from threading import Event

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.query_understanding import QueryUnderstandingState


def test_chat_manage_matches_go_request_defaults_and_retrieval_rules():
    state = ChatManage()
    assert state.citations_enabled()
    assert state.needs_retrieval()

    state.citation_enabled = False
    assert not state.citations_enabled()
    state.intent = "web_search"
    assert not state.needs_retrieval()
    state.web_search_enabled = True
    assert state.needs_retrieval()
    state.intent = "greeting"
    assert not state.needs_retrieval()


def test_chat_manage_clone_copies_request_and_retained_state_without_runtime_handles():
    cancellation = Event()
    state = ChatManage(
        query="question",
        knowledge_base_ids=["kb-1"],
        query_image=b"private image bytes",
        query_image_media_type="image/png",
        faq_priority_enabled=True,
        faq_direct_answer_threshold=0.8,
        faq_score_boost=0.2,
        images=["data:image/png;base64,abc"],
        intent_prompt_overrides={"greeting": "custom"},
        rewrite_query="rewritten",
        intent="kb_search",
        entity=["entity"],
        history=["prior turn"],
        search_result=["hit"],
        event_bus=object(),
        message_id="message-1",
        user_message_id="user-message-1",
        cancellation_event=cancellation,
    )

    cloned = state.clone()

    assert cloned is not state
    assert cloned.query == "question"
    assert cloned.knowledge_base_ids == ["kb-1"]
    assert cloned.query_image == b""
    assert cloned.query_image_media_type == ""
    assert cloned.faq_priority_enabled
    assert cloned.faq_direct_answer_threshold == 0.8
    assert cloned.faq_score_boost == 0.2
    assert cloned.rewrite_query == "rewritten"
    assert cloned.intent == "kb_search"
    assert cloned.entity == ["entity"]
    assert cloned.history == []
    assert cloned.search_result == []
    assert cloned.event_bus is None
    assert cloned.message_id == ""
    assert cloned.user_message_id == ""
    assert cloned.cancellation_event is None

    cloned.knowledge_base_ids.append("kb-2")
    cloned.intent_prompt_overrides["greeting"] = "changed"
    cloned.entity.append("another")
    assert state.knowledge_base_ids == ["kb-1"]
    assert state.intent_prompt_overrides == {"greeting": "custom"}
    assert state.entity == ["entity"]


def test_query_understanding_legacy_state_name_is_shared_chat_manage():
    assert QueryUnderstandingState is ChatManage
    state = QueryUnderstandingState(query="current request")
    assert isinstance(state, ChatManage)
    assert state.query == "current request"
