from rag_agentic.application.chat_into_message import IntoChatMessagePlugin
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(identifier, content, *, chunk_type="text", title="", score=0.5, metadata=None):
    return SearchHit(
        id=identifier,
        passage=PassageSource(content),
        score=score,
        knowledge_id=identifier,
        knowledge_title=title,
        knowledge_filename="source.csv",
        knowledge_description="Dataset & details",
        knowledge_custom_metadata="owner <team>",
        chunk_type=chunk_type,
        metadata=metadata,
    )


def test_renders_document_header_context_template_and_persists_content():
    persisted = []
    plugin = IntoChatMessagePlugin(persist_rendered_content=lambda *args: persisted.append(args))
    chat = ChatManage(
        query="What is revenue?",
        session_id="session",
        user_message_id="message",
        summary_config={"context_template": "Q={{query}}\n{{contexts}}"},
        merge_result=[hit("doc", "Revenue is 10", title="Sales <Q1>")],
    )
    assert plugin.on_event(None, "into_chat_message", chat, lambda: None) is None
    assert "<title>Sales &lt;Q1&gt;</title>" in chat.rendered_contexts
    assert "<metadata>owner &lt;team&gt;</metadata>" in chat.rendered_contexts
    assert "<context id=\"1\">Revenue is 10</context>" in chat.rendered_contexts
    assert chat.user_content.startswith("Q=What is revenue?")
    assert persisted == [("session", "message", chat.user_content)]


def test_faqs_are_prioritized_and_only_preboost_threshold_is_exact():
    plugin = IntoChatMessagePlugin()
    chat = ChatManage(
        query="refund",
        faq_priority_enabled=True,
        faq_direct_answer_threshold=0.8,
        merge_result=[
            hit("doc", "Document", title="Guide"),
            hit("faq-low", "Lower FAQ", chunk_type="faq", score=0.9, metadata={"base_score": "0.4"}),
            hit("faq-high", "Exact FAQ", chunk_type="faq", score=0.7, metadata={"base_score": "0.9"}),
        ],
    )
    plugin.on_event(None, "into_chat_message", chat, lambda: None)
    assert chat.rendered_contexts.index('type="faq"') < chat.rendered_contexts.index('type="document"')
    assert 'FAQ-1">Lower FAQ' in chat.rendered_contexts
    assert 'FAQ-2" match="exact">Exact FAQ' in chat.rendered_contexts


def test_pure_chat_uses_template_and_appends_quoted_text():
    chat = ChatManage(
        intent="direct_answer",
        query="hello",
        quoted_context="quoted",
        summary_config={"context_template": "{{query}} :: {{contexts}}"},
    )
    IntoChatMessagePlugin().on_event(None, "into_chat_message", chat, lambda: None)
    assert chat.user_content == "hello\n\nquoted :: "


def test_rejects_control_character_query_and_short_circuits():
    chat = ChatManage(query="bad\x01query")
    continued = []
    error = IntoChatMessagePlugin().on_event(
        None, "into_chat_message", chat, lambda: continued.append(True)
    )
    assert error.error_type == "template_execution_failed"
    assert continued == []
