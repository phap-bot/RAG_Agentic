from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_prompt import ChatHistoryTurn
from rag_agentic.application.knowledge_qa_fallback import (
    build_fallback_kb_document_listing,
    build_model_fallback_messages,
    render_model_fallback_prompt,
)


def test_fallback_listing_deduplicates_scopes_filters_and_caps_documents():
    calls = []

    def list_knowledge(knowledge_base_id):
        calls.append(knowledge_base_id)
        if knowledge_base_id == "broken":
            raise RuntimeError("unavailable")
        if knowledge_base_id == "kb-1":
            return [
                {"title": "Disabled", "enable_status": "disabled"},
                {
                    "title": "Runbook",
                    "file_type": "md",
                    "description": "x" * 101,
                },
                {"filename": "Fallback name", "enable_status": "enabled"},
                {"title": "No title", "enable_status": "enabled"},
            ]
        return [{"title": f"Document {i}"} for i in range(60)]

    chat = ChatManage(
        search_targets=[{"knowledge_base_id": "kb-1"}, {"knowledge_base_id": "broken"}],
        knowledge_base_ids=["kb-1", "kb-2"],
    )

    listing = build_fallback_kb_document_listing(chat, list_knowledge)

    assert calls == ["kb-1", "broken", "kb-2"]
    assert listing.startswith("- Runbook (md): " + "x" * 100 + "...\n")
    assert "- Fallback name\n" in listing
    assert "- Disabled" not in listing
    assert listing.count("\n") == 51
    assert listing.endswith("... (showing first 50 documents)\n")


def test_model_fallback_prompt_uses_rewrite_and_adds_nonvision_context():
    chat = ChatManage(
        query="Original question",
        rewrite_query="Rewritten question",
        language="Vietnamese",
        fallback_prompt="{{query}} / {{language}} / {{kb_documents}}",
        search_targets=[{"knowledge_base_id": "kb-1"}],
        image_description="A chart",
        quoted_context="Quoted source",
    )

    prompt = render_model_fallback_prompt(
        chat,
        lambda _kb_id: [{"title": "Guide", "enable_status": "enabled"}],
    )

    assert prompt.startswith("Rewritten question / Vietnamese / - Guide\n")
    assert "[用户上传图片内容]\nA chart" in prompt
    assert prompt.endswith("Quoted source")


def test_model_fallback_messages_keep_system_history_query_and_vision_images():
    chat = ChatManage(
        query="Original question",
        rewrite_query="Rewritten question",
        history=[ChatHistoryTurn("Earlier question", "Earlier answer")],
        images=["image://one"],
        chat_model_supports_vision=True,
    )

    messages = build_model_fallback_messages(chat, "Use general knowledge.")

    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[0].content.startswith("Use general knowledge.\n\nSource data boundary:")
    assert "Answer presentation:" in messages[0].content
    assert messages[-1].content == "Rewritten question"
    assert messages[-1].images == ["image://one"]


def test_model_fallback_messages_allow_empty_system_prompt():
    messages = build_model_fallback_messages(ChatManage(query="Question"), "  ")

    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content == "Question"
