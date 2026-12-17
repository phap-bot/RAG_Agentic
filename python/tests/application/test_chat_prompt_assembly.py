from datetime import datetime, timezone

from rag_agentic.application.chat_prompt import (
    ChatHistoryTurn,
    ChatPromptInput,
    SOURCED_ANSWER_OUTPUT_PROMPT,
    SOURCE_DATA_BOUNDARY_PROMPT,
    append_history_messages,
    prepare_chat_messages,
    render_chat_prompt_placeholders,
)
from rag_agentic.models.api import Message


def test_chat_prompt_renders_context_and_appends_boundary_then_memory():
    messages = prepare_chat_messages(
        ChatPromptInput(
            prompt="Question={{query}}\nLanguage={{language}}\n{{contexts}}",
            query="Why?",
            language="en",
            rendered_contexts="source text",
            memory_prompt="\n<user_memory>{{query}}</user_memory>",
            user_content="Return JSON only",
        )
    )

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[0].content.startswith("Question=Why?\nLanguage=en\nsource text")
    assert SOURCE_DATA_BOUNDARY_PROMPT in messages[0].content
    assert SOURCED_ANSWER_OUTPUT_PROMPT in messages[0].content
    assert messages[0].content.endswith("<user_memory>{{query}}</user_memory>")
    assert messages[1] == Message(role="user", content="Return JSON only")


def test_chat_prompt_override_history_and_images_keep_go_order():
    messages = prepare_chat_messages(
        ChatPromptInput(
            prompt="ignored default",
            system_prompt_override="Override {{query}}",
            query="current question",
            rendered_contexts="![context](resource://image-2)",
            history=(
                ChatHistoryTurn(query="old question 1", answer="old answer 1"),
                ChatHistoryTurn(query="old question 2", answer="old answer 2"),
            ),
            user_content="describe this",
            images=("data:image/png;base64,user",),
            context_images=("data:image/png;base64,context",),
            model_supports_vision=True,
        )
    )

    assert [message.role for message in messages] == [
        "system", "user", "assistant", "user", "assistant", "user",
    ]
    assert messages[0].content.startswith("Override current question")
    assert [message.content for message in messages[1:5]] == [
        "old question 1", "old answer 1", "old question 2", "old answer 2",
    ]
    assert messages[-1].content == "describe this"
    assert messages[-1].images == [
        "data:image/png;base64,user", "data:image/png;base64,context",
    ]


def test_chat_prompt_hides_images_from_non_vision_models():
    messages = prepare_chat_messages(
        ChatPromptInput(
            prompt="{{contexts}}",
            rendered_contexts="![context](resource://image-2)",
            user_content="see the image summary",
            images=("data:image/png;base64,user",),
            context_images=("data:image/png;base64,context",),
            model_supports_vision=False,
        )
    )

    assert messages[-1].content == "see the image summary"
    assert messages[-1].images == []
    assert "![context](resource://image-2)" in messages[0].content


def test_append_history_returns_a_new_list_and_retains_existing_items():
    system = Message(role="system", content="system")
    original = [system]

    result = append_history_messages(
        original, [ChatHistoryTurn(query="question", answer="answer")]
    )

    assert original == [system]
    assert result == [
        system,
        Message(role="user", content="question"),
        Message(role="assistant", content="answer"),
    ]


def test_nil_go_slices_map_to_empty_python_history_and_image_lists():
    messages = prepare_chat_messages(
        ChatPromptInput(
            history=None,
            images=None,
            context_images=None,
            model_supports_vision=True,
        )
    )
    assert [message.role for message in messages] == ["system", "user"]
    assert messages[-1].images == []


def test_prompt_renderer_fills_go_date_placeholders_and_keeps_unknown_tokens():
    now = datetime(2026, 12, 17, 12, 30, tzinfo=timezone.utc)

    result = render_chat_prompt_placeholders(
        "{{current_time}} {{current_week}} {{yesterday}} {{unknown}}",
        {},
        now=now,
    )

    assert result == "2026-12-17 Thursday 2026-12-16 {{unknown}}"
