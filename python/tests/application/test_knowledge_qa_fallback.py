from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Event

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_prompt import ChatHistoryTurn
from rag_agentic.application.knowledge_qa_fallback import (
    KnowledgeQAFallbackHandler,
    build_fallback_kb_document_listing,
    build_model_fallback_messages,
    make_model_fallback_stream_starter,
    render_model_fallback_prompt,
)
from rag_agentic.models.api import Message
from rag_agentic.models.stream import ResponseType, StreamResponse


class _DirectExecutor:
    def submit(self, function, *args):
        return function(*args)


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


def test_fallback_handler_persists_full_model_answer_before_terminal_event():
    bus = object()
    emitted = []
    persisted = []

    def start_stream(chat, messages):
        assert messages[0].role == "system"
        return iter(
            [
                ChatCompletionStreamEvent("model-1", "final_answer", chat.session_id, "first "),
                ChatCompletionStreamEvent("model-1", "final_answer", chat.session_id, "part", done=True),
            ]
        )

    handler = KnowledgeQAFallbackHandler(
        lambda _kb_id: (),
        lambda actual_bus, event: emitted.append((actual_bus, event)),
        start_model_stream=start_stream,
        finalize_turn=lambda _chat, event: persisted.append(event),
        executor=_DirectExecutor(),
    )
    chat = ChatManage(
        session_id="fallback-session",
        event_bus=bus,
        fallback_strategy="model",
        fallback_prompt="Answer {{query}}",
        query="Question",
        fallback_response="Fixed response",
    )

    handler(None, chat)

    assert chat.chat_response == {"content": "first part"}
    assert [event.content for _, event in emitted] == ["first ", "part"]
    assert all(actual_bus is bus for actual_bus, _ in emitted)
    assert emitted[-1][1].done
    assert emitted[-1][1].data["is_fallback"] is True
    assert persisted[0].content == "first part"
    assert persisted[0].data["is_fallback"] is True


def test_fallback_handler_uses_fixed_response_when_model_start_fails():
    emitted = []
    handler = KnowledgeQAFallbackHandler(
        lambda _kb_id: (),
        lambda _bus, event: emitted.append(event),
        start_model_stream=lambda *_: (_ for _ in ()).throw(OSError("offline")),
        executor=_DirectExecutor(),
    )
    chat = ChatManage(
        session_id="fallback-session",
        event_bus=object(),
        fallback_strategy="model",
        fallback_prompt="Answer {{query}}",
        fallback_response="Fixed response",
    )

    handler(None, chat)

    assert chat.chat_response == {"content": "Fixed response"}
    assert len(emitted) == 1
    assert emitted[0].content == "Fixed response"
    assert emitted[0].done
    assert emitted[0].data["is_fallback"] is True


def test_fallback_stream_starter_reuses_governed_chat_stream_contract():
    calls = []

    class ChatModel:
        def chat_stream(self, messages, options, *, cancellation_event=None):
            calls.append((messages, options, cancellation_event))
            return iter(
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="Fallback answer",
                        done=True,
                    )
                ]
            )

    class ModelService:
        def get_chat_model(self, tenant_id, model_id):
            calls.append((tenant_id, model_id))
            return ChatModel()

    chat = ChatManage(
        session_id="session-llm",
        chat_model_tenant_id=41,
        tenant_id=29,
        chat_model_id="chat-model",
        summary_config={"temperature": 0.25, "max_completion_tokens": 128},
        cancellation_event=None,
    )
    starter = make_model_fallback_stream_starter(ModelService())

    events = list(
        starter(
            chat,
            [Message(role="system", content="Fallback prompt"), Message(role="user", content="Question")],
        )
    )

    assert calls[0] == (41, "chat-model")
    sent_messages, options, cancellation_event = calls[1]
    assert sent_messages[0].content.startswith("Fallback prompt")
    assert options.temperature == 0.25
    assert options.max_completion_tokens == 128
    assert options.thinking is False
    assert cancellation_event is None
    assert events[-1].type == "final_answer"
    assert events[-1].content == "Fallback answer"
    assert events[-1].done
def test_fallback_worker_preserves_request_contextvars():
    trace_context = ContextVar("trace_context", default="missing")
    trace_context.set("trace-123")
    observed = []
    terminal = Event()
    executor = ThreadPoolExecutor(max_workers=1)

    def start_stream(_chat, _messages):
        observed.append(trace_context.get())
        return iter(())

    handler = KnowledgeQAFallbackHandler(
        lambda _kb_id: (),
        lambda _bus, event: terminal.set() if event.done else None,
        start_model_stream=start_stream,
        executor=executor,
    )
    chat = ChatManage(
        session_id="fallback-session",
        event_bus=object(),
        fallback_strategy="model",
        fallback_prompt="Answer {{query}}",
        fallback_response="Fixed response",
    )

    handler(None, chat)

    assert terminal.wait(1)
    assert observed == ["trace-123"]
    handler.close()
    executor.shutdown()
