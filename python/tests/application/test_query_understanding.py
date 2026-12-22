from datetime import datetime, timedelta, timezone
from threading import Event

from rag_agentic.application.chat_pipeline import EventManager, QUERY_UNDERSTAND
from rag_agentic.application.query_understanding import (
    ConversationAttachment,
    ConversationImage,
    ConversationTurn,
    QueryUnderstandMemoryContext,
    QueryUnderstandModelRequest,
    QueryUnderstandPluginConfig,
    QueryUnderstandPromptConfig,
    QueryUnderstandPromptRequest,
    QueryUnderstandingState,
    QueryUnderstandingPlugin,
    StoredConversationMessage,
    apply_intent_prompt_override,
    apply_query_understanding_output,
    build_query_understanding_messages,
    build_query_understanding_options,
    build_conversation_attachment_prompt,
    format_conversation_history,
    format_memory_background,
    load_and_process_conversation_history,
    normalize_query_intent,
    parse_query_understanding_output,
    select_query_understanding_model,
)
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.memory import MemoryScope


def test_structured_output_normalizes_aliases_and_intent_labels():
    output = parse_query_understanding_output(
        'preface ```json\n{"rewritten_query":"  find the answer ",'
        '"intent":"KB-SEARCH","image_desc":"chart overview",'
        '"ocr_text":"Total: 42"}\n```'
    )
    assert output is not None
    assert output.rewrite_query == "find the answer"
    assert output.intent == "kb_search"
    assert output.image_description == "chart overview\n\n[OCR]\nTotal: 42"


def test_parse_output_merges_ocr_only_when_not_already_in_description():
    output = parse_query_understanding_output(
        '{"image_description":"A chart says Revenue 42", "ocr":"Revenue 42"}'
    )
    assert output is not None
    assert output.image_description == "A chart says Revenue 42"
    only_ocr = parse_query_understanding_output('{"ocr":"  row 1  "}')
    assert only_ocr is not None
    assert only_ocr.image_description == "row 1"


def test_parse_salvages_truncated_image_description_but_not_rewrite_or_intent():
    state = QueryUnderstandingState(
        rewrite_query="original query", intent="kb_search"
    )
    raw = (
        '{"rewrite_query":"How to read ERR_4012", "intent":"KB_SEARCH",'
        '"image_description":"Screen shows ERR_4012 and retry button'
    )
    assert apply_query_understanding_output(state, raw)
    assert state.rewrite_query == "How to read ERR_4012"
    assert state.intent == "kb_search"
    assert state.image_description == "Screen shows ERR_4012 and retry button"

    state = QueryUnderstandingState(rewrite_query="original query", intent="kb_search")
    assert apply_query_understanding_output(
        state,
        '{"intent":"chitchat","rewrite_query":"truncated rewrite',
    )
    assert state.rewrite_query == "original query"
    assert state.intent == "chitchat"


def test_salvage_preserves_complete_escapes_and_discards_dangling_escape():
    complete = parse_query_understanding_output(
        r'{"rewrite_query":"find C:\\logs\\", "intent":"kb_search",'
        r'"image_description":"C:\\logs\\'
    )
    assert complete is not None
    assert complete.rewrite_query == "find C:\\logs\\"
    assert complete.image_description == "C:\\logs\\"

    dangling = parse_query_understanding_output(
        r'{"rewrite_query":"find C:\\logs\\", "intent":"kb_search",'
        r'"image_description":"C:\\logs' + "\\"
    )
    assert dangling is not None
    assert dangling.rewrite_query == "find C:\\logs\\"
    assert dangling.intent == "kb_search"
    assert dangling.image_description == "C:\\logs"


def test_unparseable_and_blank_output_leave_state_unchanged():
    for raw in ("", "  \n", "The answer is not JSON"):
        state = QueryUnderstandingState(
            rewrite_query="original query", intent="kb_search", image_description="old"
        )
        assert not apply_query_understanding_output(state, raw)
        assert state == QueryUnderstandingState(
            rewrite_query="original query", intent="kb_search", image_description="old"
        )


def test_json_null_matches_go_empty_output_and_resets_classified_state():
    state = QueryUnderstandingState(
        rewrite_query="original query", intent="kb_search", image_description="old"
    )

    assert parse_query_understanding_output("null") is not None
    assert apply_query_understanding_output(state, "null")
    assert state == QueryUnderstandingState(rewrite_query="original query")


def test_unknown_intents_normalize_to_empty_so_retrieval_remains_safe():
    assert normalize_query_intent("KB_SEARCH") == "kb_search"
    assert normalize_query_intent("kb-search") == "kb_search"
    assert normalize_query_intent("Greeting") == "greeting"
    assert normalize_query_intent("search") == ""
    output = parse_query_understanding_output('{"intent":"unexpected"}')
    assert output is not None
    assert output.intent == ""


def test_intent_override_precedence_and_whitespace_contract():
    raw = "  agent prompt\n"
    state = QueryUnderstandingState(
        intent="chitchat", intent_prompt_overrides={"chitchat": raw}
    )
    assert apply_intent_prompt_override(state, {"chitchat": "global"})
    assert state.system_prompt_override == raw

    state = QueryUnderstandingState(
        intent="chitchat", intent_prompt_overrides={"chitchat": " \n "}
    )
    assert apply_intent_prompt_override(state, {"chitchat": "global"})
    assert state.system_prompt_override == "global"

    state = QueryUnderstandingState(intent="greeting")
    assert apply_intent_prompt_override(state, {"greeting": "hello"})
    assert state.system_prompt_override == "hello"
    assert not apply_intent_prompt_override(QueryUnderstandingState(intent="chitchat"))


def test_conversation_history_uses_go_delimiters_and_order():
    history = [ConversationTurn("question 1", "answer 1"), ConversationTurn("q2", "a2")]
    assert format_conversation_history(history) == (
        "------BEGIN------\nUser question: question 1\nAssistant answer: answer 1\n"
        "------END------\n------BEGIN------\nUser question: q2\nAssistant answer: a2\n"
        "------END------\n"
    )
    assert format_conversation_history([]) == ""


class HistoryReader:
    def __init__(self, messages=(), error=None):
        self.messages = messages
        self.error = error
        self.calls = []

    def get_recent_messages_by_session(self, session_id, limit):
        self.calls.append((session_id, limit))
        if self.error:
            raise self.error
        return self.messages


def test_history_loader_groups_complete_turns_in_chronological_order_and_limits():
    start = datetime(2026, 9, 29, 10, tzinfo=timezone.utc)
    reader = HistoryReader(
        [
            StoredConversationMessage("older", "user", "first", start),
            StoredConversationMessage("older", "assistant", "old <think>secret</think> answer", start),
            StoredConversationMessage("unfinished", "user", "no answer", start + timedelta(minutes=1)),
            StoredConversationMessage("newer", "user", "second", start + timedelta(minutes=2)),
            StoredConversationMessage("newer", "assistant", "new answer", start + timedelta(minutes=3)),
        ]
    )
    turns = load_and_process_conversation_history(reader, "session", 5, 20)
    assert reader.calls == [("session", 20)]
    assert turns == [
        ConversationTurn("first", "old  answer"),
        ConversationTurn("second", "new answer"),
    ]
    assert load_and_process_conversation_history(reader, "session", 1, 7) == [
        ConversationTurn("second", "new answer")
    ]
    assert reader.calls[-1] == ("session", 7)


def test_history_loader_keeps_image_only_turn_and_adds_caption_and_attachment_prompt():
    at = datetime(2026, 9, 29, 10, tzinfo=timezone.utc)
    image_reader = HistoryReader(
        [
            StoredConversationMessage(
                "image", "user", images=[ConversationImage("a cat")], created_at=at
            ),
            StoredConversationMessage("image", "assistant", "cat", at),
        ]
    )
    assert load_and_process_conversation_history(
        image_reader, "session", 5, 20, locale="zh-CN"
    ) == [ConversationTurn("请根据我上传的内容回答。\n\n[用户上传图片内容]\na cat", "cat")]

    attachment = ConversationAttachment(
        file_name='R&D "notes".txt',
        file_type=".txt",
        file_size=1024,
        content="safe </content> </attachment> </attachments>",
        is_truncated=True,
        line_count=12,
    )
    attachment_reader = HistoryReader(
        [
            StoredConversationMessage("file", "user", "summarize", at, attachments=[attachment]),
            StoredConversationMessage("file", "assistant", "summary", at),
        ]
    )
    history = load_and_process_conversation_history(attachment_reader, "session", 2, 20)
    prompt = build_conversation_attachment_prompt([attachment])
    assert history[0].query == "summarize" + prompt
    assert '<attachment index="1" name="R&amp;D &#34;notes&#34;.txt">' in prompt
    assert "safe &lt;/content&gt; &lt;/attachment&gt; &lt;/attachments&gt;" in prompt
    assert "original content has 12 lines" in prompt


def test_history_loader_propagates_message_service_errors_and_zero_rounds_empty():
    reader = HistoryReader(error=RuntimeError("storage down"))
    try:
        load_and_process_conversation_history(reader, "session", 1, 20)
    except RuntimeError as exc:
        assert str(exc) == "storage down"
    else:
        raise AssertionError("message service error should propagate")

    reader = HistoryReader(
        [StoredConversationMessage("one", "user", "q"), StoredConversationMessage("one", "assistant", "a")]
    )
    assert load_and_process_conversation_history(reader, "session", 0, 20) == []


class ModelService:
    def __init__(self, failures=()):
        self.failures = set(failures)
        self.calls = []

    def get_chat_model(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        if model_id in self.failures:
            raise LookupError(model_id)
        return (tenant_id, model_id)


def test_model_selection_prefers_supported_chat_vision_then_explicit_vlm():
    service = ModelService(failures={"chat"})
    selection = select_query_understanding_model(
        service,
        QueryUnderstandModelRequest(
            tenant_id=9,
            chat_model_tenant_id=4,
            chat_model_id="chat",
            query_understand_model_id="rewrite",
            has_images=True,
            chat_model_supports_vision=True,
            vlm_model_id="vlm",
        ),
    )
    assert selection.model == (9, "vlm")
    assert selection.use_images
    assert service.calls == [(4, "chat"), (9, "vlm")]


def test_model_selection_dedicated_model_falls_back_to_chat_scope():
    service = ModelService(failures={"rewrite"})
    selection = select_query_understanding_model(
        service,
        QueryUnderstandModelRequest(
            tenant_id=9,
            chat_model_tenant_id=4,
            chat_model_id="chat",
            query_understand_model_id="rewrite",
        ),
    )
    assert selection.model == (4, "chat")
    assert not selection.use_images
    assert service.calls == [(9, "rewrite"), (4, "chat")]


def test_dedicated_model_id_uses_caller_scope_before_chat_owner_fallback():
    service = ModelService()
    selection = select_query_understanding_model(
        service,
        QueryUnderstandModelRequest(
            tenant_id=9,
            chat_model_tenant_id=4,
            chat_model_id="owner",
            query_understand_model_id="owner",
        ),
    )
    assert selection.model == (9, "owner")
    assert service.calls == [(9, "owner")]


def test_prompt_builder_matches_query_markers_attachments_and_image_routing():
    messages = build_query_understanding_messages(
        QueryUnderstandPromptConfig(
            system_prompt="Rewrite {{language}} using {{conversation}}",
            user_prompt="Question: {{query}}",
        ),
        QueryUnderstandPromptRequest(
            query="What is in this?",
            language="en",
            history=[ConversationTurn("Earlier?", "Yes.")],
            images=["data:image/png;base64,abc"],
            attachments_prompt="\n<attached_document name=\"a.pdf\" />",
            memory_background="\n\n<asker_background>radiology</asker_background>",
            use_images=True,
        ),
    )
    assert messages[0].content == (
        "Rewrite en using ------BEGIN------\nUser question: Earlier?\n"
        "Assistant answer: Yes.\n------END------\n"
    )
    assert messages[1].content == (
        'Question: What is in this?\n\n<images_uploaded count="1" />'
        '\n<attached_document name="a.pdf" />\n\n'
        "<asker_background>radiology</asker_background>"
    )
    assert messages[1].images == ["data:image/png;base64,abc"]

    no_vision = build_query_understanding_messages(
        QueryUnderstandPromptConfig(user_prompt="{{query}}"),
        QueryUnderstandPromptRequest(query="Hello", images=("opaque",)),
    )
    assert no_vision[1].content == "Hello\n\n<images_uploaded count=\"1\" />\n<no_document_attached />"
    assert no_vision[1].images == []


def test_query_understanding_options_preserve_go_token_and_thinking_settings():
    text_options = build_query_understanding_options()
    assert text_options.temperature == 0.3
    assert text_options.max_completion_tokens == 150
    assert text_options.thinking is False
    image_options = build_query_understanding_options(use_images=True)
    assert image_options.max_completion_tokens == 2048
    assert image_options.thinking is False


def test_memory_background_is_advisory_context_and_omits_empty_profile():
    assert format_memory_background(None) == ""
    assert format_memory_background(QueryUnderstandMemoryContext(items=(object(),))) == ""
    assert format_memory_background(
        QueryUnderstandMemoryContext(
            background="Works in medical imaging",
            interests=("MRI", "segmentation"),
            documents=("Protocol handbook",),
            items=(object(), object()),
        )
    ) == (
        '\n\n<asker_background note="背景仅用于消解指代和补全检索词，不要当作问题的一部分">'
        "\nWorks in medical imaging\n长期关注：MRI、segmentation"
        "\n常查资料：Protocol handbook\n</asker_background>"
    )


class QueryModel:
    def __init__(self, response=None, error=None):
        self.response = response or ChatResponse()
        self.error = error
        self.calls = []
        self.cancellation_events = []

    def chat(self, messages, options, *, cancellation_event=None):
        self.calls.append((messages, options))
        self.cancellation_events.append(cancellation_event)
        if self.error:
            raise self.error
        return self.response


class StageModelService:
    def __init__(self, models):
        self.models = models
        self.calls = []

    def get_chat_model(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        model = self.models.get((tenant_id, model_id))
        if model is None:
            raise LookupError(model_id)
        return model


class StageMessageService(HistoryReader):
    def __init__(self, messages=(), current=None, error=None):
        super().__init__(messages, error)
        self.current = current
        self.updated_images = None

    def get_message(self, session_id, message_id):
        self.current_call = (session_id, message_id)
        return self.current

    def update_message_images(self, session_id, message_id, images):
        self.updated_images = (session_id, message_id, list(images))


class MemoryContextProvider:
    def retrieval_context_for(self, context):
        self.context = context
        return QueryUnderstandMemoryContext(background="works with MRI")


def test_query_understanding_plugin_runs_pipeline_and_persists_image_caption():
    at = datetime(2026, 9, 29, 10, tzinfo=timezone.utc)
    messages = [
        StoredConversationMessage("previous", "user", "Earlier question", at),
        StoredConversationMessage("previous", "assistant", "Earlier answer", at),
        StoredConversationMessage(
            "image-only",
            "user",
            created_at=at + timedelta(minutes=1),
            images=[ConversationImage("MRI scan")],
        ),
        StoredConversationMessage(
            "image-only", "assistant", "Image answer", at + timedelta(minutes=2)
        ),
    ]
    current = StoredConversationMessage(
        "current", "user", "question", at,
        images=[ConversationImage("old caption"), ConversationImage("second image")],
    )
    message_service = StageMessageService(messages, current)
    model = QueryModel(
        ChatResponse(
            content=(
                '{"rewrite_query":"resolved question","intent":"chitchat",'
                '"image_description":"a measurement chart"}'
            )
        )
    )
    models = StageModelService({(9, "vision"): model})
    memory = MemoryContextProvider()
    background = []
    manager = EventManager()
    QueryUnderstandingPlugin(
        manager,
        models,
        message_service,
        QueryUnderstandPluginConfig(
            prompts=QueryUnderstandPromptConfig(
                system_prompt="History={{conversation}}",
                user_prompt="{{query}}",
            ),
            intent_system_prompts={"chitchat": "global chitchat prompt"},
        ),
        memory_service=memory,
        background_runner=background.append,
    )
    state = QueryUnderstandingState(
        query="What does the chart say?",
        session_id="session",
        tenant_id=9,
        user_message_id="user-message",
        enable_rewrite=True,
        max_rounds=5,
        chat_model_id="chat",
        vlm_model_id="vision",
        images=("data:image/png;base64,abc",),
        language="English",
        locale="zh-CN",
        memory_scope=MemoryScope(9, "principal:alice"),
    )

    assert manager.trigger_pipeline(None, [QUERY_UNDERSTAND], state) is None
    assert state.rewrite_query == "resolved question"
    assert state.intent == "chitchat"
    assert state.image_description == "a measurement chart"
    assert state.system_prompt_override == "global chitchat prompt"
    assert state.history_loaded
    assert state.history == [
        ConversationTurn("Earlier question", "Earlier answer"),
        ConversationTurn(
            "请根据我上传的内容回答。\n\n[用户上传图片内容]\nMRI scan",
            "Image answer",
        ),
    ]
    assert models.calls == [(9, "vision")]
    assert memory.context == MemoryScope(9, "principal:alice")
    assert len(model.calls) == 1
    sent_messages, options = model.calls[0]
    assert "User question: Earlier question" in sent_messages[0].content
    assert "请根据我上传的内容回答。" in sent_messages[0].content
    assert "works with MRI" in sent_messages[1].content
    assert '<images_uploaded count="1" />' in sent_messages[1].content
    assert sent_messages[1].images == ["data:image/png;base64,abc"]
    assert options.max_completion_tokens == 2048
    assert len(background) == 1
    background.pop()()
    assert message_service.current_call == ("session", "user-message")
    assert message_service.updated_images == (
        "session",
        "user-message",
        [ConversationImage("a measurement chart"), ConversationImage("second image")],
    )


def test_query_understanding_plugin_skips_disabled_text_and_continues():
    message_service = StageMessageService(error=AssertionError("history should not load"))
    models = StageModelService({})
    manager = EventManager()
    QueryUnderstandingPlugin(
        manager,
        models,
        message_service,
        QueryUnderstandPluginConfig(),
    )
    state = QueryUnderstandingState(query="original", rewrite_query="stale")
    seen = []

    class Tail:
        def activation_events(self):
            return ["query_understand"]

        def on_event(self, context, event_type, chat_manage, next_plugin):
            seen.append(chat_manage.rewrite_query)
            return next_plugin()

    manager.register(Tail())
    assert manager.trigger(None, "query_understand", state) is None
    assert state.rewrite_query == "original"
    assert seen == ["original"]
    assert models.calls == []
    assert message_service.calls == []


def test_query_understanding_plugin_model_call_failure_keeps_original_query():
    model = QueryModel(error=RuntimeError("provider unavailable"))
    manager = EventManager()
    QueryUnderstandingPlugin(
        manager,
        StageModelService({(9, "chat"): model}),
        StageMessageService(),
        QueryUnderstandPluginConfig(),
    )
    state = QueryUnderstandingState(
        query="original", enable_rewrite=True, max_rounds=0,
        tenant_id=9, chat_model_id="chat", intent="kb_search",
    )
    assert manager.trigger(None, "query_understand", state) is None
    assert state.rewrite_query == "original"
    assert state.intent == "kb_search"


def test_query_understanding_state_keeps_go_retrieval_intent_rules():
    state = QueryUnderstandingState()
    assert state.needs_retrieval()
    state.intent = "clarification"
    assert state.needs_retrieval()
    state.intent = "greeting"
    assert not state.needs_retrieval()
    state.intent = "web_search"
    assert not state.needs_retrieval()
    state.web_search_enabled = True
    assert state.needs_retrieval()


def test_query_understanding_plugin_forwards_request_cancellation_to_model():
    model = QueryModel(ChatResponse(content="not json"))
    manager = EventManager()
    QueryUnderstandingPlugin(
        manager,
        StageModelService({(9, "chat"): model}),
        StageMessageService(),
        QueryUnderstandPluginConfig(),
    )
    cancelled = Event()
    state = QueryUnderstandingState(
        query="question",
        enable_rewrite=True,
        max_rounds=0,
        tenant_id=9,
        chat_model_id="chat",
        cancellation_event=cancelled,
    )
    assert manager.trigger(None, "query_understand", state) is None
    assert model.cancellation_events == [cancelled]
