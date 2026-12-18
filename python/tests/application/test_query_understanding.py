from rag_agentic.application.query_understanding import (
    ConversationTurn,
    QueryUnderstandMemoryContext,
    QueryUnderstandModelRequest,
    QueryUnderstandPromptConfig,
    QueryUnderstandPromptRequest,
    QueryUnderstandingState,
    apply_intent_prompt_override,
    apply_query_understanding_output,
    build_query_understanding_messages,
    build_query_understanding_options,
    format_conversation_history,
    format_memory_background,
    normalize_query_intent,
    parse_query_understanding_output,
    select_query_understanding_model,
)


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
