from rag_agentic.application.query_understanding import (
    ConversationTurn,
    QueryUnderstandingState,
    apply_intent_prompt_override,
    apply_query_understanding_output,
    format_conversation_history,
    normalize_query_intent,
    parse_query_understanding_output,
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
