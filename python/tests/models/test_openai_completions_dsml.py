import json

import pytest

from rag_agentic.models.api import FunctionDef, Options, Tool
from rag_agentic.models.protocols.openai_completions import parse_response
from rag_agentic.models.protocols.openai_completions_dsml import DSMLFilter, extract_dsml_tool_calls


def block(inner=""):
    return (
        '<｜DSML｜function_calls><｜DSML｜invoke name="search">'
        + inner
        + "</｜DSML｜invoke></｜DSML｜function_calls>"
    )


def options(*, parallel_tool_calls=None, tool_choice=""):
    return Options(
        tools=[Tool(type="function", function=FunctionDef(name="search"))],
        parallel_tool_calls=parallel_tool_calls,
        tool_choice=tool_choice,
    )


def test_extracts_complete_call_and_preserves_preamble_and_string_whitespace():
    parameter = '<｜DSML｜parameter name="query" string="true">  001\\path\n  </｜DSML｜parameter>'
    rest, calls = extract_dsml_tool_calls("Think first.\n" + block(parameter), options())
    assert rest == "Think first.\n"
    assert len(calls) == 1
    assert calls[0].id.startswith("call_dsml_")
    assert calls[0].type == "function"
    assert calls[0].function.name == "search"
    assert json.loads(calls[0].function.arguments) == {"query": "  001\\path\n  "}


def test_recovered_arguments_use_go_json_escaping_and_sorted_map_keys():
    parameters = (
        '<｜DSML｜parameter name="z" string="true"><tag>&</｜DSML｜parameter>'
        '<｜DSML｜parameter name="a" string="false">true</｜DSML｜parameter>'
    )
    _, calls = extract_dsml_tool_calls(block(parameters), options())
    assert calls[0].function.arguments == r'{"a":true,"z":"\u003ctag\u003e\u0026"}'


@pytest.mark.parametrize(
    ("content", "wanted"),
    [
        (block(), [{}]),
        (
            block('<｜DSML｜parameter name="id" string="false">9007199254740993</｜DSML｜parameter>'),
            [{"id": 9007199254740993}],
        ),
        (
            block('<｜DSML｜parameter name="filter" string="false">{"x":1.234567890123456789}</｜DSML｜parameter>'),
            [{"filter": {"x": 1.2345678901234567}}],
        ),
        (
            block('<｜DSML｜parameter name="value">plain</｜DSML｜parameter>'),
            [{"value": "plain"}],
        ),
    ],
)
def test_extracts_parameters_and_keeps_json_numbers_exact(content, wanted):
    _, calls = extract_dsml_tool_calls(content, options())
    assert len(calls) == 1
    assert json.loads(calls[0].function.arguments) == wanted[0]
    if "9007199254740993" in content:
        assert "9007199254740993" in calls[0].function.arguments
    if "1.234567890123456789" in content:
        assert "1.234567890123456789" in calls[0].function.arguments


def test_recovers_parallel_calls_and_ascii_or_doubled_bar_variants():
    inner = (
        '<｜DSML｜invoke name="search"><｜DSML｜parameter name="q" string="true">a'
        '</｜DSML｜parameter></｜DSML｜invoke>'
        '<｜DSML｜invoke name="search"><｜DSML｜parameter name="q" string="true">b'
        '</｜DSML｜parameter></｜DSML｜invoke>'
    )
    rest, calls = extract_dsml_tool_calls("<｜DSML｜function_calls>" + inner + "</｜DSML｜function_calls>", options())
    assert rest == ""
    assert [json.loads(call.function.arguments) for call in calls] == [{"q": "a"}, {"q": "b"}]

    doubled = block().replace("<｜DSML｜", "<｜｜DSML｜｜").replace("</｜DSML｜", "</｜｜DSML｜｜")
    doubled = doubled.replace("function_calls", "calls")
    assert len(extract_dsml_tool_calls(doubled, options())[1]) == 1
    ascii_block = block().replace("｜", "|")
    assert len(extract_dsml_tool_calls(ascii_block, options())[1]) == 1


@pytest.mark.parametrize(
    "content",
    [
        "Example: " + block(),
        "    " + block(),
        "Example:\n```xml\n" + block() + "\n```",
        block() + "\nmore explanation",
        block('<｜DSML｜parameter name="x" string="false">{bad}</｜DSML｜parameter>'),
        block('<｜DSML｜parameter name="x">a</｜DSML｜parameter>' * 2),
        block().replace("search", "unknown"),
        block().replace("</｜DSML｜function_calls>", ""),
    ],
)
def test_keeps_ambiguous_or_malformed_dsml_visible(content):
    rest, calls = extract_dsml_tool_calls(content, options())
    assert rest == content
    assert calls == []


def test_recovery_requires_declared_allowed_tool_and_permitted_parallelism():
    content = block()
    assert extract_dsml_tool_calls(content, None) == (content, [])
    assert extract_dsml_tool_calls(content, Options()) == (content, [])
    assert extract_dsml_tool_calls(content, options(tool_choice="none")) == (content, [])
    assert extract_dsml_tool_calls(content, options(tool_choice="other")) == (content, [])
    assert len(extract_dsml_tool_calls(content, options(tool_choice="search"))[1]) == 1


def test_parallel_disabled_rejects_multiple_calls_and_non_function_tools_are_not_allowed():
    inner = '<｜DSML｜invoke name="search"></｜DSML｜invoke>' * 2
    content = "<｜DSML｜function_calls>" + inner + "</｜DSML｜function_calls>"
    assert extract_dsml_tool_calls(content, options(parallel_tool_calls=False)) == (content, [])
    other = Options(tools=[Tool(type="custom", function=FunctionDef(name="search"))])
    assert extract_dsml_tool_calls(block(), other) == (block(), [])


def test_stream_filter_holds_partial_markers_and_recovers_on_flush():
    content = "Preamble\n" + block()
    flt = DSMLFilter(options())
    visible = "".join(flt.feed(char) for char in content)
    tail, calls = flt.flush(recover_calls=True)
    assert visible == "Preamble\n"
    assert tail == ""
    assert len(calls) == 1


def test_stream_filter_releases_plain_text_when_marker_is_incomplete_or_tool_calls_disabled():
    for opts, content in ((options(), "a < b and <c"), (Options(), block())):
        flt = DSMLFilter(opts)
        visible = flt.feed(content)
        tail, calls = flt.flush(recover_calls=True)
        assert visible + tail == content
        assert calls == []


def test_stream_filter_leaves_held_markup_visible_when_recovery_is_not_allowed_at_finish():
    content = "Preamble\n" + block()
    flt = DSMLFilter(options())
    visible = "".join(flt.feed(char) for char in content)
    tail, calls = flt.flush(recover_calls=False)
    assert visible + tail == content
    assert calls == []


def test_non_stream_response_recovers_dsml_only_for_tool_termination():
    response = '{"choices":[{"message":{"content":' + json.dumps(block()) + ',"tool_calls":[]},"finish_reason":"stop"}]}'
    parsed = parse_response(response, options=options())
    assert parsed.content == ""
    assert parsed.finish_reason == "tool_calls"
    assert len(parsed.tool_calls) == 1

    native = (
        '{"choices":[{"message":{"content":' + json.dumps(block())
        + ',"tool_calls":[{"id":"native","function":{"name":"search","arguments":"{}"}}]},'
        + '"finish_reason":"stop"}]}'
    )
    parsed_native = parse_response(native, options=options())
    assert parsed_native.content == ""
    assert parsed_native.finish_reason == "stop"
    assert [call.id for call in parsed_native.tool_calls] == ["native"]


def test_non_stream_response_does_not_recover_dsml_when_finish_reason_is_not_terminal_tool_state():
    response = '{"choices":[{"message":{"content":' + json.dumps(block()) + '},"finish_reason":"length"}]}'
    parsed = parse_response(response, options=options())
    assert parsed.content == block()
    assert parsed.tool_calls == []
