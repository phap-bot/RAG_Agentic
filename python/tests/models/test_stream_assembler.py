from rag_agentic.models.api import FunctionCall, LLMToolCall, TokenUsage
from rag_agentic.models.stream import (
    Delta,
    FinishReasonIncomplete,
    ResponseType,
    StreamAssembler,
    ToolCallDelta,
)


def apply(assembler, delta):
    return list(assembler.process(delta))


def test_thinking_handoff_and_terminal_sequence_matches_stream_contract():
    assembler = StreamAssembler(model="m")
    events = [
        *assembler.process(Delta(reasoning="think")),
        *assembler.process(Delta(content="answer", finish_reason="stop")),
        *assembler.end(),
    ]
    assert [(event.response_type, event.done, event.content) for event in events] == [
        (ResponseType.THINKING, False, "think"),
        (ResponseType.THINKING, True, ""),
        (ResponseType.ANSWER, True, "answer"),
        (ResponseType.ANSWER, True, ""),
    ]


def test_tool_fragments_merge_by_vendor_index_and_publish_stable_name_once():
    assembler = StreamAssembler(model="m")
    assert apply(assembler, Delta(tool_calls=[ToolCallDelta(index=4, id="c4", name="search")])) == []
    notices = apply(assembler, Delta(tool_calls=[ToolCallDelta(index=4, arguments='{"q":')]))
    assert len(notices) == 1
    assert notices[0].response_type == ResponseType.TOOL_CALL
    assert notices[0].data == {"tool_name": "search", "tool_call_id": "c4"}
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=4, arguments='"x"}')]))
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=1, id="c1", name="weather", arguments="{}")]))
    calls = assembler.ordered_tool_calls()
    assert [(call.id, call.function.name, call.function.arguments) for call in calls] == [
        ("c1", "weather", "{}"),
        ("c4", "search", '{"q":"x"}'),
    ]


def test_argument_fragments_materialize_on_snapshot_without_mutating_prior_snapshots():
    assembler = StreamAssembler()
    apply(
        assembler,
        Delta(tool_calls=[
            ToolCallDelta(index=1, id="one", name="lookup", arguments='{"q":"'),
            ToolCallDelta(index=4, id="four", name="lookup", arguments='{"q":"other"}'),
        ]),
    )
    snapshot = assembler.ordered_tool_calls()

    for fragment in ("中", "🙂", '"}'):
        apply(assembler, Delta(tool_calls=[ToolCallDelta(index=1, arguments=fragment)]))

    assert snapshot[0].function.arguments == '{"q":"'
    current = assembler.ordered_tool_calls()
    assert [call.function.arguments for call in current] == ['{"q":"中🙂"}', '{"q":"other"}']


def test_names_split_into_fragments_and_repeated_full_name_is_not_duplicated():
    assembler = StreamAssembler()
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, id="c", name="get_")]))
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, name="weather")]))
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, name="get_weather")]))
    assert assembler.ordered_tool_calls()[0].function.name == "get_weather"


def test_metadata_can_create_an_ordered_placeholder_and_usage_is_carried_on_end():
    assembler = StreamAssembler(model="m")
    assembler.set_tool_call_metadata(8, {"thought_signature": "sig"})
    assembler.set_usage(TokenUsage(prompt_tokens=9, total_tokens=9))
    assert len(assembler.ordered_tool_calls()) == 1
    assert assembler.ordered_tool_calls()[0].provider_metadata == {"thought_signature": "sig"}
    assembler.reasoning_signature = "signed"
    assembler.reasoning_metadata = {"vendor": {"state": 1}}
    end = list(assembler.end())[-1]
    assert end.usage.prompt_tokens == 9
    assert end.data == {"reasoning_signature": "signed", "reasoning_metadata": {"vendor": {"state": 1}}}


def test_finish_reason_with_tools_emits_terminal_tool_list_even_without_answer_text():
    assembler = StreamAssembler()
    events = list(assembler.process(Delta(
        tool_calls=[ToolCallDelta(index=0, id="c", name="search", arguments="{}")],
        finish_reason="tool_calls",
    )))
    assert events[-1].response_type == ResponseType.ANSWER
    assert events[-1].done is True
    assert [call.id for call in events[-1].tool_calls] == ["c"]


def test_finish_reason_without_content_or_tools_still_emits_done_marker():
    events = list(StreamAssembler().process(Delta(finish_reason="stop")))
    assert len(events) == 1
    assert events[0].response_type == ResponseType.ANSWER
    assert events[0].done is True
    assert events[0].finish_reason == "stop"


def test_eof_without_finish_is_incomplete_and_fail_emits_error_with_partial_calls():
    assembler = StreamAssembler(model="m")
    apply(assembler, Delta(content="partial"))
    eof = list(assembler.end_at_eof())[-1]
    assert eof.finish_reason == FinishReasonIncomplete
    assert eof.done is True

    failed = StreamAssembler()
    apply(failed, Delta(reasoning="thinking"))
    apply(failed, Delta(tool_calls=[ToolCallDelta(index=0, id="c", name="search")]))
    failure = ConnectionError("broken stream")
    failed_events = list(failed.fail(failure))
    assert failed_events[0].response_type == ResponseType.THINKING
    assert failed_events[0].done is True
    error = failed_events[-1]
    assert error.response_type == ResponseType.ERROR
    assert error.content == "broken stream"
    assert error.stream_cause is failure
    assert error.finish_reason == FinishReasonIncomplete
    assert [call.id for call in error.tool_calls] == ["c"]


def test_cancellation_and_consumer_close_mark_the_assembler_aborted():
    cancelled = StreamAssembler(is_cancelled=lambda: True)
    assert list(cancelled.process(Delta(content="hello"))) == []
    assert cancelled.aborted is True

    abandoned = StreamAssembler()
    events = abandoned.process(Delta(content="hello"))
    assert next(events).content == "hello"
    events.close()
    assert abandoned.aborted is True


def test_replace_tool_calls_resets_argument_prefix_without_mutating_input():
    assembler = StreamAssembler()
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, id="old", name="lookup", arguments="stale")]))
    replacement = LLMToolCall(id="new", type="function", function=FunctionCall(name="lookup", arguments='{"q":'))
    assembler.replace_tool_calls([replacement])
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, arguments='"new"}')]))
    assert assembler.ordered_tool_calls()[0].function.arguments == '{"q":"new"}'
    assert replacement.function.arguments == '{"q":'


def test_truncate_for_debug_counts_unicode_code_points():
    assert StreamAssembler.truncate_for_debug("🙂漢字", 2) == "🙂漢...(3 chars)"


def test_protocol_first_event_and_natural_stop_diagnostics(caplog):
    assembler = StreamAssembler(model="m")

    with caplog.at_level("INFO", logger="rag_agentic.models.api"):
        apply(assembler, Delta(reasoning="考える"))
        apply(assembler, Delta(reasoning="more"))
        apply(assembler, Delta(content="answer🙂"))
        apply(assembler, Delta(content="tail"))

    messages = [record.getMessage() for record in caplog.records]
    assert sum("First reasoning chunk at protocol layer" in message for message in messages) == 1
    assert sum("First content chunk at protocol layer" in message for message in messages) == 1
    assert "len=9" in next(message for message in messages if "First reasoning chunk" in message)
    assert "len=10" in next(message for message in messages if "First content chunk" in message)

    caplog.clear()
    with caplog.at_level("INFO", logger="rag_agentic.models.api"):
        apply(assembler, Delta(finish_reason="stop"))
        apply(assembler, Delta(finish_reason="stop"))
    messages = [record.getMessage() for record in caplog.records]
    assert sum("Natural-stop at protocol layer" in message for message in messages) == 1
    assert "thinking_seen=False" in messages[0]
    assert "first_content_seen=True" in messages[0]


def test_natural_stop_reports_thinking_when_reasoning_is_still_open(caplog):
    assembler = StreamAssembler(model="m")
    apply(assembler, Delta(reasoning="plan"))

    with caplog.at_level("INFO", logger="rag_agentic.models.api"):
        apply(assembler, Delta(finish_reason="stop"))

    message = next(
        record.getMessage()
        for record in caplog.records
        if "Natural-stop at protocol layer" in record.getMessage()
    )
    assert "thinking_seen=True" in message
    assert "first_content_seen=False" in message


def test_first_tool_call_diagnostic_is_emitted_once(caplog):
    assembler = StreamAssembler(model="m")
    with caplog.at_level("INFO", logger="rag_agentic.models.api"):
        apply(assembler, Delta(tool_calls=[ToolCallDelta(index=3, id="c3", name="search")]))
        apply(assembler, Delta(tool_calls=[ToolCallDelta(index=3, arguments="{}")]))

    messages = [record.getMessage() for record in caplog.records]
    tool_logs = [message for message in messages if "First tool_calls delta at protocol layer" in message]
    assert len(tool_logs) == 1
    assert "first_id='c3'" in tool_logs[0]
    assert "first_name='search'" in tool_logs[0]


def test_thinking_tool_exposes_only_complete_thought_text_and_handles_surrogate_fragments():
    assembler = StreamAssembler()
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, id="think-1", name="thinking")]))
    first = apply(
        assembler,
        Delta(tool_calls=[ToolCallDelta(index=0, arguments='{"thought":"Think \\ud83d')]),
    )
    assert [event.content for event in first if event.response_type == ResponseType.THINKING] == ["Think "]

    second = apply(
        assembler,
        Delta(tool_calls=[ToolCallDelta(index=0, arguments='\\ude80 carefully"}')]),
    )
    thought = [event for event in second if event.response_type == ResponseType.THINKING]
    assert len(thought) == 1
    assert thought[0].content == "🚀 carefully"
    assert thought[0].data == {"source": "thinking_tool", "tool_call_id": "think-1"}


def test_sandbox_write_tool_streams_only_progress_summaries():
    assembler = StreamAssembler()
    apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, id="write-1", name="write_sandbox_file")]))
    initial = apply(
        assembler,
        Delta(tool_calls=[ToolCallDelta(index=0, arguments='{"path":"/workspace/a.py","content":"')]),
    )
    assert len(initial) == 1
    assert initial[0].data == {
        "tool_name": "write_sandbox_file",
        "tool_call_id": "write-1",
        "arguments": {
            "path": "/workspace/a.py",
            "added_lines": 0,
            "removed_lines": 0,
            "bytes": 0,
        },
    }

    update = apply(assembler, Delta(tool_calls=[ToolCallDelta(index=0, arguments="hello\\nworld")]))
    assert len(update) == 1
    assert update[0].data == {
        "tool_name": "write_sandbox_file",
        "tool_call_id": "write-1",
        "arguments": {
            "path": "/workspace/a.py",
            "added_lines": 2,
            "removed_lines": 0,
            "bytes": len("hello\nworld".encode()),
            "preview": "hello\nworld",
        },
    }
    assert "content" not in update[0].data["arguments"]


def test_sandbox_edit_tool_emits_line_stats_from_argument_json():
    assembler = StreamAssembler()
    events = apply(
        assembler,
        Delta(
            tool_calls=[
                ToolCallDelta(
                    index=3,
                    id="edit-3",
                    name="edit_sandbox_file",
                    arguments=(
                        '{"path":"/workspace/a.py","edits":[{"old_string":"a\\nb\\n",'
                        '"new_string":"a\\nb\\nc\\nd\\n"}]}'
                    ),
                )
            ]
        ),
    )
    assert events[0].data["tool_name"] == "edit_sandbox_file"
    assert events[0].data["arguments"]["path"] == "/workspace/a.py"
    assert events[0].data["arguments"]["removed_lines"] == 2
    assert events[0].data["arguments"]["added_lines"] == 4
