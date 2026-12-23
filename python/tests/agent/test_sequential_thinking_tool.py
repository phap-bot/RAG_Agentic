from rag_agentic.agent.sequential_thinking_tool import (
    SequentialThinkingTool,
    SequentialThinkingToolSet,
    TOOL_THINKING,
)


def _thought(number: int, total: int = 3, **overrides):
    return {
        "thought": f"step {number}",
        "next_thought_needed": number < total,
        "thought_number": number,
        "total_thoughts": total,
        **overrides,
    }


def test_sequential_thinking_records_progress_and_auto_expands_total():
    tool = SequentialThinkingTool()

    result = tool.execute(_thought(4, total=2))

    assert result.success
    assert result.data == {
        "thought_number": 4,
        "total_thoughts": 4,
        "next_thought_needed": False,
        "branches": [],
        "thought_history_length": 1,
        "display_type": "thinking",
        "thought": "step 4",
        "incomplete_steps": False,
    }
    assert result.output == "Thought process recorded"


def test_sequential_thinking_tracks_revisions_and_branch_names():
    tool = SequentialThinkingTool()
    tool.execute(_thought(1, total=2))

    revised = tool.execute(_thought(2, is_revision=True, revises_thought=1))
    branched = tool.execute(
        _thought(3, total=3, branch_from_thought=1, branch_id="alternative", needs_more_thoughts=True)
    )

    assert revised.success
    assert branched.success
    assert branched.data["branches"] == ["alternative"]
    assert branched.data["thought_history_length"] == 3
    assert branched.data["incomplete_steps"] is True
    assert len(tool.branches["alternative"]) == 1
    assert tool.branches["alternative"][0].thought == "step 3"


def test_sequential_thinking_rejects_invalid_required_fields_without_mutating_history():
    tool = SequentialThinkingTool()

    blank = tool.execute(_thought(1) | {"thought": ""})
    zero = tool.execute(_thought(0))
    malformed = tool.execute(_thought(1) | {"next_thought_needed": "yes"})

    assert not blank.success and "non-empty" in blank.error
    assert not zero.success and "thoughtNumber" in zero.error
    assert not malformed.success and "boolean" in malformed.error
    assert tool.thought_history == []


def test_sequential_thinking_tool_set_exposes_matching_definition_and_handler():
    tool_set = SequentialThinkingToolSet()

    assert [item.function.name for item in tool_set.definitions] == [TOOL_THINKING]
    assert set(tool_set.handlers) == {TOOL_THINKING}
    assert tool_set.handlers[TOOL_THINKING](_thought(1, 1)).success
