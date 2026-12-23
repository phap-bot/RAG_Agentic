from rag_agentic.agent.engine import AgentLoop
from rag_agentic.agent.round_runner import AgentRoundRunner
from rag_agentic.agent.todo_write_tool import (
    TOOL_TODO_WRITE,
    TodoWriteTool,
    TodoWriteToolSet,
)
from rag_agentic.models.api import FunctionCall, FunctionDef, LLMToolCall, Message, Options, Tool
from rag_agentic.models.stream import ResponseType, StreamResponse


def _steps(*statuses):
    return [
        {"id": f"s{index}", "description": f"Task {index}", "status": status}
        for index, status in enumerate(statuses, start=1)
    ]


def test_todo_write_rejects_unknown_step_statuses_without_reporting_completion():
    tool = TodoWriteTool()

    for status in ("", "blocked", "Completed"):
        result = tool.execute({"steps": _steps(status)})
        assert not result.success
        assert f'Invalid status "{status}" for step 1' in result.error
        assert "All tasks completed" not in result.output


def test_todo_write_reports_skipped_steps_separately():
    result = TodoWriteTool().execute({"steps": _steps("completed", "skipped")})

    assert result.success
    assert "⏭️ Skipped: 1" in result.output
    assert "All tasks completed" not in result.output
    assert result.data["steps_json"] == (
        '[{"id":"s1","description":"Task 1","status":"completed"},'
        '{"id":"s2","description":"Task 2","status":"skipped"}]'
    )


def test_todo_write_reports_remaining_work_and_completed_plan():
    pending = TodoWriteTool().execute(
        {"steps": _steps("pending", "in_progress", "completed")}
    )
    completed = TodoWriteTool().execute({"steps": _steps("completed")})

    assert pending.success and "2 tasks remaining" in pending.output
    assert "Start processing 1 pending tasks" in pending.output
    assert completed.success and "All tasks completed" in completed.output
    assert completed.data["plan_created"] is True
    assert completed.data["display_type"] == "plan"
    assert completed.data["total_steps"] == 1


def test_todo_write_without_steps_uses_retrieval_workflow_hint():
    result = TodoWriteTool().execute({"steps": []})

    assert result.success
    assert result.data["task"] == "No task description provided"
    assert "3-7 retrieval tasks" in result.output
    assert "Use search_knowledge" in result.output
    assert result.data["steps_json"] == "[]"


def test_todo_write_execution_preserves_go_zero_values_for_missing_step_fields():
    result = TodoWriteTool().execute({"steps": [{"id": "1", "status": "pending"}]})

    assert result.success
    assert result.data["steps"] == [{"id": "1", "description": "", "status": "pending"}]
    assert result.data["steps_json"] == '[{"id":"1","description":"","status":"pending"}]'


def test_todo_write_execution_accepts_missing_steps_as_nil():
    result = TodoWriteTool().execute({})

    assert result.success
    assert result.data["steps"] is None
    assert result.data["steps_json"] == "null"
    assert result.data["total_steps"] == 0


def test_todo_write_handler_is_only_added_when_selected_in_tool_definitions():
    class Chat:
        def __init__(self):
            self.calls = []

        def chat_stream(self, messages, options=None, *, cancellation_event=None):
            self.calls.append((messages, options))
            if len(self.calls) == 1:
                yield StreamResponse(
                    response_type=ResponseType.ANSWER,
                    tool_calls=[
                        LLMToolCall(
                            id="plan-1",
                            type="function",
                            function=FunctionCall(
                                name=TOOL_TODO_WRITE,
                                arguments='{"steps":[{"id":"1","description":"Search sources","status":"pending"}]}',
                            ),
                        )
                    ],
                    done=True,
                    finish_reason="tool_calls",
                )
            else:
                yield StreamResponse(
                    response_type=ResponseType.ANSWER,
                    content="I will start with the source search.",
                    done=True,
                    finish_reason="stop",
                )

    tool_set = TodoWriteToolSet()
    assert [tool.function.name for tool in tool_set.definitions] == [TOOL_TODO_WRITE]
    assert set(tool_set.handlers) == {TOOL_TODO_WRITE}

    chat = Chat()
    loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2)
    result = loop.run_turn(
        [Message(role="user", content="Research the issue")],
        options=Options(
            tools=[Tool(type="function", function=FunctionDef(name=TOOL_TODO_WRITE))]
        ),
    )

    assert [item.function.name for item in chat.calls[0][1].tools] == [TOOL_TODO_WRITE]
    tool_call = result.state.round_steps[0].tool_calls[0]
    assert tool_call.result.success
    assert tool_call.result.data["display_type"] == "plan"
