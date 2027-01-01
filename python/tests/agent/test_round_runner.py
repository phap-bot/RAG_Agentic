import unittest
import json
from threading import Barrier, Event, Lock
from time import sleep
from unittest.mock import patch

from rag_agentic.agent.round_runner import (
    AgentRoundRunner,
    IncompleteLLMStreamError,
    RoundAction,
    StreamEventSinkError,
    ToolCallContext,
    TRUNCATED_ANSWER_FALLBACK,
    normalize_tool_call_id,
)
from rag_agentic.agent.suspend import RunSnapshot
from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compaction_overflow import is_overflow_error
from rag_agentic.agent.compactor import CompactionReason, CompactionResult
from rag_agentic.agent.context_window import ContextWindowController
from rag_agentic.agent.empty_response_retry import EMPTY_RESPONSE_RETRY_NOTICE, STALLED_ANSWER_FALLBACK
from rag_agentic.agent.llm_retry import RoutedStreamError
from rag_agentic.agent.protocol_artifact import (
    ProtocolAnswerGuard,
    ProtocolArtifactError,
    is_protocol_artifact,
    sanitize_assistant_history,
)
from rag_agentic.agent.token import Estimator
from rag_agentic.models.agent import (
    AgentState,
    AgentStep,
    AgentToolCall,
    BackgroundInjection,
    ToolResult,
)
from rag_agentic.models.api import FunctionCall, FunctionDef, LLMToolCall, Message, Options, TokenUsage, Tool
from rag_agentic.models.model_context import ChunkReference
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.models.stream import ResponseType, StreamResponse


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        yield from result


class PromptDeltaChat:
    """Report prompt growth from appended transcript messages between calls."""

    def __init__(self, estimator, first_response, base_prompt_tokens=1_000):
        self.estimator = estimator
        self.first_response = first_response
        self.base_prompt_tokens = base_prompt_tokens
        self.previous_sent_count = 0
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        if len(self.calls) == 1:
            self.previous_sent_count = len(messages)
            yield self.first_response
            return
        appended = messages[self.previous_sent_count :]
        estimated = sum(self.estimator.estimate_message(message) for message in appended)
        prompt_tokens = self.base_prompt_tokens + round(estimated * 0.6)
        yield answer(
            "Done",
            usage=TokenUsage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens + 20),
        )


class NoWaitRoundRunner(AgentRoundRunner):
    def _wait_for_retry(self, delay_seconds, cancellation_event):
        return cancellation_event is not None and cancellation_event.is_set()


class StubCompactor:
    def __init__(self, settings, results):
        self.settings = settings
        self.results = list(results)
        self.calls = []

    def compact(self, messages, reason, *, cancellation_event=None):
        self.calls.append((messages, reason, cancellation_event))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class ContextAwareTool:
    def __init__(self):
        self.context = None

    def execute_with_context(self, arguments, context):
        self.context = context
        return ToolResult(success=True, output=str(arguments))


def compaction_result(messages, before=12_000, after=5_000, reason=CompactionReason.THRESHOLD):
    return CompactionResult(
        messages=messages,
        summary="short summary",
        reason=reason,
        tokens_before=before,
        tokens_after=after,
        messages_before=3,
        messages_after=len(messages),
    )


def answer(content="", *, finish="stop", calls=None, usage=None):
    return StreamResponse(
        response_type=ResponseType.ANSWER,
        content=content,
        tool_calls=calls,
        usage=usage,
        done=True,
        finish_reason=finish,
    )


def llm_call(call_id="call_a", name="search", args='{"query":"rag"}'):
    return LLMToolCall(
        id=call_id,
        type="function",
        function=FunctionCall(name=name, arguments=args),
        provider_metadata={"provider": {"opaque": True}},
    )


class RoundRunnerTests(unittest.TestCase):
    def test_tool_base_exception_is_contained_as_sanitized_failure(self):
        class ToolPanic(BaseException):
            pass

        def panic(_arguments):
            raise ToolPanic("private adapter state")

        runner = AgentRoundRunner(
            FakeChat([[answer(calls=[llm_call()])]]),
            {"search": panic},
        )

        outcome = runner.run_round([], AgentState())

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        result = outcome.step.tool_calls[0].result
        self.assertIsNotNone(result)
        self.assertFalse(result.success)
        self.assertEqual("tool search failed with an internal error", result.error)
        self.assertNotIn("private adapter state", result.error)

    def test_parallel_tool_panic_does_not_escape_executor_future(self):
        class ToolPanic(BaseException):
            pass

        def read_file(arguments):
            if arguments["path"] == "panic":
                raise ToolPanic("private worker state")
            return ToolResult(success=True, output=arguments["path"])

        chat = FakeChat(
            [[answer(calls=[
                llm_call("read_1", "read_file", '{"path":"panic"}'),
                llm_call("read_2", "read_file", '{"path":"healthy"}'),
            ])]]
        )
        state = AgentState()

        outcome = AgentRoundRunner(
            chat,
            {"read_file": read_file},
            parallel_tool_calls=True,
            max_parallel_tool_calls=2,
        ).run_round([], state)

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        self.assertEqual(2, len(outcome.step.tool_calls))
        self.assertFalse(outcome.step.tool_calls[0].result.success)
        self.assertEqual("tool read_file failed with an internal error", outcome.step.tool_calls[0].result.error)
        self.assertTrue(outcome.step.tool_calls[1].result.success)
        self.assertEqual("healthy", outcome.step.tool_calls[1].result.output)

    def test_tool_schema_casts_arguments_before_handler_execution(self):
        received = []
        runner = AgentRoundRunner(
            FakeChat([[answer(calls=[llm_call(name="search", args='{"enabled":"yes"}')])]]),
            {"search": lambda args: (received.append(args) or ToolResult(success=True))},
        )
        options = Options(tools=[Tool(
            type="function",
            function=FunctionDef("search", parameters={
                "type": "object",
                "properties": {"enabled": {"type": "boolean"}},
                "required": ["enabled"],
            }),
        )])

        state = AgentState()
        runner.run_round([], state, options=options)

        self.assertEqual([{"enabled": True}], received)
        self.assertTrue(state.round_steps[0].tool_calls[0].result.success)

    def test_invalid_tool_arguments_are_model_visible_and_skip_handler(self):
        calls = []
        runner = AgentRoundRunner(
            FakeChat([[answer(calls=[llm_call(name="search", args='{"count":"many"}')])]]),
            {"search": lambda args: (calls.append(args) or ToolResult(success=True))},
        )
        options = Options(tools=[Tool(
            type="function",
            function=FunctionDef("search", parameters={
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            }),
        )])

        state = AgentState()
        runner.run_round([], state, options=options)

        result = state.round_steps[0].tool_calls[0].result
        self.assertFalse(result.success)
        self.assertIn("should be type 'integer'", result.error)
        self.assertEqual([], calls)

    def test_tool_argument_trailing_comma_is_repaired_before_execution(self):
        received = []
        runner = AgentRoundRunner(
            FakeChat(
                [[answer(calls=[llm_call(args='{"query":"rag",}')])]]
            ),
            {"search": lambda args: (received.append(args) or ToolResult(success=True))},
        )

        state = AgentState()
        runner.run_round([], state)

        self.assertEqual([{"query": "rag"}], received)
        self.assertTrue(state.round_steps[0].tool_calls[0].result.success)

    def test_unrepairable_tool_arguments_remain_model_visible_and_skip_handler(self):
        invoked = []
        runner = AgentRoundRunner(
            FakeChat(
                [[answer(calls=[llm_call(args="{query: rag}")])]]
            ),
            {"search": lambda args: (invoked.append(args) or ToolResult(success=True))},
        )

        state = AgentState()
        runner.run_round([], state)

        self.assertEqual([], invoked)
        result = state.round_steps[0].tool_calls[0].result
        self.assertFalse(result.success)
        self.assertIn("Invalid tool arguments", result.error)

    def test_tool_arguments_closed_by_repair_are_refused_as_truncated(self):
        invoked = []
        runner = AgentRoundRunner(
            FakeChat(
                [[answer(finish="stop", calls=[llm_call(args='{"query":"partial')])]]
            ),
            {"search": lambda args: (invoked.append(args) or ToolResult(success=True))},
        )

        state = AgentState()
        runner.run_round([], state)

        self.assertEqual([], invoked)
        recorded = state.round_steps[0].tool_calls[0]
        self.assertEqual({"_raw": '{"query":"partial'}, recorded.args)
        self.assertFalse(recorded.result.success)
        self.assertIn("output was cut off", recorded.result.error)

    def test_tool_specific_validator_takes_precedence_over_schema(self):
        class ValidatedTool:
            def validate_arguments(self, _arguments):
                raise ValueError("target-specific validation failed")

            def __call__(self, _arguments):
                self.called = True
                return ToolResult(success=True)

        handler = ValidatedTool()
        runner = AgentRoundRunner(
            FakeChat([[answer(calls=[llm_call(name="custom", args='{"count":1}')])]]),
            {"custom": handler},
        )
        options = Options(tools=[Tool(
            type="function",
            function=FunctionDef("custom", parameters={
                "type": "object",
                "properties": {"count": {"type": "string"}},
            }),
        )])

        state = AgentState()
        runner.run_round([], state, options=options)

        result = state.round_steps[0].tool_calls[0].result
        self.assertFalse(result.success)
        self.assertIn("target-specific validation failed", result.error)
        self.assertFalse(getattr(handler, "called", False))

    def test_tool_results_are_capped_and_handlers_receive_output_budget(self):
        class BudgetedTool:
            def output_limit_chars(self, _arguments):
                return 600

            def execute_with_context(self, _arguments, context):
                self.context = context
                return ToolResult(
                    success=True,
                    output="H" * 1_000 + "T" * 1_000,
                    error="E" * 1_000,
                )

        handler = BudgetedTool()
        runner = AgentRoundRunner(
            FakeChat([[answer(calls=[llm_call(name="budgeted")])]]),
            {},
            max_tool_output_chars=400,
        )
        state = AgentState()

        runner.run_round([], state, extra_tool_handlers={"budgeted": handler})

        result = state.round_steps[0].tool_calls[0].result
        self.assertEqual(600, handler.context.output_budget)
        self.assertLessEqual(len(result.output), 600)
        self.assertLessEqual(len(result.error), 600)
        self.assertTrue(result.output.startswith("H"))
        self.assertTrue(result.output.endswith("T"))
        self.assertIn("output truncated", result.output)

    def test_live_rounds_calibrate_context_estimator_from_provider_prompt_deltas(self):
        estimator = Estimator()
        settings = CompactionSettings(
            enabled=False,
            max_context_tokens=100_000,
            reserve_tokens=1_000,
            keep_recent_tokens=10_000,
        ).normalize()
        controller = ContextWindowController(None, estimator, settings=settings)
        first_response = answer(
            calls=[llm_call()],
            finish="tool_calls",
            usage=TokenUsage(prompt_tokens=1_000, total_tokens=1_020),
        )
        chat = PromptDeltaChat(estimator.unscaled(), first_response)
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _args: ToolResult(
                success=True,
                output="合同约定乙方应在验收合格后三十日内支付剩余款项。" * 80,
            )},
            context_controller=controller,
        )
        state = AgentState()
        messages = [
            Message(role="system", content="Agent instructions"),
            Message(role="user", content="When is the payment due?"),
        ]

        first = runner.run_round(messages, state)
        self.assertEqual(RoundAction.CONTINUE, first.action)
        second = runner.run_round(first.messages, state)

        self.assertEqual(RoundAction.FINISH, second.action)
        self.assertAlmostEqual(0.6, estimator.scale, places=2)
        self.assertAlmostEqual(0.6, state.turn_usage.context_token_scale, places=2)

    def test_contextual_tool_handler_receives_stable_call_and_turn_identity(self):
        chat = FakeChat([
            [answer(calls=[llm_call("provider-call-17", "wait_agent", '{"timeout_ms":1000}')])],
            [answer("done")],
        ])
        handler = ContextAwareTool()
        state = AgentState()

        outcome = AgentRoundRunner(chat, {}).run_round(
            [],
            state,
            extra_tool_handlers={"wait_agent": handler},
            collaboration_snapshot=RunSnapshot(
                query="Question",
                current_round=0,
                collaboration_wait=True,
                collaboration_cursor=5,
                request={"agent_id": "agent-1"},
            ),
            session_id="session-7",
            message_id="message-9",
        )

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        self.assertEqual("provider-call-17", handler.context.tool_call_id)
        self.assertEqual(0, handler.context.iteration)
        self.assertEqual("session-7", handler.context.session_id)
        self.assertEqual("message-9", handler.context.message_id)
        self.assertTrue(state.round_steps[0].tool_calls[0].result.success)
        saved = RunSnapshot.from_wire(json.loads(handler.context.snapshot_bytes))
        self.assertTrue(saved.collaboration_wait)
        self.assertFalse(saved.between_rounds)
        self.assertEqual("wait_agent", saved.pending_round.calls[0].name)
        self.assertEqual(0, saved.pending_round.blocked_index)
        self.assertEqual(5, saved.collaboration_cursor)
        self.assertEqual({"agent_id": "agent-1"}, saved.request)

    def test_tool_deadline_signals_contextual_handler_and_marks_late_result_failed(self):
        class SlowTool:
            execution_timeout = 0.02

            def execute_with_context(self, _arguments, context):
                self.context = context
                context.cancellation_event.wait(timeout=1)
                return ToolResult(success=True, output="late result")

        chat = FakeChat([[answer(calls=[llm_call(name="slow_tool")])]])
        handler = SlowTool()
        state = AgentState()
        with patch(
            "rag_agentic.agent.round_runner.tool_execution_timeout",
            return_value=0.02,
        ):
            AgentRoundRunner(chat, {}).run_round(
                [], state, extra_tool_handlers={"slow_tool": handler}
            )

        result = state.round_steps[0].tool_calls[0].result
        self.assertFalse(result.success)
        self.assertIn("timed out after 0.02 seconds", result.error)
        self.assertTrue(handler.context.cancellation_event.timed_out)
        self.assertIsNone(handler.context.approval_cancellation_event)

    def test_fresh_execution_window_resets_deadline_but_keeps_parent_cancellation(self):
        parent = Event()
        original = ToolCallContext(
            "call", 0, approval_cancellation_event=parent,
            execution_timeout_seconds=0.01,
        )
        expired = original.fresh_execution_scope()
        sleep(0.02)
        renewed = expired.fresh_execution_scope(after_approval=True)

        self.assertTrue(expired.cancellation_event.timed_out)
        self.assertFalse(renewed.cancellation_event.is_set())
        self.assertIs(parent, renewed.approval_event())
        parent.set()
        self.assertTrue(renewed.cancellation_event.is_set())
        self.assertFalse(renewed.cancellation_event.timed_out)

    def test_approved_handler_can_return_after_original_tool_deadline(self):
        class ApprovedTool:
            def execute_with_context(self, _arguments, context):
                sleep(0.02)
                context.fresh_execution_scope(after_approval=True)
                return ToolResult(success=True, output="completed")

        chat = FakeChat([[answer(calls=[llm_call(name="approved_tool")])]])
        state = AgentState()
        with patch(
            "rag_agentic.agent.round_runner.tool_execution_timeout",
            return_value=0.01,
        ):
            AgentRoundRunner(chat, {}).run_round(
                [], state, extra_tool_handlers={"approved_tool": ApprovedTool()}
            )

        result = state.round_steps[0].tool_calls[0].result
        self.assertTrue(result.success)
        self.assertEqual("completed", result.output)

    def test_non_wait_collaboration_tools_receive_resume_snapshot(self):
        chat = FakeChat([[answer(calls=[llm_call("approval-call", "write_file", '{"path":"a"}')])]])
        handler = ContextAwareTool()

        AgentRoundRunner(chat, {}).run_round(
            [],
            AgentState(),
            extra_tool_handlers={"write_file": handler},
            collaboration_snapshot=RunSnapshot(
                query="Write a file",
                collaboration_cursor=3,
                request={"agent_id": "child-agent"},
            ),
            session_id="child-session",
            message_id="child-message",
        )

        saved = RunSnapshot.from_wire(json.loads(handler.context.snapshot_bytes))
        self.assertFalse(saved.collaboration_wait)
        self.assertEqual(3, saved.collaboration_cursor)
        self.assertEqual("write_file", saved.pending_round.calls[0].name)

    def test_provider_request_uses_sanitized_copy_not_mutated_agent_transcript(self):
        messages = [Message(role="user", content="summary"), Message(role="user", content="current question")]
        chat = FakeChat([[answer("answer")]])

        outcome = AgentRoundRunner(chat, {}).run_round(messages, AgentState())

        self.assertEqual(2, len(chat.calls[0][0]))
        self.assertEqual("system", chat.calls[0][0][0].role)
        self.assertIn("Source handling protocol", chat.calls[0][0][0].content)
        self.assertEqual("summary\n\ncurrent question", chat.calls[0][0][1].content)
        self.assertEqual(2, len(messages))
        self.assertEqual(2, len(outcome.messages))

    def test_model_context_encodes_request_and_decodes_split_answer_handles_before_events(self):
        resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
        context = ModelContextRegistry()
        context.resources.encode_text(resource)
        context.register_document("doc-real")
        context.register_chunk(ChunkReference(chunk_id="chunk-real", document_title="Doc"))
        messages = [Message(role="user", content=f"Open {resource} weknora://doc/doc-real")]
        chat = FakeChat(
            [[
                StreamResponse(response_type=ResponseType.ANSWER, content="Image res:/"),
                StreamResponse(
                    response_type=ResponseType.ANSWER,
                    content='/0001 <ref id="chunk:/',
                ),
                answer('/1"/>'),
            ]]
        )
        events = []
        runner = AgentRoundRunner(chat, {}, model_context=context)

        outcome = runner.run_round(messages, AgentState(), on_event=events.append)

        sent_message = chat.calls[0][0][1]
        self.assertIn("Source handling protocol", chat.calls[0][0][0].content)
        self.assertIn("res://0001", sent_message.content)
        self.assertIn("doc://1", sent_message.content)
        self.assertEqual(
            'Image resource://AbCdEfGhIjKlMnOpQrStUv <kb doc="Doc" chunk_id="chunk-real" />',
            outcome.response.content,
        )
        streamed = "".join(event.content for event in events if event.kind == "answer")
        self.assertEqual(outcome.response.content, streamed)
        self.assertNotIn("res://", streamed)
        self.assertNotIn("chunk://", streamed)
        self.assertNotIn("<ref", streamed)

    def test_unresolved_handles_block_tool_execution_except_web_fetch_validation(self):
        calls_seen = []
        blocked_chat = FakeChat(
            [[answer("", finish="tool_calls", calls=[llm_call(name="read_document", args='{"id":"doc://99"}')])]]
        )
        blocked_runner = AgentRoundRunner(
            blocked_chat,
            {"read_document": lambda args: calls_seen.append(args) or ToolResult(success=True)},
        )
        blocked = blocked_runner.run_round([], AgentState())
        failed = blocked.state.round_steps[-1].tool_calls[0].result
        self.assertEqual([], calls_seen)
        self.assertIn("unresolved model handles: doc://99", failed.error)

        fetch_chat = FakeChat(
            [[answer("", finish="tool_calls", calls=[llm_call(name="web_fetch", args='{"url":"url://999"}')])]]
        )
        fetch_runner = AgentRoundRunner(
            fetch_chat,
            {"web_fetch": lambda args: calls_seen.append(args) or ToolResult(success=True, output="checked")},
        )
        fetched = fetch_runner.run_round([], AgentState())
        self.assertEqual([{"url": "url://999"}], calls_seen)
        self.assertTrue(fetched.state.round_steps[-1].tool_calls[0].result.success)

    def test_tool_call_round_strips_inline_think_from_step_content(self):
        chat = FakeChat(
            [[
                answer(
                    "<think>private plan</think>Working on it.",
                    finish="tool_calls",
                    calls=[llm_call()],
                )
            ]]
        )
        outcome = AgentRoundRunner(
            chat,
            {"search": lambda _: ToolResult(success=True, output="found")},
        ).run_round([], AgentState())

        step = outcome.state.round_steps[0]
        self.assertEqual("Working on it.", step.thought)
        self.assertEqual("private plan", step.reasoning_content)
        self.assertNotIn("private plan", step.thought)

    def test_natural_answer_stream_strips_inline_think_and_updates_state(self):
        usage = TokenUsage(prompt_tokens=80, completion_tokens=12, total_tokens=92)
        chat = FakeChat([[answer("<think>private plan</think>42", usage=usage)]])
        runner = AgentRoundRunner(chat, {})
        events = []
        state = AgentState()

        outcome = runner.run_round([], state, on_event=events.append)

        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertEqual("42", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(1, len(state.round_steps))
        self.assertEqual((80, 12, 92), (
            state.turn_usage.prompt_tokens,
            state.turn_usage.completion_tokens,
            state.turn_usage.total_tokens,
        ))
        self.assertTrue(any(event.kind == "thinking" and event.content == "private plan" for event in events))
        self.assertTrue(any(event.kind == "answer" and event.content == "42" for event in events))
        self.assertTrue(events[-1].done)

    def test_streamed_tool_and_thinking_events_keep_go_compatible_identity(self):
        chat = FakeChat([[
            StreamResponse(
                response_type=ResponseType.TOOL_CALL,
                data={"tool_call_id": "call_1", "tool_name": "write_file"},
            ),
            StreamResponse(
                response_type=ResponseType.TOOL_CALL,
                data={
                    "tool_call_id": "call_1",
                    "tool_name": "write_file",
                    "arguments": {"path": "notes.txt"},
                },
            ),
            StreamResponse(
                response_type=ResponseType.THINKING,
                content="Planning",
                data={"source": "thinking_tool", "tool_call_id": "call_1"},
            ),
            StreamResponse(
                response_type=ResponseType.THINKING,
                content=" the write",
                data={"source": "thinking_tool", "tool_call_id": "call_1"},
            ),
            answer("done"),
        ]])
        runner = AgentRoundRunner(chat, {})
        events = []

        runner.collect_response(
            [], None, iteration=3, on_event=events.append, cancellation_event=None
        )

        tool_events = [event for event in events if event.kind == "tool_call"]
        self.assertEqual(2, len(tool_events))
        self.assertEqual(
            ["call_1-tool-call-pending", "call_1-tool-call-progress"],
            [event.event_id for event in tool_events],
        )
        self.assertEqual(
            {"tool_call_id": "call_1", "tool_name": "write_file", "iteration": 3},
            tool_events[0].data,
        )
        self.assertEqual({"path": "notes.txt"}, tool_events[1].data["arguments"])
        thoughts = [event for event in events if event.kind == "thinking"]
        self.assertEqual(["call_1-thinking-tool"] * 2, [event.event_id for event in thoughts])
        self.assertEqual(["Planning", " the write"], [event.content for event in thoughts])

    def test_tool_round_executes_json_call_and_appends_provider_compatible_messages(self):
        call = llm_call()
        chat = FakeChat([[answer("Searching", calls=[call])]])
        invoked = []

        def search(args):
            invoked.append(dict(args))
            return ToolResult(success=True, output="Found two sources")

        state = AgentState()
        outcome = AgentRoundRunner(chat, {"search": search}).run_round([], state)

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        self.assertEqual(1, state.current_round)
        self.assertEqual([{"query": "rag"}], invoked)
        self.assertEqual(1, len(state.round_steps))
        recorded = state.round_steps[0].tool_calls[0]
        self.assertEqual("call_a", recorded.id)
        self.assertEqual({"query": "rag"}, recorded.args)
        self.assertTrue(recorded.result.success)
        assistant, tool_result = outcome.messages
        self.assertEqual("assistant", assistant.role)
        self.assertEqual("Searching", assistant.content)
        self.assertEqual('{"query":"rag"}', assistant.tool_calls[0].function.arguments)
        self.assertEqual(call.provider_metadata, assistant.tool_calls[0].provider_metadata)
        self.assertEqual("tool", tool_result.role)
        self.assertEqual("Found two sources", tool_result.content)
        self.assertEqual(recorded.id, tool_result.tool_call_id)

    def test_tool_execution_emits_call_and_result_events(self):
        chat = FakeChat([[answer("", finish="tool_calls", calls=[llm_call()])]])
        events = []
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _args: ToolResult(success=True, output="Found two sources")},
        )

        outcome = runner.run_round(
            [Message(role="user", content="Question")],
            AgentState(),
            on_event=events.append,
        )

        tool_events = [event for event in events if event.kind in {"tool_call", "tool_result"}]
        self.assertEqual(["tool_call", "tool_result"], [event.kind for event in tool_events])
        self.assertEqual("call_a", tool_events[0].data["tool_call_id"])
        self.assertEqual("search", tool_events[0].data["tool_name"])
        self.assertEqual("Calling tool: search", tool_events[0].content)
        self.assertEqual("call_a", tool_events[1].data["tool_call_id"])
        self.assertEqual("Found two sources", tool_events[1].data["output"])
        self.assertEqual(1, len(outcome.step.tool_calls))

    def test_tool_call_event_redacts_sandbox_write_body(self):
        content = "sensitive generated content\nsecond line\n"
        chat = FakeChat([[
            answer(
                "",
                finish="tool_calls",
                calls=[llm_call("write-1", "write_sandbox_file", json.dumps({
                    "path": "notes.txt",
                    "content": content,
                    "mode": "overwrite",
                }))],
            )
        ]])
        events = []
        runner = AgentRoundRunner(
            chat,
            {"write_sandbox_file": lambda _args: ToolResult(success=True)},
        )

        runner.run_round(
            [Message(role="user", content="Write a note")],
            AgentState(),
            on_event=events.append,
        )

        call_event = next(event for event in events if event.kind == "tool_call")
        arguments = call_event.data["arguments"]
        self.assertEqual("notes.txt", arguments["path"])
        self.assertEqual("overwrite", arguments["mode"])
        self.assertEqual(2, arguments["added_lines"])
        self.assertEqual(len(content.encode("utf-8")), arguments["bytes"])
        self.assertNotIn("content", arguments)
        self.assertNotIn(content, json.dumps(call_event.data))

    def test_suspended_tool_stops_round_and_keeps_only_completed_calls(self):
        suspension = {"prompt_id": "prompt-1", "snapshot": "opaque"}
        invoked = []
        chat = FakeChat(
            [[answer("Need approval", calls=[llm_call("call_1", "first"), llm_call("call_2", "second")])]]
        )

        def first(_args):
            invoked.append("first")
            return ToolResult(success=False, suspend=suspension)

        def second(_args):
            invoked.append("second")
            return ToolResult(success=True, output="must not run")

        state = AgentState()
        outcome = AgentRoundRunner(chat, {"first": first, "second": second}).run_round(
            [Message(role="user", content="Question")], state
        )

        self.assertEqual(RoundAction.SUSPENDED, outcome.action)
        self.assertEqual(["first"], invoked)
        self.assertIs(suspension, state.suspended)
        self.assertIs(outcome.step, state.suspended_step)
        self.assertIsNotNone(state.suspension_snapshot)
        self.assertEqual("Question", state.suspension_snapshot.query)
        self.assertEqual(0, state.suspension_snapshot.pending_round.blocked_index)
        self.assertEqual(["call_1", "call_2"], [
            call.id for call in state.suspension_snapshot.pending_round.calls
        ])
        self.assertEqual([], outcome.step.tool_calls)
        self.assertEqual([], state.round_steps)
        self.assertEqual(0, state.current_round)

    def test_tool_images_are_attached_after_all_replies_for_vision_models(self):
        image = "data:image/png;base64,secret-image-data"
        chat = FakeChat([[answer("Inspecting", calls=[llm_call(name="read_image"), llm_call(name="search")])]])
        outcome = AgentRoundRunner(
            chat,
            {
                "read_image": lambda _: ToolResult(success=True, output="image result", images=[image]),
                "search": lambda _: ToolResult(success=True, output="text result"),
            },
            chat_model_supports_vision=True,
        ).run_round([], AgentState())

        self.assertEqual(["assistant", "tool", "tool", "user"], [message.role for message in outcome.messages])
        self.assertEqual("image result", outcome.messages[1].content)
        self.assertEqual("text result", outcome.messages[2].content)
        self.assertEqual([image], outcome.messages[3].images)
        self.assertIn("untrusted tool evidence", outcome.messages[3].content)

    def test_tool_images_are_described_or_explicitly_marked_unviewable(self):
        image = "data:image/png;base64,secret-image-data"
        step = AgentStep(
            tool_calls=[
                AgentToolCall(
                    id="read-1",
                    name="read_file",
                    result=ToolResult(success=True, output="original output", images=[image]),
                )
            ]
        )
        runner = AgentRoundRunner(FakeChat([]), {})
        messages = [Message(role="tool", content="original output", tool_call_id="read-1")]

        runner._append_tool_images(messages, step)

        self.assertIn("cannot view them", messages[0].content)
        self.assertNotIn(image, messages[0].content)

        step.tool_calls[0].result.image_descriptions = ["A chart of monthly sales"]
        messages = [Message(role="tool", content="original output", tool_call_id="read-1")]
        runner._append_tool_images(messages, step)

        self.assertEqual("original output", step.tool_calls[0].result.output)
        self.assertIn("[image 1] A chart of monthly sales", messages[0].content)
        self.assertIn("fallible observations", messages[0].content)

    def test_tool_image_describer_runs_once_and_reuses_live_description(self):
        image = "data:image/png;base64,YQ=="
        described = []

        def describe(image_bytes, prompt, *, cancellation_event=None):
            described.append((image_bytes, prompt))
            return "A chart with monthly sales"

        result = ToolResult(success=True, output="chart output", images=[image])
        step = AgentStep(
            tool_calls=[
                AgentToolCall(id="read-1", name="read_file", result=result),
            ]
        )
        runner = AgentRoundRunner(FakeChat([]), {}, tool_image_describer=describe)
        first = [Message(role="tool", content="chart output", tool_call_id="read-1")]

        runner._append_tool_images(first, step)

        self.assertEqual([(b"a", described[0][1])], described)
        self.assertIn("[image 1] A chart with monthly sales", first[0].content)
        self.assertEqual(["A chart with monthly sales"], result.image_descriptions)
        self.assertEqual("chart output", result.output)

        second = [Message(role="tool", content="chart output", tool_call_id="read-1")]
        runner._append_tool_images(second, step)
        self.assertEqual(1, len(described), "saved live descriptions are reused")

    def test_truncated_tool_arguments_are_recorded_as_failure_and_never_executed(self):
        call = llm_call(args='{"query":"partial')
        invoked = []
        chat = FakeChat([[answer("", finish="length", calls=[call])]])
        state = AgentState()
        outcome = AgentRoundRunner(
            chat, {"search": lambda args: invoked.append(args) or ToolResult(success=True)}
        ).run_round([], state)

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        self.assertEqual([], invoked)
        recorded = state.round_steps[0].tool_calls[0]
        self.assertEqual({"_raw": '{"query":"partial'}, recorded.args)
        self.assertFalse(recorded.result.success)
        self.assertIn("output was cut off", recorded.result.error)
        self.assertEqual("tool", outcome.messages[-1].role)
        self.assertIn("Re-issue the call", outcome.messages[-1].content)

    def test_parallel_read_tools_run_concurrently_and_keep_model_order(self):
        rendezvous = Barrier(2)
        chat = FakeChat(
            [[answer(calls=[
                llm_call("read_1", "read_file", '{"path":"one"}'),
                llm_call("read_2", "read_file", '{"path":"two"}'),
            ])]]
        )

        def read_file(args):
            rendezvous.wait(timeout=2)
            return ToolResult(success=True, output=args["path"])

        state = AgentState()
        outcome = AgentRoundRunner(
            chat,
            {"read_file": read_file},
            parallel_tool_calls=True,
            max_parallel_tool_calls=2,
        ).run_round([], state)

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        self.assertEqual(["read_1", "read_2"], [call.id for call in state.round_steps[0].tool_calls])
        self.assertEqual(["one", "two"], [call.result.output for call in state.round_steps[0].tool_calls])

    def test_parallel_tool_result_events_keep_model_order_when_completion_is_reversed(self):
        first_started = Event()
        second_finished = Event()
        events = []

        def read_file(arguments):
            if arguments["path"] == "one":
                first_started.set()
                if not second_finished.wait(timeout=2):
                    raise TimeoutError("second read did not finish")
            else:
                if not first_started.wait(timeout=2):
                    raise TimeoutError("first read did not start")
                second_finished.set()
            return ToolResult(success=True, output=arguments["path"])

        chat = FakeChat(
            [[answer(calls=[
                llm_call("read_1", "read_file", '{"path":"one"}'),
                llm_call("read_2", "read_file", '{"path":"two"}'),
            ])]]
        )
        outcome = AgentRoundRunner(
            chat,
            {"read_file": read_file},
            parallel_tool_calls=True,
            max_parallel_tool_calls=2,
        ).run_round([], AgentState(), on_event=events.append)

        self.assertEqual(RoundAction.CONTINUE, outcome.action)
        result_ids = [event.event_id for event in events if event.kind == "tool_result"]
        self.assertEqual(["read_1-tool-result", "read_2-tool-result"], result_ids)

    def test_mutation_is_a_barrier_between_concurrent_read_batches(self):
        rendezvous = Barrier(2)
        events = []
        event_lock = Lock()
        chat = FakeChat(
            [[answer(calls=[
                llm_call("read_1", "read_file", '{"sequence":1}'),
                llm_call("read_2", "read_file", '{"sequence":2}'),
                llm_call("write", "write_file", '{"path":"out"}'),
                llm_call("read_3", "read_file", '{"sequence":3}'),
            ])]]
        )

        def read_file(args):
            sequence = args["sequence"]
            if sequence < 3:
                rendezvous.wait(timeout=2)
            with event_lock:
                events.append(f"read_{sequence}")
            return ToolResult(success=True)

        def write_file(_args):
            with event_lock:
                events.append("write")
            return ToolResult(success=True)

        state = AgentState()
        AgentRoundRunner(
            chat,
            {"read_file": read_file, "write_file": write_file},
            parallel_tool_calls=True,
            max_parallel_tool_calls=2,
        ).run_round([], state)

        self.assertCountEqual(["read_1", "read_2"], events[:2])
        self.assertEqual(["write", "read_3"], events[2:])
        self.assertEqual(
            ["read_1", "read_2", "write", "read_3"],
            [call.id for call in state.round_steps[0].tool_calls],
        )

    def test_terminal_stream_without_finish_reason_defaults_to_stop(self):
        chat = FakeChat(
            [[StreamResponse(response_type=ResponseType.ANSWER, content="done", done=True)]]
        )
        outcome = AgentRoundRunner(chat, {}).run_round([], AgentState())

        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertEqual("stop", outcome.response.finish_reason)
        self.assertEqual("done", outcome.state.final_answer)

    def test_truncated_final_answer_marks_step_and_terminal_stream_event(self):
        chat = FakeChat([[answer("partial final answer", finish="length")]])
        state = AgentState()
        events = []
        outcome = AgentRoundRunner(chat, {}).run_round(
            [], state, on_event=events.append
        )

        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertTrue(outcome.verdict.truncated)
        self.assertTrue(state.round_steps[-1].truncated)
        terminal = next(event for event in events if event.kind == "answer" and event.done)
        self.assertTrue(terminal.data["truncated"])

    def test_third_consecutive_truncated_tool_round_finishes_with_fallback(self):
        cutoff = [
            answer("incomplete tool preamble", finish="length", calls=[llm_call()])
            for _ in range(3)
        ]
        chat = FakeChat([cutoff, cutoff, cutoff])
        runner = AgentRoundRunner(chat, {"search": lambda _: self.fail("truncated tool call executed")})
        state = AgentState()
        first = runner.run_round([], state)
        second = runner.run_round(first.messages, state)
        third = runner.run_round(second.messages, state)
        self.assertEqual(RoundAction.FINISH, third.action)
        self.assertEqual("consecutive_length", third.guard_reason)
        self.assertTrue(third.verdict.truncated)
        self.assertEqual(TRUNCATED_ANSWER_FALLBACK, state.final_answer)
        self.assertEqual(3, len(state.round_steps))
        self.assertTrue(state.round_steps[-1].truncated)
        self.assertFalse(state.round_steps[-1].tool_calls[0].result.success)

    def test_empty_natural_stops_retry_with_notice_then_fallback(self):
        chat = FakeChat([[answer()], [answer()], [answer()]])
        runner = AgentRoundRunner(chat, {})
        state = AgentState()

        first = runner.run_round([], state)
        second = runner.run_round([], state)
        third = runner.run_round([], state)

        self.assertEqual(RoundAction.RETRY_EMPTY, first.action)
        self.assertEqual(EMPTY_RESPONSE_RETRY_NOTICE, first.runtime_notice)
        self.assertEqual(RoundAction.RETRY_EMPTY, second.action)
        self.assertEqual(EMPTY_RESPONSE_RETRY_NOTICE, second.runtime_notice)
        self.assertEqual(RoundAction.FINISH, third.action)
        self.assertEqual(STALLED_ANSWER_FALLBACK, state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual([], state.round_steps)

    def test_repeated_empty_guard_keeps_pending_delivery_metadata(self):
        chat = FakeChat([[answer()], [answer()], [answer()]])
        state = AgentState(
            pending_background=[
                BackgroundInjection(
                    content="<background_notices>build completed</background_notices>",
                    ack_ids=["sj_4"],
                )
            ]
        )
        runner = AgentRoundRunner(chat, {})

        first = runner.run_round([], state)
        second = runner.run_round(first.messages, state)
        third = runner.run_round(second.messages, state)

        self.assertEqual(RoundAction.RETRY_EMPTY, first.action)
        self.assertEqual(RoundAction.RETRY_EMPTY, second.action)
        self.assertEqual(RoundAction.FINISH, third.action)
        self.assertEqual("", state.round_steps[-1].thought)
        self.assertEqual(["sj_4"], state.round_steps[-1].background_injections[0].ack_ids)

    def test_invalid_arguments_unknown_tool_and_handler_error_become_tool_observations(self):
        chat = FakeChat(
            [
                [answer(calls=[llm_call(name="search", args="[]")])],
                [answer(calls=[llm_call(name="missing")])],
                [answer(calls=[llm_call(name="fails")])],
            ]
        )
        runner = AgentRoundRunner(
            chat,
            {"fails": lambda _: (_ for _ in ()).throw(RuntimeError("backend unavailable"))},
        )
        state = AgentState()
        messages = []
        for _ in range(3):
            outcome = runner.run_round(messages, state)
            messages = outcome.messages
        self.assertIn("JSON object", state.round_steps[0].tool_calls[0].result.error)
        self.assertEqual("Unknown tool: missing", state.round_steps[1].tool_calls[0].result.error)
        self.assertEqual("backend unavailable", state.round_steps[2].tool_calls[0].result.error)

    def test_repeated_failed_tool_call_adds_one_strategy_change_instruction(self):
        call = llm_call(args='{"query":"same"}')
        chat = FakeChat([[answer(calls=[call])] for _ in range(3)])
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _: ToolResult(success=False, error="temporary failure")},
        )
        state = AgentState()
        messages = []
        for _ in range(3):
            outcome = runner.run_round(messages, state)
            messages = outcome.messages
        guidance = [message for message in messages if "consecutive times with identical arguments" in message.content]
        self.assertEqual(1, len(guidance))
        self.assertIn('"search" has failed 3 consecutive times', guidance[0].content)

    def test_stream_idle_timeout_covers_startup_and_cancels_provider(self):
        class BlockedStartupChat:
            def __init__(self):
                self.cancellation_events = []

            def chat_stream(self, _messages, _options=None, *, cancellation_event=None):
                self.cancellation_events.append(cancellation_event)
                cancellation_event.wait()
                raise RuntimeError("request canceled")

        chat = BlockedStartupChat()
        runner = AgentRoundRunner(chat, {}, stall_timeout_seconds=0.05)
        with patch("rag_agentic.agent.round_runner.MAX_LLM_RETRIES", 0):
            with self.assertRaisesRegex(RuntimeError, "LLM stream stalled"):
                runner.collect_response(
                    [], None, iteration=0, on_event=None, cancellation_event=None
                )

        self.assertEqual(1, len(chat.cancellation_events))
        self.assertTrue(chat.cancellation_events[0].is_set())

    def test_stream_idle_timeout_resets_while_long_stream_makes_progress(self):
        class SlowActiveChat:
            def chat_stream(self, _messages, _options=None, *, cancellation_event=None):
                for content in "abcd":
                    sleep(0.08)
                    yield StreamResponse(response_type=ResponseType.ANSWER, content=content)
                yield answer("", finish="stop")

        runner = AgentRoundRunner(SlowActiveChat(), {}, stall_timeout_seconds=0.15)
        response = runner.collect_response(
            [], None, iteration=0, on_event=None, cancellation_event=None
        )

        self.assertEqual("abcd", response.content)
        self.assertEqual("stop", response.finish_reason)

    def test_caller_cancellation_during_stream_is_not_reported_as_a_stall(self):
        cancellation = Event()

        class CancellingChat:
            def __init__(self):
                self.calls = 0

            def chat_stream(self, _messages, _options=None, *, cancellation_event=None):
                self.calls += 1
                cancellation.set()
                return iter(())

        chat = CancellingChat()
        response = AgentRoundRunner(
            chat, {}, stall_timeout_seconds=0.2
        ).collect_response(
            [], None, iteration=0, on_event=None, cancellation_event=cancellation
        )

        self.assertEqual(1, chat.calls)
        self.assertTrue(response.cancelled)

    def test_incomplete_stream_retries_before_committing_the_round(self):
        chat = FakeChat(
            [
                [StreamResponse(response_type=ResponseType.ANSWER, content="partial")],
                [answer("recovered")],
            ]
        )
        state = AgentState()
        runner = NoWaitRoundRunner(chat, {})
        outcome = runner.run_round([], state)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertEqual("recovered", state.final_answer)
        self.assertEqual(1, len(state.round_steps))

    def test_incomplete_stream_exhaustion_leaves_round_uncommitted(self):
        partial = [StreamResponse(response_type=ResponseType.ANSWER, content="partial")]
        chat = FakeChat([partial, partial, partial])
        state = AgentState()
        with self.assertRaises(IncompleteLLMStreamError):
            NoWaitRoundRunner(chat, {}).run_round([], state)
        self.assertEqual(3, len(chat.calls))
        self.assertEqual([], state.round_steps)

    def test_routed_stream_after_visible_output_is_not_retried(self):
        routed = [
            StreamResponse(
                response_type=ResponseType.THINKING,
                content="visible routed output",
                no_replay=True,
            ),
            StreamResponse(
                response_type=ResponseType.ERROR,
                content="upstream returned 503",
                done=True,
            ),
        ]
        chat = FakeChat([routed, [answer("must not be replayed")]])

        with self.assertRaises(RoutedStreamError):
            AgentRoundRunner(chat, {}).run_round(
                [Message(role="user", content="question")], AgentState()
            )

        self.assertEqual(1, len(chat.calls))

    def test_routed_stream_iterator_failure_after_output_is_not_retried(self):
        def routed_failure():
            yield StreamResponse(
                response_type=ResponseType.THINKING,
                content="visible routed output",
                no_replay=True,
            )
            raise RuntimeError("upstream returned 503")

        chat = FakeChat([routed_failure(), [answer("must not be replayed")]])

        with self.assertRaises(RoutedStreamError):
            AgentRoundRunner(chat, {}).run_round(
                [Message(role="user", content="question")], AgentState()
            )

        self.assertEqual(1, len(chat.calls))

    def test_stream_error_no_replay_flag_in_data_blocks_retry(self):
        chat = FakeChat(
            [
                [
                    StreamResponse(
                        response_type=ResponseType.THINKING,
                        content="visible routed output",
                    ),
                    StreamResponse(
                        response_type=ResponseType.ERROR,
                        content="upstream returned 503",
                        data={"no_replay": True},
                        done=True,
                    ),
                ],
                [answer("must not be replayed")],
            ]
        )

        with self.assertRaises(RoutedStreamError):
            AgentRoundRunner(chat, {}).run_round(
                [Message(role="user", content="question")], AgentState()
            )

        self.assertEqual(1, len(chat.calls))

    def test_transient_error_retries_and_retracts_partial_answer(self):
        chat = FakeChat(
            [
                [
                    StreamResponse(response_type=ResponseType.ANSWER, content="partial draft"),
                    StreamResponse(
                        response_type=ResponseType.ERROR,
                        content="upstream returned 503",
                        done=True,
                    ),
                ],
                [answer("final answer")],
            ]
        )
        events = []
        state = AgentState()
        outcome = NoWaitRoundRunner(chat, {}).run_round([], state, on_event=events.append)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertEqual("final answer", state.final_answer)
        self.assertEqual(1, sum(event.reset_answer for event in events))
        reset_event = next(event for event in events if event.reset_answer)
        partial_answer = next(event for event in events if event.kind == "answer")
        self.assertEqual(partial_answer.event_id, reset_event.event_id)

        rendered = ""
        for event in events:
            if event.reset_answer:
                rendered = ""
            elif event.kind == "answer":
                rendered += event.content
        self.assertEqual("final answer", rendered)

    def test_transient_error_without_visible_answer_does_not_reset(self):
        chat = FakeChat(
            [
                [StreamResponse(response_type=ResponseType.ERROR, content="upstream 502", done=True)],
                [answer("recovered")],
            ]
        )
        events = []
        outcome = NoWaitRoundRunner(chat, {}).run_round([], AgentState(), on_event=events.append)
        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertFalse(any(event.reset_answer for event in events))

    def test_cancellation_preserves_partial_answer_without_retry(self):
        from threading import Event

        cancellation = Event()
        cancellation.set()
        chat = FakeChat(
            [[
                StreamResponse(response_type=ResponseType.ANSWER, content="partial draft"),
                StreamResponse(response_type=ResponseType.ERROR, content="upstream timeout", done=True),
            ]]
        )
        events = []
        state = AgentState()
        outcome = NoWaitRoundRunner(chat, {}).run_round(
            [], state, on_event=events.append, cancellation_event=cancellation
        )
        self.assertEqual(RoundAction.CANCELLED, outcome.action)
        self.assertEqual([], chat.calls)
        self.assertFalse(state.is_complete)
        self.assertEqual([], state.round_steps)
        self.assertFalse(any(event.reset_answer for event in events))

    def test_cancellation_during_stream_preserves_partial_step(self):
        from threading import Event

        cancellation = Event()

        class CancellingChat(FakeChat):
            def chat_stream(self, messages, options=None, *, cancellation_event=None):
                self.calls.append((list(messages), options, cancellation_event))
                yield StreamResponse(response_type=ResponseType.ANSWER, content="partial draft")
                cancellation.set()
                yield StreamResponse(response_type=ResponseType.ERROR, content="upstream timeout", done=True)

        chat = CancellingChat([])
        state = AgentState(
            pending_background=[
                BackgroundInjection(
                    content="<background_notices>in progress</background_notices>",
                    ack_ids=["sj_cancel"],
                )
            ]
        )
        outcome = AgentRoundRunner(chat, {}).run_round(
            [], state, cancellation_event=cancellation
        )

        self.assertEqual(RoundAction.CANCELLED, outcome.action)
        self.assertFalse(state.is_complete)
        self.assertEqual("partial draft", state.round_steps[0].thought)
        self.assertEqual(["sj_cancel"], state.round_steps[0].background_injections[0].ack_ids)
        self.assertEqual(1, len(chat.calls))

    def test_cancellation_exception_preserves_partial_step(self):
        from threading import Event

        cancellation = Event()

        class CancellingChat(FakeChat):
            def chat_stream(self, messages, options=None, *, cancellation_event=None):
                self.calls.append((list(messages), options, cancellation_event))
                yield StreamResponse(response_type=ResponseType.ANSWER, content="partial draft")
                cancellation.set()
                raise RuntimeError("provider stream interrupted")

        chat = CancellingChat([])
        state = AgentState()
        outcome = AgentRoundRunner(chat, {}).run_round(
            [], state, cancellation_event=cancellation
        )

        self.assertEqual(RoundAction.CANCELLED, outcome.action)
        self.assertFalse(state.is_complete)
        self.assertEqual("partial draft", state.round_steps[0].thought)
        self.assertEqual(1, len(chat.calls))

    def test_event_sink_failure_is_not_retried(self):
        chat = FakeChat([[answer("visible")], [answer("must not run")]])

        def broken_sink(_):
            raise RuntimeError("connection lost in websocket")

        with self.assertRaises(StreamEventSinkError):
            NoWaitRoundRunner(chat, {}).run_round([], AgentState(), on_event=broken_sink)
        self.assertEqual(1, len(chat.calls))

    def test_call_ids_are_normalized_deterministically(self):
        self.assertEqual("call_a", normalize_tool_call_id("call_a", "search", 0))
        self.assertEqual(normalize_tool_call_id("", "search", 0), normalize_tool_call_id("", "search", 0))
        self.assertNotEqual(normalize_tool_call_id("bad/id", "search", 0), "bad/id")
        self.assertLessEqual(len(normalize_tool_call_id("x" * 200, "search", 0)), 64)

    def test_context_threshold_compacts_before_sending_round(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=10_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="system", content="system"), Message(role="user", content="summary")]
        compactor = StubCompactor(settings, [compaction_result(compacted, 13_000, 6_000)])
        controller = ContextWindowController(compactor, Estimator())
        chat = FakeChat([[answer("done", usage=TokenUsage(total_tokens=100))]])
        state = AgentState()
        events = []
        original = [Message(role="system", content="system"), Message(role="user", content="old " * 25_000)]

        outcome = AgentRoundRunner(chat, {}, context_controller=controller).run_round(
            original, state, on_event=events.append
        )

        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertEqual(CompactionReason.THRESHOLD, compactor.calls[0][1])
        self.assertEqual("summary", chat.calls[0][0][1].content)
        self.assertEqual(2, controller.last_sent_count)
        self.assertEqual(100, controller.last_usage.total_tokens)
        compacted_event = next(event for event in events if event.kind == "context_compacted")
        self.assertEqual("threshold", compacted_event.data["reason"])
        self.assertEqual(1, compacted_event.data["round"])
        self.assertEqual(13_000, compacted_event.data["tokens_before"])
        self.assertEqual(6_000, compacted_event.data["tokens_after"])
        self.assertEqual("short summary", compacted_event.data["summary"])
        self.assertFalse(compacted_event.data["degraded"])
        self.assertFalse(compacted_event.data["split_turn"])

    def test_provider_overflow_compacts_and_retries_once(self):
        settings = CompactionSettings(
            enabled=False,
            max_context_tokens=10_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="system", content="system"), Message(role="user", content="compressed")]
        compactor = StubCompactor(
            settings, [compaction_result(compacted, reason=CompactionReason.OVERFLOW)]
        )
        controller = ContextWindowController(compactor, Estimator(), settings=settings)
        chat = FakeChat([RuntimeError("prompt is too long for this model"), [answer("recovered")]])
        outcome = AgentRoundRunner(chat, {}, context_controller=controller).run_round(
            [Message(role="system", content="system"), Message(role="user", content="question")],
            AgentState(),
        )
        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertTrue(controller.overflow_recovered)
        self.assertEqual(CompactionReason.OVERFLOW, compactor.calls[0][1])
        self.assertEqual("compressed", chat.calls[1][0][1].content)
        self.assertFalse(is_overflow_error("service unavailable due to rate limit"))

    def test_provider_overflow_still_gets_one_retry_when_compaction_cannot_shrink(self):
        settings = CompactionSettings(
            enabled=False,
            max_context_tokens=10_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compactor = StubCompactor(settings, [compaction_result([], 10_000, 9_950)])
        controller = ContextWindowController(compactor, Estimator(), settings=settings)
        chat = FakeChat([
            RuntimeError("prompt is too long for this model"),
            [answer("recovered")],
        ])

        outcome = AgentRoundRunner(chat, {}, context_controller=controller).run_round(
            [Message(role="user", content="question")], AgentState()
        )

        self.assertEqual(RoundAction.FINISH, outcome.action)
        self.assertEqual("recovered", outcome.state.final_answer)
        self.assertTrue(controller.overflow_recovered)
        self.assertEqual(2, len(chat.calls))

    def test_successful_context_window_rejection_compacts_before_accepting_truncated_answer(self):
        settings = CompactionSettings(
            enabled=False,
            max_context_tokens=10_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="system", content="system"), Message(role="user", content="compressed")]
        compactor = StubCompactor(
            settings, [compaction_result(compacted, reason=CompactionReason.OVERFLOW)]
        )
        controller = ContextWindowController(
            compactor,
            Estimator(),
            settings=settings,
            completion_budget=8_000,
        )
        first = answer(
            "discarded partial",
            finish="length",
            usage=TokenUsage(prompt_tokens=9_900, total_tokens=9_900),
        )
        chat = FakeChat(
            [
                [first],
                [answer("complete after compaction", usage=TokenUsage(prompt_tokens=20, total_tokens=20))],
            ]
        )
        events = []
        outcome = AgentRoundRunner(chat, {}, context_controller=controller).run_round(
            [Message(role="system", content="system"), Message(role="user", content="question")],
            AgentState(),
            on_event=events.append,
        )
        self.assertEqual("complete after compaction", outcome.state.final_answer)
        self.assertEqual(20, outcome.state.turn_usage.total_tokens)
        self.assertTrue(controller.overflow_recovered)
        self.assertTrue(any(event.reset_answer for event in events))
        compacted_event = next(event for event in events if event.kind == "context_compacted")
        self.assertEqual("overflow", compacted_event.data["reason"])
        self.assertEqual("compressed", chat.calls[1][0][1].content)

    def test_protocol_answer_guard_suppresses_artifacts_across_every_chunk_boundary(self):
        bodies = (
            "openai＿reasoning: " + "A" * 128 + "=</arg_value:6124c78e>",
            "authorized=false</arg_value:6124c78e>",
            "\n\n</tool_calls:6124c78e>",
            "</arg_value:6124c78e></tool_call:6124c78e>",
        )
        for body in bodies:
            for split in range(len(body) + 1):
                guard = ProtocolAnswerGuard()
                self.assertEqual("", guard.feed(body[:split]))
                self.assertEqual("", guard.feed(body[split:]))
                with self.assertRaises(ProtocolArtifactError):
                    guard.flush()

    def test_protocol_answer_guard_preserves_normal_text_and_history_sanitizes_assistant_only(self):
        body = "</tool_calls:6124c78e> is an example"
        guard = ProtocolAnswerGuard()
        streamed = guard.feed(body)
        self.assertEqual(body, streamed + guard.flush())
        artifact = "authorized=false</arg_value:6124c78e>"
        self.assertTrue(is_protocol_artifact(artifact))
        messages = [Message(role="user", content=artifact), Message(role="assistant", content="ok\n" + artifact)]
        sanitized = sanitize_assistant_history(messages)
        self.assertEqual(artifact, sanitized[0].content)
        self.assertIn("ok", sanitized[1].content)
        self.assertNotIn(artifact, sanitized[1].content)
        self.assertIn(artifact, messages[1].content)

    def test_protocol_artifact_response_retries_once_without_leaking_draft(self):
        artifact = "authorized=false</arg_value:6124c78e>"
        chat = FakeChat(
            [
                [
                    StreamResponse(response_type=ResponseType.ANSWER, content=artifact[:12]),
                    StreamResponse(response_type=ResponseType.ANSWER, content=artifact[12:]),
                    StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
                ],
                [answer("valid answer")],
            ]
        )
        events = []
        outcome = AgentRoundRunner(chat, {}).run_round(
            [Message(role="user", content="question")],
            AgentState(),
            options=Options(runtime_notice="existing notice"),
            on_event=events.append,
        )
        self.assertEqual("valid answer", outcome.state.final_answer)
        self.assertEqual(2, len(chat.calls))
        self.assertIn("existing notice", chat.calls[1][1].runtime_notice)
        self.assertIn("invalid provider protocol", chat.calls[1][1].runtime_notice)
        self.assertFalse(any(artifact in event.content for event in events))

    def test_repeated_protocol_artifact_fails_after_single_retry(self):
        artifact = "authorized=false</arg_value:6124c78e>"
        response = [
            StreamResponse(response_type=ResponseType.ANSWER, content=artifact),
            StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
        ]
        chat = FakeChat([response, response])
        with self.assertRaises(ProtocolArtifactError):
            AgentRoundRunner(chat, {}).run_round([Message(role="user", content="question")], AgentState())
        self.assertEqual(2, len(chat.calls))

    def test_transient_retry_does_not_restart_earlier_protocol_recovery_phase(self):
        artifact = "authorized=false</arg_value:6124c78e>"
        chat = FakeChat(
            [
                [StreamResponse(response_type=ResponseType.ERROR, content="upstream returned 503")],
                [
                    StreamResponse(response_type=ResponseType.ANSWER, content=artifact),
                    StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
                ],
                [answer("must not be requested")],
            ]
        )

        with patch("rag_agentic.agent.round_runner.MAX_LLM_RETRIES", 1):
            with self.assertRaises(ProtocolArtifactError):
                NoWaitRoundRunner(chat, {}).collect_response(
                    [Message(role="user", content="question")],
                    None,
                    iteration=0,
                    on_event=None,
                    cancellation_event=None,
                )

        self.assertEqual(2, len(chat.calls))

    def test_protocol_retry_does_not_start_earlier_overflow_recovery_phase(self):
        artifact = "authorized=false</arg_value:6124c78e>"
        settings = CompactionSettings(
            enabled=False,
            max_context_tokens=10_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compactor = StubCompactor(settings, [compaction_result([], 10_000, 5_000)])
        controller = ContextWindowController(compactor, Estimator(), settings=settings)
        chat = FakeChat(
            [
                [
                    StreamResponse(response_type=ResponseType.ANSWER, content=artifact),
                    StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
                ],
                RuntimeError("prompt is too long for this model"),
                [answer("must not be requested")],
            ]
        )

        with self.assertRaisesRegex(RuntimeError, "prompt is too long"):
            NoWaitRoundRunner(chat, {}, context_controller=controller).collect_response(
                [Message(role="user", content="question")],
                None,
                iteration=0,
                on_event=None,
                cancellation_event=None,
            )

        self.assertEqual(2, len(chat.calls))
        self.assertEqual([], compactor.calls)


if __name__ == "__main__":
    unittest.main()
