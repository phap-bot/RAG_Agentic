import unittest
from threading import Event

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compactor import CompactionReason, CompactionResult
from rag_agentic.agent.context_window import ContextWindowController
from rag_agentic.agent.empty_response_retry import EMPTY_RESPONSE_RETRY_NOTICE
from rag_agentic.agent.round_runner import AgentRoundRunner, RoundAction
from rag_agentic.agent.token import Estimator
from rag_agentic.agent.engine import (
    FINAL_SYNTHESIS_NOTICE,
    MAX_ITERATIONS_FALLBACK,
    AgentLoop,
)
from rag_agentic.models.agent import AgentState, ToolResult
from rag_agentic.models.api import FunctionCall, LLMToolCall, Message, Options, TokenUsage
from rag_agentic.models.stream import ResponseType, StreamResponse


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        yield from self.responses.pop(0)


class StubCompactor:
    def __init__(self, settings, results):
        self.settings = settings
        self.results = list(results)
        self.calls = []

    def compact(self, messages, reason, *, cancellation_event=None):
        self.calls.append((messages, reason))
        return self.results.pop(0)


def answer(content="", *, calls=None):
    return StreamResponse(
        response_type=ResponseType.ANSWER,
        content=content,
        tool_calls=calls,
        done=True,
        finish_reason="stop",
    )


def llm_call():
    return LLMToolCall(
        id="call_search",
        type="function",
        function=FunctionCall(name="search", arguments='{"query":"q"}'),
    )


class AgentLoopTests(unittest.TestCase):
    def test_turn_runs_tool_round_then_finishes_naturally(self):
        chat = FakeChat(
            [
                [answer("Searching", calls=[llm_call()])],
                [answer("<think>join evidence</think>Final response")],
            ]
        )
        runner = AgentRoundRunner(
            chat, {"search": lambda _: ToolResult(success=True, output="source")}
        )
        state = AgentState()
        result = AgentLoop(runner, max_iterations=5).run_turn(
            [Message(role="user", content="Question")], state=state
        )
        self.assertEqual("Final response", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(1, state.current_round)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(RoundAction.FINISH, result.last_round.action)

    def test_iteration_budget_uses_text_only_final_synthesis(self):
        chat = FakeChat(
            [
                [answer("Looking", calls=[llm_call()])],
                [answer("<think>compose a brief answer</think>Summary of evidence")],
            ]
        )
        runner = AgentRoundRunner(
            chat, {"search": lambda _: ToolResult(success=True, output="evidence")}
        )
        original_options = Options(tools=[], tool_choice="auto", thinking=True)
        state = AgentState()
        result = AgentLoop(runner, max_iterations=1).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            options=original_options,
        )
        self.assertEqual("Summary of evidence", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(2, len(chat.calls))
        final_options = chat.calls[-1][1]
        self.assertEqual(FINAL_SYNTHESIS_NOTICE, final_options.runtime_notice)
        self.assertEqual([], final_options.tools)
        self.assertEqual("none", final_options.tool_choice)
        self.assertFalse(final_options.thinking)
        self.assertEqual("auto", original_options.tool_choice)
        self.assertTrue(original_options.thinking)
        self.assertEqual("", result.last_round.verdict.final_answer)

    def test_zero_budget_synthesizes_without_running_react(self):
        chat = FakeChat([[answer("Direct summary")]])
        state = AgentState()
        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
            [Message(role="user", content="Question")], state=state
        )
        self.assertEqual("Direct summary", state.final_answer)
        self.assertEqual([], state.round_steps)
        self.assertEqual(1, len(chat.calls))

    def test_empty_response_runtime_notice_reaches_only_retry_requests(self):
        chat = FakeChat([[answer()], [answer()], [answer("Recovered answer")]])
        state = AgentState()
        original_options = Options(runtime_notice="caller notice")

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            options=original_options,
        )

        self.assertEqual("Recovered answer", state.final_answer)
        self.assertEqual(3, len(chat.calls))
        self.assertEqual("caller notice", chat.calls[0][1].runtime_notice)
        self.assertEqual(
            "caller notice\n" + EMPTY_RESPONSE_RETRY_NOTICE,
            chat.calls[1][1].runtime_notice,
        )
        self.assertEqual(
            "caller notice\n" + EMPTY_RESPONSE_RETRY_NOTICE,
            chat.calls[2][1].runtime_notice,
        )
        self.assertEqual("caller notice", original_options.runtime_notice)

    def test_cancellation_before_round_skips_model_and_synthesis(self):
        chat = FakeChat([])
        cancellation = Event()
        cancellation.set()
        state = AgentState()
        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            cancellation_event=cancellation,
        )
        self.assertFalse(state.is_complete)
        self.assertIsNone(result.last_round)
        self.assertEqual([], chat.calls)

    def test_cancellation_during_stream_does_not_synthesize_or_complete(self):
        cancellation = Event()

        class CancellingChat(FakeChat):
            def chat_stream(self, messages, options=None, *, cancellation_event=None):
                self.calls.append((list(messages), options, cancellation_event))
                yield StreamResponse(response_type=ResponseType.ANSWER, content="partial")
                cancellation.set()
                yield StreamResponse(response_type=ResponseType.ERROR, content="cancelled", done=True)

        chat = CancellingChat([])
        state = AgentState()
        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            cancellation_event=cancellation,
        )

        self.assertEqual(RoundAction.CANCELLED, result.last_round.action)
        self.assertEqual(1, len(chat.calls))
        self.assertFalse(state.is_complete)
        self.assertEqual("", state.final_answer)
        self.assertEqual("partial", state.round_steps[0].thought)

    def test_synthesis_failure_sets_go_compatible_fallback_and_propagates(self):
        chat = FakeChat([RuntimeError("provider unavailable")])
        state = AgentState()
        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                [Message(role="user", content="Question")], state=state
            )
        self.assertTrue(state.is_complete)
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)

    def test_final_synthesis_rejects_protocol_artifact_without_retry(self):
        artifact = "authorized=false</arg_value:6124c78e>"
        chat = FakeChat(
            [
                [
                    StreamResponse(response_type=ResponseType.ANSWER, content=artifact),
                    StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
                ],
                [answer("must not be requested")],
            ]
        )
        state = AgentState()
        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                [Message(role="user", content="Question")], state=state
            )
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)
        self.assertEqual(1, len(chat.calls))

    def test_llm_failure_after_tool_results_synthesizes_from_live_transcript(self):
        chat = FakeChat(
            [
                [answer("Searching", calls=[llm_call()])],
                RuntimeError("provider disconnected"),
                [answer("Summary from retrieved evidence")],
            ]
        )
        tool_calls = []
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _: tool_calls.append("search") or ToolResult(success=True, output="evidence")},
        )
        state = AgentState()

        result = AgentLoop(runner, max_iterations=5).run_turn(
            [Message(role="user", content="Question")], state=state
        )

        self.assertEqual("Summary from retrieved evidence", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(["search"], tool_calls)
        self.assertEqual(3, len(chat.calls))
        self.assertEqual(FINAL_SYNTHESIS_NOTICE, chat.calls[-1][1].runtime_notice)
        self.assertEqual(RoundAction.CONTINUE, result.last_round.action)

    def test_final_synthesis_has_independent_context_overflow_retry(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="user", content="x")]
        compactor = StubCompactor(
            settings,
            [CompactionResult(
                messages=compacted,
                summary="x",
                reason=CompactionReason.OVERFLOW,
                tokens_before=12_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=1,
            )],
        )
        controller = ContextWindowController(
            compactor, Estimator(), settings=settings, completion_budget=2_000
        )
        controller.overflow_recovered = True
        first = StreamResponse(
            response_type=ResponseType.ANSWER,
            content="partial",
            usage=TokenUsage(prompt_tokens=19_900, completion_tokens=1_000, total_tokens=20_900),
            done=True,
            finish_reason="length",
        )
        chat = FakeChat([[first], [answer("complete summary")]])
        state = AgentState()
        AgentLoop(AgentRoundRunner(chat, {}, context_controller=controller), max_iterations=0).run_turn(
            [Message(role="user", content="question " * 200)], state=state
        )

        self.assertEqual("complete summary", state.final_answer)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(CompactionReason.OVERFLOW, compactor.calls[0][1])
        self.assertEqual("system", chat.calls[1][0][0].role)
        self.assertIn("Source handling protocol", chat.calls[1][0][0].content)
        self.assertEqual("x", chat.calls[1][0][1].content)
        self.assertEqual(2_000, chat.calls[0][1].max_completion_tokens)
        self.assertEqual(20_900, state.turn_usage.total_tokens)

    def test_final_synthesis_stops_after_one_unsuccessful_overflow_retry(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="user", content="x")]
        compactor = StubCompactor(
            settings,
            [CompactionResult(
                messages=compacted,
                summary="x",
                reason=CompactionReason.OVERFLOW,
                tokens_before=12_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=1,
            )],
        )
        controller = ContextWindowController(
            compactor, Estimator(), settings=settings, completion_budget=2_000
        )
        controller.overflow_recovered = True
        truncated = StreamResponse(
            response_type=ResponseType.ANSWER,
            content="partial",
            usage=TokenUsage(prompt_tokens=19_900, completion_tokens=1_000, total_tokens=20_900),
            done=True,
            finish_reason="length",
        )
        chat = FakeChat([[truncated], [truncated]])
        state = AgentState()
        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}, context_controller=controller), max_iterations=0).run_turn(
                [Message(role="user", content="question " * 200)], state=state
            )
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(1, len(compactor.calls))


if __name__ == "__main__":
    unittest.main()
