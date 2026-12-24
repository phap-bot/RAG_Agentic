import unittest
from threading import Event

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compaction_prepare import Checkpoint
from rag_agentic.agent.compactor import CompactionCancelled, CompactionReason, CompactionResult
from rag_agentic.agent.context_window import ContextWindowController
from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import Message, TokenUsage


class StubCompactor:
    def __init__(self, settings, results):
        self.settings = settings
        self.results = list(results)
        self.calls = []

    def compact(self, messages, reason, *, cancellation_event=None):
        self.calls.append((messages, reason))
        self.last_cancellation_event = cancellation_event
        value = self.results.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def result(messages, before, after, checkpoint=None):
    return CompactionResult(
        messages=messages,
        summary="summary",
        reason=CompactionReason.THRESHOLD,
        tokens_before=before,
        tokens_after=after,
        messages_before=3,
        messages_after=len(messages),
        checkpoint=checkpoint,
    )


class ContextWindowControllerTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()
        self.settings = CompactionSettings(
            enabled=True,
            max_context_tokens=10_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()

    def test_reset_turn_clears_request_local_accounting(self):
        controller = ContextWindowController(StubCompactor(self.settings, []), self.estimator)
        controller.last_usage = TokenUsage(prompt_tokens=500)
        controller.last_sent_count = 4
        controller.overflow_recovered = True
        controller.compaction_exhausted_at = 8
        controller.context_rewrites = 3

        controller.reset_turn()

        self.assertIsNone(controller.last_usage)
        self.assertEqual(0, controller.last_sent_count)
        self.assertFalse(controller.overflow_recovered)
        self.assertEqual(0, controller.compaction_exhausted_at)
        self.assertEqual(0, controller.context_rewrites)

    def test_below_threshold_does_not_call_compactor(self):
        compactor = StubCompactor(self.settings, [])
        controller = ContextWindowController(compactor, self.estimator)
        messages = [Message(role="user", content="small context")]
        same, changed = controller.manage_context_window(messages, 1_000)
        self.assertIs(messages, same)
        self.assertFalse(changed)
        self.assertEqual([], compactor.calls)

    def test_successful_compaction_resets_baseline_and_saves_checkpoint(self):
        original = [Message(role="user", content="x" * 50_000)]
        compacted = [Message(role="user", content="summary")]
        checkpoint = Checkpoint("turn-1", "stored summary")
        compactor = StubCompactor(self.settings, [result(original, 12_000, 10_000, checkpoint)])
        saved = []
        controller = ContextWindowController(
            compactor, self.estimator, checkpoint_sink=saved.append
        )
        controller.last_usage = object()
        controller.last_sent_count = 5
        controller.context_rewrites = 2
        compactor.results[0].messages = compacted

        messages, changed = controller.manage_context_window(original, 10_000)
        self.assertEqual(compacted, messages)
        self.assertTrue(changed)
        self.assertEqual([checkpoint], saved)
        self.assertIsNone(controller.last_usage)
        self.assertEqual(0, controller.last_sent_count)
        self.assertEqual(3, controller.context_rewrites)
        self.assertEqual(0, controller.compaction_exhausted_at)

    def test_insufficient_progress_saves_checkpoint_and_suppresses_same_size_retry(self):
        messages = [Message(role="user", content="unchanged")]
        checkpoint = Checkpoint("turn-1", "history checkpoint")
        compactor = StubCompactor(
            self.settings,
            [result(messages, 10_000, 9_600, checkpoint)],
        )
        saved = []
        emitted = []
        controller = ContextWindowController(compactor, self.estimator, checkpoint_sink=saved.append)
        same, changed = controller.run_compaction(
            messages,
            CompactionReason.THRESHOLD,
            on_compaction=emitted.append,
        )
        self.assertIs(messages, same)
        self.assertFalse(changed)
        self.assertEqual([checkpoint], saved)
        self.assertEqual([], emitted)
        self.assertEqual(1, controller.compaction_exhausted_at)
        controller.run_compaction(messages, CompactionReason.THRESHOLD)
        self.assertEqual(1, len(compactor.calls))

    def test_new_messages_allow_compaction_after_previous_size_was_exhausted(self):
        messages = [Message(role="user", content="old")]
        larger = [*messages, Message(role="assistant", content="new work")]
        compactor = StubCompactor(
            self.settings,
            [RuntimeError("failed once"), result(larger, 10_000, 9_000)],
        )
        controller = ContextWindowController(compactor, self.estimator)
        controller.run_compaction(messages, CompactionReason.THRESHOLD)
        _, changed = controller.run_compaction(larger, CompactionReason.THRESHOLD)
        self.assertTrue(changed)
        self.assertEqual(2, len(compactor.calls))

    def test_force_compaction_uses_trim_as_last_resort(self):
        messages = [
            Message(role="assistant", content="call"),
            Message(role="tool", content="large tool result " * 8_000),
        ]
        compactor = StubCompactor(self.settings, [RuntimeError("summary unavailable")])
        controller = ContextWindowController(compactor, self.estimator)
        output = controller.force_compaction(messages)
        self.assertIn("Tool result compacted", output[1].content)
        self.assertEqual(CompactionReason.OVERFLOW, compactor.calls[0][1])
        self.assertEqual(1, controller.context_rewrites)

    def test_overflow_recovery_is_only_attempted_once(self):
        messages = [Message(role="tool", content="result " * 20_000)]
        compactor = StubCompactor(self.settings, [RuntimeError("no history to compact")])
        controller = ContextWindowController(compactor, self.estimator)
        first, recovered = controller.recover_overflow(messages)
        self.assertTrue(controller.overflow_recovered)
        self.assertTrue(recovered)
        second, recovered_again = controller.recover_overflow(first)
        self.assertFalse(recovered_again)
        self.assertIs(first, second)
        self.assertEqual(1, len(compactor.calls))

    def test_response_context_limit_uses_window_and_completion_budget(self):
        controller = ContextWindowController(
            None, self.estimator, settings=self.settings, completion_budget=8_000
        )
        from rag_agentic.models.api import ChatResponse, TokenUsage

        self.assertTrue(
            controller.response_hit_context_limit(
                ChatResponse(
                    finish_reason="length",
                    usage=TokenUsage(prompt_tokens=8_000, completion_tokens=100),
                )
            )
        )
        self.assertFalse(
            controller.response_hit_context_limit(
                ChatResponse(
                    finish_reason="length",
                    usage=TokenUsage(prompt_tokens=2_000, completion_tokens=8_000),
                )
            )
        )

    def test_current_token_estimate_uses_usage_then_only_new_message_delta(self):
        controller = ContextWindowController(None, self.estimator)
        messages = [
            Message(role="system", content="system prompt"),
            Message(role="user", content="question"),
            Message(role="assistant", content="answer already in usage"),
            Message(role="tool", content="new result"),
        ]
        controller.record_usage(TokenUsage(prompt_tokens=900, completion_tokens=100, total_tokens=1_000), 2)
        expected = 1_000 + self.estimator.estimate_messages(messages[3:])
        self.assertEqual(expected, controller.estimate_current_tokens(messages))

    def test_current_token_estimate_falls_back_to_full_message_estimate(self):
        controller = ContextWindowController(None, self.estimator)
        messages = [Message(role="user", content="question")]
        self.assertEqual(self.estimator.estimate_messages(messages), controller.estimate_current_tokens(messages))

    def test_compaction_receives_cancellation_and_propagates_cancelled_state(self):
        cancellation = Event()
        messages = [Message(role="user", content="large enough history")]
        compactor = StubCompactor(self.settings, [CompactionCancelled("cancelled")])
        controller = ContextWindowController(compactor, self.estimator)
        with self.assertRaises(CompactionCancelled):
            controller.run_compaction(
                messages,
                CompactionReason.THRESHOLD,
                cancellation_event=cancellation,
            )
        self.assertIs(cancellation, compactor.last_cancellation_event)

    def test_final_answer_preparation_compacts_and_clamps_completion_budget(self):
        compacted = [Message(role="system", content="system"), Message(role="user", content="summary")]
        compactor = StubCompactor(
            self.settings,
            [CompactionResult(
                messages=compacted,
                summary="summary",
                reason=CompactionReason.THRESHOLD,
                tokens_before=30_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=2,
            )],
        )
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        controller = ContextWindowController(compactor, self.estimator, settings=settings)
        messages, budget = controller.prepare_final_answer(
            [Message(role="user", content="x " * 20_000)],
            "final instructions",
            completion_budget=8_000,
        )
        self.assertEqual("summary", messages[-1].content)
        self.assertLessEqual(budget, 8_000)
        self.assertEqual(CompactionReason.THRESHOLD, compactor.calls[0][1])

    def test_final_answer_overflow_recovery_is_independent_of_react_recovery_flag(self):
        compacted = [Message(role="user", content="summary")]
        compactor = StubCompactor(
            self.settings,
            [CompactionResult(
                messages=compacted,
                summary="summary",
                reason=CompactionReason.OVERFLOW,
                tokens_before=30_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=1,
            )],
        )
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        controller = ContextWindowController(
            compactor,
            self.estimator,
            settings=settings,
            completion_budget=2_000,
        )
        controller.overflow_recovered = True
        before = [Message(role="user", content="x " * 20_000)]
        messages, changed = controller.recover_final_answer_overflow(before, "final notice")
        self.assertTrue(changed)
        self.assertEqual("summary", messages[0].content)
        self.assertEqual(CompactionReason.OVERFLOW, compactor.calls[0][1])


if __name__ == "__main__":
    unittest.main()
