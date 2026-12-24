import unittest

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compaction_prepare import (
    Preparation,
    apply_compaction,
    fit_summarizer_input,
    prepare_compaction,
    summary_message,
    unwrap_summary,
)
from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import (
    MESSAGE_KIND_COMPACTION_SUMMARY,
    Message,
)


class CompactionPrepareTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def test_prepare_noops_without_estimator_history_or_removable_messages(self):
        self.assertIsNone(prepare_compaction([], CompactionSettings(), self.estimator))
        self.assertIsNone(
            prepare_compaction([Message(role="user")], CompactionSettings(), None)
        )
        self.assertIsNone(
            prepare_compaction(
                [Message(role="system"), Message(role="user", content="only turn")],
                CompactionSettings(keep_recent_tokens=100_000),
                self.estimator,
            )
        )

    def test_previous_compaction_summary_is_boundary_not_summarizer_input(self):
        previous = summary_message("Original goal: build the report.")
        messages = [
            Message(role="system", content="system prompt"),
            Message(role="user", content="old user turn"),
            Message(role="assistant", content="old answer"),
            previous,
            Message(role="user", content="new work starts"),
            Message(role="assistant", content="new work response"),
            Message(role="user", content="latest request"),
            Message(role="assistant", content="latest response"),
        ]
        settings = CompactionSettings(keep_recent_tokens=1).normalize()
        prepared = prepare_compaction(messages, settings, self.estimator)
        self.assertIsNotNone(prepared)
        self.assertEqual("Original goal: build the report.", prepared.previous_summary)
        self.assertNotIn(previous, prepared.messages_to_summarize)
        self.assertEqual(
            ["new work starts", "new work response"],
            [message.content for message in prepared.messages_to_summarize],
        )
        self.assertEqual(7, prepared.first_kept_idx)
        self.assertTrue(prepared.is_split_turn)
        self.assertEqual(
            ["latest request"], [m.content for m in prepared.turn_prefix_messages]
        )

    def test_split_turn_prefix_and_history_are_separate(self):
        messages = [
            Message(role="system", content="instructions"),
            Message(role="user", content="original request"),
            Message(role="assistant", content="early progress"),
            Message(role="tool", name="search", content="large result " * 200),
            Message(role="assistant", content="recent answer"),
        ]
        keep = self.estimator.estimate_message(messages[-1])
        prepared = prepare_compaction(
            messages,
            CompactionSettings(keep_recent_tokens=keep),
            self.estimator,
        )
        self.assertIsNotNone(prepared)
        self.assertTrue(prepared.is_split_turn)
        self.assertEqual(
            ["original request", "early progress", "large result " * 200],
            [message.content for message in prepared.turn_prefix_messages],
        )
        self.assertEqual([], prepared.messages_to_summarize)
        self.assertEqual(4, prepared.first_kept_idx)

    def test_fit_summarizer_input_keeps_newest_messages_and_always_keeps_one(self):
        messages = [
            Message(role="user", content="old " * 100),
            Message(role="assistant", content="newest"),
        ]
        newest_cost = self.estimator.estimate_string("[Assistant]: newest")
        selected, omitted = fit_summarizer_input(messages, newest_cost, self.estimator)
        self.assertEqual([messages[-1]], selected)
        self.assertEqual(1, omitted)
        selected, omitted = fit_summarizer_input(messages[-1:], 1, self.estimator)
        self.assertEqual([messages[-1]], selected)
        self.assertEqual(0, omitted)
        self.assertEqual(
            (messages, 0), fit_summarizer_input(messages, 0, self.estimator)
        )

    def test_apply_preserves_system_and_adds_tagged_summary_before_tail(self):
        messages = [
            Message(role="system", content="instructions"),
            Message(role="user", content="old"),
            Message(role="assistant", content="recent"),
        ]
        preparation = Preparation(first_kept_idx=2)
        compacted = apply_compaction(messages, preparation, "goal summary")
        self.assertEqual(["system", "user", "assistant"], [m.role for m in compacted])
        self.assertEqual("instructions", compacted[0].content)
        self.assertEqual(MESSAGE_KIND_COMPACTION_SUMMARY, compacted[1].kind)
        self.assertIn("goal summary", compacted[1].content)
        self.assertEqual("recent", compacted[2].content)
        self.assertEqual("goal summary", unwrap_summary(compacted[1].content))

    def test_summary_unwrap_handles_missing_or_incomplete_envelope(self):
        self.assertEqual("plain summary", unwrap_summary("  plain summary  "))
        self.assertEqual("partial", unwrap_summary("<summary>partial"))
        self.assertEqual(
            "inside", unwrap_summary("before <summary> inside </summary> after")
        )
        self.assertEqual(
            "\x1cinside\x1c", unwrap_summary("<summary>\x1cinside\x1c</summary>")
        )


if __name__ == "__main__":
    unittest.main()
