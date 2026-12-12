import unittest

from rag_agentic.agent.compaction import CutPoint, find_cut_point, history_start
from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import Message


class CompactionCutPointTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def test_system_prompt_is_outside_history(self):
        self.assertEqual(1, history_start([Message(role="system")]))
        self.assertEqual(0, history_start([Message(role="user")]))
        self.assertEqual(0, history_start([]))

    def test_over_budget_tool_suffix_stays_with_calling_assistant(self):
        messages = [
            Message(role="system", content="Instructions"),
            Message(role="user", content="Find the document"),
            Message(role="assistant", tool_calls=[]),
            Message(role="tool", content="Search results"),
            Message(role="tool", content="More search results"),
        ]
        self.assertEqual(
            CutPoint(first_kept_idx=2, turn_start_idx=1, is_split_turn=True),
            find_cut_point(messages, 1, 0, self.estimator),
        )

    def test_tool_only_range_has_no_legal_cut(self):
        messages = [
            Message(role="user", content="request"),
            Message(role="assistant"),
            Message(role="tool", content="first result"),
            Message(role="tool", content="last result"),
        ]
        self.assertEqual(
            CutPoint(first_kept_idx=2, turn_start_idx=-1),
            find_cut_point(messages, 2, 0, self.estimator),
        )

    def test_fitting_recent_turn_moves_cut_to_user_boundary(self):
        messages = [
            Message(role="user", content="old request"),
            Message(role="assistant", content="old response"),
            Message(role="user", content="new request"),
            Message(role="assistant", content="new response"),
        ]
        budget = sum(self.estimator.estimate_message(m) for m in messages[2:])
        self.assertEqual(
            CutPoint(first_kept_idx=2, turn_start_idx=-1),
            find_cut_point(messages, 0, budget, self.estimator),
        )

    def test_budget_can_split_an_oversized_turn_at_assistant_message(self):
        messages = [
            Message(role="user", content="question"),
            Message(role="assistant", content="earlier reasoning " * 100),
            Message(role="tool", content="large result " * 100),
            Message(role="assistant", content="latest answer"),
        ]
        latest_size = self.estimator.estimate_message(messages[3])
        self.assertEqual(
            CutPoint(first_kept_idx=3, turn_start_idx=0, is_split_turn=True),
            find_cut_point(messages, 0, latest_size, self.estimator),
        )

    def test_negative_start_is_clamped_and_system_message_is_not_cut(self):
        messages = [
            Message(role="system", content="instructions"),
            Message(role="user", content="request"),
        ]
        self.assertEqual(
            CutPoint(first_kept_idx=1, turn_start_idx=-1),
            find_cut_point(messages, -10, 0, self.estimator),
        )


if __name__ == "__main__":
    unittest.main()
