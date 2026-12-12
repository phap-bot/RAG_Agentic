import unittest

from rag_agentic.agent.tool_failure_guard import (
    MAX_CONSECUTIVE_FAILED_TOOL_CALLS,
    FailedToolCallGuard,
)


class FailedToolCallGuardTests(unittest.TestCase):
    def test_same_failed_call_trips_once_at_limit(self):
        guard = FailedToolCallGuard()
        for attempt in range(1, MAX_CONSECUTIVE_FAILED_TOOL_CALLS):
            with self.subTest(attempt=attempt):
                self.assertEqual(("", attempt, False), guard.record("search", {"q": "x"}))
        self.assertEqual(
            ("search", MAX_CONSECUTIVE_FAILED_TOOL_CALLS, True),
            guard.record("search", {"q": "x"}),
        )
        self.assertEqual(("", MAX_CONSECUTIVE_FAILED_TOOL_CALLS + 1, False), guard.record("search", {"q": "x"}))

    def test_argument_key_order_does_not_change_signature(self):
        guard = FailedToolCallGuard(limit=2)
        self.assertEqual(("", 1, False), guard.record("search", {"b": 2, "a": 1}))
        self.assertEqual(("search", 2, True), guard.record("search", {"a": 1, "b": 2}))

    def test_different_name_or_arguments_starts_a_new_streak(self):
        guard = FailedToolCallGuard(limit=2)
        guard.record("search", {"q": "x"})
        self.assertEqual(("", 1, False), guard.record("search", {"q": "y"}))
        self.assertEqual(("", 1, False), guard.record("fetch", {"q": "y"}))

    def test_success_unnamed_call_and_invalid_arguments_reset_streak(self):
        guard = FailedToolCallGuard(limit=2)
        guard.record("search", {"q": "x"})
        self.assertEqual(("", 0, False), guard.record("search", {"q": "x"}, success=True))
        self.assertEqual(("", 1, False), guard.record("search", {"q": "x"}))
        self.assertEqual(("", 0, False), guard.record("", {"q": "x"}))
        self.assertEqual(("", 1, False), guard.record("search", {"q": "x"}))
        self.assertEqual(("", 0, False), guard.record("search", {"bad": float("nan")}))
        self.assertEqual(("", 1, False), guard.record("search", {"q": "x"}))

    def test_reset_allows_a_new_nudge_for_same_failure(self):
        guard = FailedToolCallGuard(limit=1)
        self.assertEqual(("search", 1, True), guard.record("search", {}))
        guard.reset()
        self.assertEqual(("search", 1, True), guard.record("search", {}))

    def test_invalid_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            FailedToolCallGuard(limit=0)


if __name__ == "__main__":
    unittest.main()
