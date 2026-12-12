import unittest

from rag_agentic.agent.empty_response_retry import (
    EMPTY_RESPONSE_RETRY_NOTICE,
    MAX_EMPTY_RESPONSE_RETRIES,
    STALLED_ANSWER_FALLBACK,
    EmptyResponseRetryPolicy,
)


class EmptyResponseRetryTests(unittest.TestCase):
    def test_retry_notice_is_scheduled_for_each_bounded_retry(self):
        policy = EmptyResponseRetryPolicy()
        for attempt in range(1, MAX_EMPTY_RESPONSE_RETRIES + 1):
            with self.subTest(attempt=attempt):
                decision = policy.record_empty_response()
                self.assertTrue(decision.retry)
                self.assertEqual(attempt, decision.attempt)
                self.assertEqual(EMPTY_RESPONSE_RETRY_NOTICE, decision.runtime_notice)
                self.assertEqual(EMPTY_RESPONSE_RETRY_NOTICE, policy.take_runtime_notice())
                self.assertEqual("", policy.take_runtime_notice())

    def test_exhaustion_returns_fallback_without_scheduling_another_retry(self):
        policy = EmptyResponseRetryPolicy()
        for _ in range(MAX_EMPTY_RESPONSE_RETRIES):
            policy.record_empty_response()
        decision = policy.record_empty_response()
        self.assertFalse(decision.retry)
        self.assertEqual(MAX_EMPTY_RESPONSE_RETRIES + 1, decision.attempt)
        self.assertEqual(STALLED_ANSWER_FALLBACK, decision.fallback_answer)
        self.assertEqual("", decision.runtime_notice)
        self.assertEqual("", policy.take_runtime_notice())

    def test_zero_retry_budget_falls_back_immediately(self):
        policy = EmptyResponseRetryPolicy(max_retries=0)
        decision = policy.record_empty_response()
        self.assertFalse(decision.retry)
        self.assertEqual(STALLED_ANSWER_FALLBACK, decision.fallback_answer)

    def test_custom_fallback_is_used_after_exhaustion(self):
        policy = EmptyResponseRetryPolicy(max_retries=0, fallback_answer="custom")
        self.assertEqual("custom", policy.record_empty_response().fallback_answer)

    def test_invalid_policy_configuration_is_rejected(self):
        for kwargs in (
            {"max_retries": -1},
            {"fallback_answer": ""},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EmptyResponseRetryPolicy(**kwargs)


if __name__ == "__main__":
    unittest.main()
