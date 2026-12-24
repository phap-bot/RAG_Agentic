import unittest

from rag_agentic.agent.loop_guard import (
    MAX_CONSECUTIVE_LENGTH_ROUNDS,
    MAX_REPEATED_RESPONSE_ROUNDS,
    STALLED_ANSWER_FALLBACK,
    TRUNCATED_ANSWER_FALLBACK,
    ResponseLoopGuard,
)
from rag_agentic.models.api import ChatResponse, FunctionCall, LLMToolCall


def tool_call():
    return LLMToolCall(id="c1", type="function", function=FunctionCall(name="lookup"))


class ResponseLoopGuardTests(unittest.TestCase):
    def test_identical_plain_responses_trip_on_expected_round(self):
        guard = ResponseLoopGuard()
        for _ in range(MAX_REPEATED_RESPONSE_ROUNDS):
            decision = guard.observe(ChatResponse(finish_reason="unrecognised", content="repeat"))
            self.assertFalse(decision.stop)
        decision = guard.observe(ChatResponse(finish_reason="unrecognised", content="repeat"))
        self.assertTrue(decision.stop)
        self.assertEqual("repeated_response", decision.reason)
        self.assertEqual("repeat", decision.answer)
        self.assertFalse(decision.truncated)

    def test_repeated_empty_responses_use_stalled_fallback(self):
        guard = ResponseLoopGuard()
        for _ in range(MAX_REPEATED_RESPONSE_ROUNDS):
            decision = guard.observe(ChatResponse(content=" \n "))
            self.assertFalse(decision.stop)
        decision = guard.observe(ChatResponse(content=" \n "))
        self.assertEqual(STALLED_ANSWER_FALLBACK, decision.answer)

    def test_go_trim_space_preserves_control_only_repeated_answer(self):
        guard = ResponseLoopGuard()
        guard.observe(ChatResponse(content="\x1c"))
        guard.observe(ChatResponse(content="\x1c"))
        decision = guard.observe(ChatResponse(content="\x1c"))
        self.assertTrue(decision.stop)
        self.assertEqual("\x1c", decision.answer)

    def test_tool_work_breaks_repeated_plain_response_sequence(self):
        guard = ResponseLoopGuard()
        for _ in range(2):
            guard.observe(ChatResponse(content="same"))
        decision = guard.observe(ChatResponse(content="same", tool_calls=[tool_call()]))
        self.assertFalse(decision.stop)
        self.assertFalse(guard.observe(ChatResponse(content="same")).stop)
        self.assertFalse(guard.observe(ChatResponse(content="same")).stop)
        self.assertTrue(guard.observe(ChatResponse(content="same")).stop)

    def test_consecutive_length_cutoffs_trip_even_with_tool_calls(self):
        guard = ResponseLoopGuard()
        for _ in range(MAX_CONSECUTIVE_LENGTH_ROUNDS - 1):
            decision = guard.observe(
                ChatResponse(finish_reason="length", tool_calls=[tool_call()])
            )
            self.assertFalse(decision.stop)
        decision = guard.observe(
            ChatResponse(finish_reason="max_tokens", content="partial", tool_calls=[tool_call()])
        )
        self.assertTrue(decision.stop)
        self.assertEqual("consecutive_length", decision.reason)
        self.assertEqual(TRUNCATED_ANSWER_FALLBACK, decision.answer)
        self.assertTrue(decision.truncated)

    def test_length_cutoff_without_tool_calls_preserves_partial_answer(self):
        guard = ResponseLoopGuard()
        for _ in range(MAX_CONSECUTIVE_LENGTH_ROUNDS - 1):
            guard.observe(ChatResponse(finish_reason="length"))
        decision = guard.observe(
            ChatResponse(finish_reason="length", content="partial answer")
        )
        self.assertEqual("partial answer", decision.answer)

    def test_empty_length_streak_uses_truncation_fallback(self):
        guard = ResponseLoopGuard()
        for _ in range(MAX_CONSECUTIVE_LENGTH_ROUNDS - 1):
            guard.observe(ChatResponse(finish_reason="length", tool_calls=[tool_call()]))
        decision = guard.observe(
            ChatResponse(finish_reason="length", content=" \n ", tool_calls=[tool_call()])
        )
        self.assertEqual(TRUNCATED_ANSWER_FALLBACK, decision.answer)
        self.assertTrue(decision.truncated)

    def test_non_length_round_resets_length_streak(self):
        guard = ResponseLoopGuard()
        guard.observe(ChatResponse(finish_reason="length", tool_calls=[tool_call()]))
        guard.observe(ChatResponse(finish_reason="stop", tool_calls=[tool_call()]))
        for _ in range(MAX_CONSECUTIVE_LENGTH_ROUNDS - 1):
            decision = guard.observe(
                ChatResponse(finish_reason="length", tool_calls=[tool_call()])
            )
            self.assertFalse(decision.stop)
        self.assertTrue(
            guard.observe(ChatResponse(finish_reason="length", tool_calls=[tool_call()])).stop
        )

    def test_nonpositive_limits_are_rejected(self):
        for kwargs in ({"max_repeated_rounds": 0}, {"max_length_rounds": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ResponseLoopGuard(**kwargs)


if __name__ == "__main__":
    unittest.main()
