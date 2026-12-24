import unittest

from rag_agentic.agent.response_policy import (
    CONTENT_FILTER_FALLBACK,
    analyze_response,
    is_length_finish_reason,
    is_natural_stop_finish_reason,
)
from rag_agentic.models.api import ChatResponse, FunctionCall, LLMToolCall


class ResponsePolicyTests(unittest.TestCase):
    def test_finish_reason_aliases_are_case_and_whitespace_insensitive(self):
        for reason in ("stop", " END_TURN ", "Stop_Sequence"):
            with self.subTest(reason=reason):
                self.assertTrue(is_natural_stop_finish_reason(reason))
        for reason in ("length", "max_tokens", "MAX_OUTPUT_TOKENS", " model_context_window_exceeded "):
            with self.subTest(reason=reason):
                self.assertTrue(is_length_finish_reason(reason))
        self.assertFalse(is_natural_stop_finish_reason("content_filter"))
        self.assertFalse(is_natural_stop_finish_reason("\x1cstop\x1c"))
        self.assertFalse(is_length_finish_reason("\x1clength\x1c"))
        self.assertFalse(is_length_finish_reason("stop"))

    def test_natural_stop_strips_thinking_and_preserves_answer(self):
        response = ChatResponse(
            finish_reason="stop", content="<think>planning</think>Answer."
        )
        verdict = analyze_response(response)
        self.assertTrue(verdict.done)
        self.assertEqual("Answer.", verdict.final_answer)
        self.assertEqual("Answer.", response.content)
        self.assertFalse(verdict.truncated)

    def test_empty_natural_stop_uses_retry_path(self):
        for content in ("", "<think>reasoning only", " \n "):
            with self.subTest(content=content):
                verdict = analyze_response(ChatResponse(finish_reason="stop", content=content))
                self.assertTrue(verdict.done)
                self.assertTrue(verdict.empty_content)
                self.assertEqual("", verdict.final_answer)

    def test_content_filter_is_terminal_and_uses_fallback_only_when_empty(self):
        empty = analyze_response(ChatResponse(finish_reason="content_filter"))
        self.assertEqual(CONTENT_FILTER_FALLBACK, empty.final_answer)
        self.assertTrue(empty.done)
        provided = analyze_response(
            ChatResponse(finish_reason="content_filter", content="Blocked explanation")
        )
        self.assertEqual("Blocked explanation", provided.final_answer)

    def test_truncated_answer_ends_turn_and_marks_partial_text(self):
        response = ChatResponse(
            finish_reason="length", content="<think>planning</think>Partial answer"
        )
        verdict = analyze_response(response)
        self.assertTrue(verdict.done)
        self.assertTrue(verdict.truncated)
        self.assertEqual("Partial answer", verdict.final_answer)
        self.assertEqual("Partial answer", response.content)

    def test_truncated_empty_or_reasoning_only_uses_retry_path(self):
        for content in ("   ", "<think>only reasoning</think>"):
            with self.subTest(content=content):
                verdict = analyze_response(ChatResponse(finish_reason="max_tokens", content=content))
                self.assertTrue(verdict.done)
                self.assertTrue(verdict.empty_content)
                self.assertFalse(verdict.truncated)

    def test_go_trim_space_preserves_control_only_truncated_answer(self):
        verdict = analyze_response(ChatResponse(finish_reason="length", content="\x1c"))
        self.assertTrue(verdict.done)
        self.assertTrue(verdict.truncated)
        self.assertFalse(verdict.empty_content)
        self.assertEqual("\x1c", verdict.final_answer)

    def test_tool_calls_keep_round_non_terminal_for_all_finish_reasons(self):
        call = LLMToolCall(
            id="call-1", type="function", function=FunctionCall(name="search")
        )
        for reason in ("stop", "length", "content_filter", "unknown"):
            with self.subTest(reason=reason):
                verdict = analyze_response(
                    ChatResponse(finish_reason=reason, content="tool preamble", tool_calls=[call])
                )
                self.assertFalse(verdict.done)
                self.assertFalse(verdict.truncated)
                self.assertEqual("", verdict.final_answer)


if __name__ == "__main__":
    unittest.main()
