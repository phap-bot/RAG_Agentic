import unittest

from rag_agentic.agent.compaction_overflow import (
    is_length_stop,
    is_overflow_error,
    response_hit_context_limit,
)
from rag_agentic.models.api import ChatResponse, TokenUsage


class CompactionOverflowTests(unittest.TestCase):
    def test_provider_overflow_messages_are_recognized(self):
        examples = [
            "prompt is too long: 213462 tokens > 200000 maximum",
            '413 {"error":{"type":"request_too_large","message":"Request exceeds the maximum size"}}',
            "Your input exceeds the context window of this model",
            "Requested token count exceeds the model's maximum context length of 131072 tokens",
            "Input length (265330) exceeds model's maximum context length (262144).",
            "The input token count (1196265) exceeds the maximum number of tokens allowed (1048575)",
            "This model's maximum prompt length is 131072 but the request contains 537812 tokens",
            "Please reduce the length of the messages or completion",
            "This endpoint's maximum context length is 131072 tokens",
            "The input (300 tokens) is longer than the model's context length (200 tokens).",
            "the request exceeds the available context size, try increasing it",
            "prompt token count of 5000 exceeds the limit of 4096",
            "invalid params, context window exceeds limit",
            "Your request exceeded model token limit: 128000",
            "Prompt has 5000 tokens, but the configured context size is 4096 tokens",
            "Range of input length should be [1, 30000]",
            "context_length_exceeded",
            "context window exceeds limit",
            "too many tokens",
            "token limit exceeded",
        ]
        for message in examples:
            with self.subTest(message=message):
                self.assertTrue(is_overflow_error(RuntimeError(message)))

    def test_transient_errors_override_overflow_wording(self):
        for message in (
            "ThrottlingException: Too many tokens, please wait before trying again.",
            "service unavailable: exceeds the context window",
            "429 rate limit exceeded: token limit exceeded",
            "Too many requests: prompt is too long",
            "connection reset by peer",
            "context deadline exceeded",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_overflow_error(RuntimeError(message)))
        self.assertFalse(is_overflow_error(None))

    def test_response_context_limit_shapes(self):
        window, budget = 100_000, 8_000
        self.assertTrue(
            response_hit_context_limit(
                ChatResponse(
                    finish_reason="length",
                    usage=TokenUsage(prompt_tokens=90_000, completion_tokens=2_000),
                ),
                window,
                budget,
            )
        )
        self.assertFalse(
            response_hit_context_limit(
                ChatResponse(
                    finish_reason="length",
                    usage=TokenUsage(prompt_tokens=50_000, completion_tokens=budget),
                ),
                window,
                budget,
            )
        )
        self.assertTrue(
            response_hit_context_limit(
                ChatResponse(
                    finish_reason="stop",
                    usage=TokenUsage(prompt_tokens=window + 1, completion_tokens=10),
                ),
                window,
                budget,
            )
        )
        self.assertTrue(
            response_hit_context_limit(
                ChatResponse(
                    finish_reason="length",
                    usage=TokenUsage(prompt_tokens=window, completion_tokens=0),
                ),
                window,
                budget,
            )
        )
        self.assertFalse(
            response_hit_context_limit(
                ChatResponse(
                    finish_reason="stop",
                    usage=TokenUsage(prompt_tokens=1_000, completion_tokens=100),
                ),
                window,
                budget,
            )
        )
        self.assertFalse(
            response_hit_context_limit(
                ChatResponse(finish_reason="length"), window, budget
            )
        )
        self.assertFalse(response_hit_context_limit(None, window, budget))

    def test_length_stop_is_normalized_case_insensitively(self):
        self.assertTrue(is_length_stop("model_context_window_exceeded"))
        self.assertTrue(is_length_stop(" Model_Context_Window_Exceeded\n"))
        self.assertTrue(is_length_stop("max_output_tokens"))
        self.assertFalse(is_length_stop("stop"))
        self.assertFalse(is_length_stop("\x1cmax_tokens\x1c"))


if __name__ == "__main__":
    unittest.main()
