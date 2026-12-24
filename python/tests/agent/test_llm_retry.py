import asyncio
import socket
import unittest
from datetime import timedelta

from rag_agentic.agent.llm_retry import (
    MAX_LLM_RETRY_AFTER,
    RoutedStreamError,
    is_transient_llm_error,
    llm_retry_delay,
)
from rag_agentic.models.endpoint import TransportError
from rag_agentic.models.http_transport import HTTPError


class LLMRetryTests(unittest.TestCase):
    def test_typed_http_error_uses_status_not_body_text(self):
        for status in (408, 429, 500, 502, 503, 504, 529, 599):
            with self.subTest(status=status):
                self.assertTrue(is_transient_llm_error(HTTPError(status, "", {})))
        self.assertFalse(
            is_transient_llm_error(HTTPError(400, "500 timeout rate limit", {}))
        )
        self.assertFalse(is_transient_llm_error(HTTPError(499, "temporarily unavailable", {})))

    def test_transport_timeout_connection_and_eof_errors_retry(self):
        errors = (
            TransportError("send request", ConnectionRefusedError("refused")),
            socket.timeout("timed out"),
            ConnectionResetError("reset"),
            EOFError("unexpected eof"),
        )
        for error in errors:
            with self.subTest(error=error):
                self.assertTrue(is_transient_llm_error(error))

    def test_wrapped_typed_errors_are_still_classified(self):
        try:
            raise HTTPError(503, "busy", {})
        except HTTPError as cause:
            wrapped = RuntimeError("chat call failed")
            wrapped.__cause__ = cause
        self.assertTrue(is_transient_llm_error(wrapped))

    def test_untyped_stream_errors_match_markers_and_whole_status_codes(self):
        for message in (
            "provider rate limit exceeded",
            "upstream overloaded",
            "connection was interrupted",
            "server error",
            "temporarily unavailable",
            "deadline exceeded",
            "stream stalled",
            "unexpected eof in response",
            "the model's response ended before it finished (connection interrupted)",
            "upstream returned 502",
        ):
            with self.subTest(message=message):
                self.assertTrue(is_transient_llm_error(RuntimeError(message)))
        self.assertFalse(is_transient_llm_error(RuntimeError("max_tokens 5000")))
        self.assertFalse(is_transient_llm_error(RuntimeError("request id 4297")))
        self.assertFalse(is_transient_llm_error(RuntimeError("invalid api key")))

    def test_cancellation_is_never_retryable(self):
        self.assertFalse(is_transient_llm_error(None))
        self.assertFalse(is_transient_llm_error(asyncio.CancelledError()))
        self.assertFalse(is_transient_llm_error(RuntimeError("request canceled")))
        self.assertFalse(is_transient_llm_error(RoutedStreamError("stream interrupted")))
        try:
            raise asyncio.CancelledError()
        except asyncio.CancelledError as cause:
            wrapped = RuntimeError("call aborted")
            wrapped.__cause__ = cause
        self.assertFalse(is_transient_llm_error(wrapped))

    def test_delay_is_linear_and_retry_after_can_only_raise_it(self):
        cases = (
            (HTTPError(503, "", {}), 2, timedelta(seconds=2)),
            (RuntimeError("timeout"), 1, timedelta(seconds=1)),
            (HTTPError(429, "", {"Retry-After": "7"}), 1, timedelta(seconds=7)),
            (HTTPError(429, "", {"Retry-After": "1"}), 3, timedelta(seconds=3)),
            (HTTPError(503, "", {"Retry-After": "3600"}), 1, MAX_LLM_RETRY_AFTER),
            (HTTPError(429, "", {"Retry-After": "soon"}), 1, timedelta(seconds=1)),
        )
        for error, attempt, expected in cases:
            with self.subTest(error=error, attempt=attempt):
                self.assertEqual(expected, llm_retry_delay(error, attempt))


if __name__ == "__main__":
    unittest.main()
