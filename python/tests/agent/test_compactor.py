from threading import Event
from threading import Timer
import unittest

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compaction_prompts import (
    INITIAL_SUMMARIZATION_INSTRUCTIONS,
    TURN_PREFIX_INSTRUCTIONS,
    UPDATE_SUMMARIZATION_INSTRUCTIONS,
)
from rag_agentic.agent.compaction_prepare import SUMMARY_PREFIX, SUMMARY_SUFFIX
from rag_agentic.agent.compactor import (
    CompactionCancelled,
    CompactionReason,
    Compactor,
    ErrNothingToCompact,
    FALLBACK_OMISSION,
    STREAM_ENDED_EARLY_ERROR,
    build_summarization_prompt,
    fit_fallback_text,
    validate_summary,
)
from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import (
    MESSAGE_KIND_COMPACTION_SUMMARY,
    FunctionCall,
    Message,
    ToolCall,
)
from rag_agentic.models.stream import ResponseType, StreamResponse


def answer(text, finish_reason="stop"):
    return [
        StreamResponse(response_type=ResponseType.THINKING, content="reasoning"),
        StreamResponse(response_type=ResponseType.ANSWER, content=text),
        StreamResponse(done=True, finish_reason=finish_reason),
    ]


class StubChat:
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((messages, options, cancellation_event))
        script = self.scripts.pop(0)
        if isinstance(script, Exception):
            raise script
        if callable(script):
            return script(cancellation_event)
        return iter(script)


class CompactorTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def settings(self, **kwargs):
        values = {
            "max_context_tokens": 50_000,
            "reserve_tokens": 8_000,
            "keep_recent_tokens": 100,
        }
        values.update(kwargs)
        return CompactionSettings(**values)

    def history(self, *, file_path="/workspace/report.txt"):
        old_user = Message(role="user", content="old request " * 100, turn_id="stored-1")
        old_assistant = Message(
            role="assistant",
            content="old response " * 100,
            turn_id="stored-1",
            tool_calls=[
                ToolCall(
                    id="write-1",
                    function=FunctionCall(
                        name="write_sandbox_file",
                        arguments='{"path":"' + file_path + '"}',
                    ),
                )
            ],
        )
        return [
            Message(role="system", content="agent instructions"),
            old_user,
            old_assistant,
            Message(role="user", content="latest request"),
            Message(role="assistant", content="latest response"),
        ]

    def test_build_prompt_frames_transcript_previous_summary_and_omissions(self):
        prompt = build_summarization_prompt(
            [Message(role="user", content="request")],
            omitted=3,
            previous_summary="Original goal.",
            instructions=UPDATE_SUMMARIZATION_INSTRUCTIONS,
        )
        self.assertTrue(prompt.startswith("<conversation>\n"))
        self.assertIn("[3 earlier messages are not shown", prompt)
        self.assertIn("[User]: request", prompt)
        self.assertIn("</conversation>\n\n<previous-summary>\nOriginal goal.", prompt)
        self.assertTrue(prompt.endswith(UPDATE_SUMMARIZATION_INSTRUCTIONS))

    def test_summary_validation_rejects_empty_and_truncated_responses(self):
        self.assertIsNone(validate_summary(" usable ", "stop"))
        with self.assertRaisesRegex(ValueError, "empty response from LLM"):
            validate_summary("  ", "stop")
        for reason in ("incomplete", "length", "max_tokens", "max_output_tokens", "model_context_window_exceeded"):
            with self.subTest(reason=reason):
                with self.assertRaises(ValueError) as raised:
                    validate_summary("partial summary", reason)
                if reason == "incomplete":
                    self.assertEqual(STREAM_ENDED_EARLY_ERROR, str(raised.exception))

    def test_fit_fallback_text_uses_unicode_safe_prefix_or_suffix(self):
        def fits_prefix(text):
            return len(text) <= 3

        def fits_suffix(text):
            return len(text) <= 3

        self.assertEqual("你好世", fit_fallback_text("你好世界", fits_prefix, keep_end=False))
        self.assertEqual("好世界", fit_fallback_text("你好世界", fits_suffix, keep_end=True))

    def test_compact_summarizes_old_history_and_builds_stored_turn_checkpoint(self):
        client = StubChat([answer("## Goal\nContinue the report.")])
        compactor = Compactor(client, self.estimator, self.settings())
        messages = self.history()
        result = compactor.compact(messages, CompactionReason.THRESHOLD)
        self.assertEqual(1, len(client.calls))
        self.assertIn(INITIAL_SUMMARIZATION_INSTRUCTIONS, client.calls[0][0][-1].content)
        self.assertIn("/workspace/report.txt", result.summary)
        self.assertEqual("stored-1", result.checkpoint.turn_id)
        self.assertIn("/workspace/report.txt", result.checkpoint.summary)
        self.assertEqual("system", result.messages[0].role)
        self.assertEqual("latest response", result.messages[-1].content)
        self.assertTrue(result.tokens_before > result.tokens_after)
        self.assertEqual(CompactionReason.THRESHOLD, result.reason)

    def test_previous_summary_selects_update_instructions(self):
        previous = Message(
            role="user",
            kind=MESSAGE_KIND_COMPACTION_SUMMARY,
            content=SUMMARY_PREFIX + "Original goal" + SUMMARY_SUFFIX,
        )
        messages = [
            Message(role="system"),
            previous,
            Message(role="user", content="old work " * 80),
            Message(role="assistant", content="old result " * 80),
            Message(role="user", content="latest"),
            Message(role="assistant", content="answer"),
        ]
        client = StubChat([answer("Updated summary")])
        compactor = Compactor(client, self.estimator, self.settings())
        compactor.compact(messages)
        self.assertIn(UPDATE_SUMMARIZATION_INSTRUCTIONS, client.calls[0][0][-1].content)
        self.assertIn("<previous-summary>\nOriginal goal", client.calls[0][0][-1].content)

    def test_split_turn_uses_prefix_prompt_and_does_not_checkpoint_live_turn(self):
        messages = [
            Message(role="system", content="system"),
            Message(role="user", content="original request"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        function=FunctionCall(
                            name="write_sandbox_file",
                            arguments='{"path":"/workspace/live.txt"}',
                        ),
                    )
                ],
            ),
            Message(role="tool", name="write_sandbox_file", content="large output " * 100),
            Message(role="assistant", content="latest response"),
        ]
        client = StubChat([answer("Original request: make a file")])
        compactor = Compactor(client, self.estimator, self.settings())
        result = compactor.compact(messages, CompactionReason.OVERFLOW)
        self.assertTrue(result.split_turn)
        self.assertEqual(1, len(client.calls))
        self.assertIn(TURN_PREFIX_INSTRUCTIONS, client.calls[0][0][-1].content)
        self.assertIn("Turn Context (split turn)", result.summary)
        self.assertIn("/workspace/live.txt", result.summary)
        self.assertIsNone(result.checkpoint)
        self.assertEqual("latest response", result.messages[-1].content)

    def test_retry_then_succeed_and_failed_attempts_degrade_to_archive(self):
        retry_client = StubChat([RuntimeError("temporary"), answer("Recovered summary")])
        messages = self.history()
        result = Compactor(retry_client, self.estimator, self.settings()).compact(messages)
        self.assertEqual(2, len(retry_client.calls))
        self.assertFalse(result.degraded)

        failed_client = StubChat([RuntimeError("one"), RuntimeError("two")])
        degraded = Compactor(failed_client, self.estimator, self.settings()).compact(messages)
        self.assertTrue(degraded.degraded)
        self.assertIn("Raw conversation archive", degraded.summary)
        self.assertIn("old request", degraded.summary)
        self.assertEqual(2, len(failed_client.calls))

    def test_stream_error_and_length_stop_retry_instead_of_accepting_partial_summary(self):
        stream_error = [
            StreamResponse(response_type=ResponseType.ERROR, content="provider failed"),
            StreamResponse(done=True),
        ]
        client = StubChat([stream_error, answer("Complete summary")])
        result = Compactor(client, self.estimator, self.settings()).compact(self.history())
        self.assertFalse(result.degraded)
        self.assertEqual(2, len(client.calls))

        client = StubChat([answer("cut off", "length"), answer("Complete summary")])
        result = Compactor(client, self.estimator, self.settings()).compact(self.history())
        self.assertFalse(result.degraded)
        self.assertEqual(2, len(client.calls))

    def test_stalled_stream_is_cancelled_and_falls_back_after_retries(self):
        def stalled(cancellation_event):
            def chunks():
                while not cancellation_event.wait(0.005):
                    pass
                return
                yield  # make this a generator

            return chunks()

        client = StubChat([stalled, stalled])
        settings = self.settings(stall_timeout_seconds=0.03)
        result = Compactor(client, self.estimator, settings).compact(self.history())
        self.assertTrue(result.degraded)
        self.assertEqual(2, len(client.calls))
        self.assertTrue(all(event.is_set() for _, _, event in client.calls))

    def test_fallback_bounds_previous_summary_and_archive_together(self):
        client = StubChat([])
        compactor = Compactor(client, self.estimator, self.settings())
        previous = (
            "Original goal: prepare a useful analysis.\n"
            + "obsolete detail " * 2_000
            + "\n<modified-files>\n/workspace/old.csv\n</modified-files>"
        )
        messages = [
            Message(role="user", content="old context " * 300),
            Message(role="assistant", content="old work " * 300),
            Message(role="user", content="Latest task: create final_report.csv"),
        ]
        summary = compactor.fallback_summary(previous, messages, budget=180)
        self.assertLessEqual(self.estimator.estimate_string(summary), 180)
        self.assertIn("Original goal: prepare a useful analysis.", summary)
        self.assertIn(FALLBACK_OMISSION, summary)
        self.assertIn("Latest task: create final_report.csv", summary)
        self.assertNotIn("/workspace/old.csv", summary)

    def test_parent_cancellation_during_stall_does_not_degrade_or_retry(self):
        def stalled(cancellation_event):
            def chunks():
                while not cancellation_event.wait(0.005):
                    pass
                return
                yield

            return chunks()

        parent = Event()
        Timer(0.02, parent.set).start()
        client = StubChat([stalled, stalled])
        compactor = Compactor(
            client,
            self.estimator,
            self.settings(stall_timeout_seconds=0.2),
        )
        with self.assertRaises(CompactionCancelled):
            compactor.compact(self.history(), cancellation_event=parent)
        self.assertEqual(1, len(client.calls))
        self.assertTrue(client.calls[0][2].is_set())

    def test_parent_cancellation_propagates_without_degraded_compaction(self):
        cancelled = Event()
        cancelled.set()
        client = StubChat([answer("should not run")])
        compactor = Compactor(client, self.estimator, self.settings())
        with self.assertRaises(CompactionCancelled):
            compactor.compact(self.history(), cancellation_event=cancelled)
        self.assertEqual([], client.calls)

    def test_nothing_to_compact_is_a_clear_stop_signal(self):
        messages = [Message(role="system"), Message(role="user", content="only message")]
        compactor = Compactor(StubChat([]), self.estimator, self.settings(keep_recent_tokens=100_000))
        with self.assertRaises(ErrNothingToCompact):
            compactor.compact(messages)


if __name__ == "__main__":
    unittest.main()
