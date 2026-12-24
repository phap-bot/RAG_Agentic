import unittest

from rag_agentic.agent.compaction_transcript import (
    archive_line,
    message_text,
    raw_archive,
    render_tool_args,
    serialize_conversation,
    truncate_text,
)
from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import FunctionCall, Message, MessageContentPart, ToolCall


class CompactionTranscriptTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def test_multipart_text_is_preferred_over_legacy_content(self):
        message = Message(
            role="user",
            content="stale content",
            multi_content=[
                MessageContentPart(type="text", text="first"),
                MessageContentPart(type="image_url"),
                MessageContentPart(type="text", text=" and second"),
            ],
        )
        self.assertEqual("first and second", message_text(message))
        self.assertEqual("[User]: first and second", serialize_conversation([message]))
        self.assertNotIn("stale content", archive_line(message))

    def test_conversation_transcript_renders_roles_reasoning_and_calls(self):
        messages = [
            Message(role="system", content="ignored instructions"),
            Message(role="user", content="question"),
            Message(
                role="assistant",
                content="answer",
                reasoning_content="thought",
                tool_calls=[
                    ToolCall(
                        function=FunctionCall(name="search", arguments='{"q":"x"}')
                    )
                ],
            ),
            Message(role="tool", name="search", content="result"),
        ]
        self.assertEqual(
            "[User]: question\n\n[Assistant thinking]: thought\n\n"
            '[Assistant]: answer\n\n[Assistant tool calls]: search(q="x")\n\n'
            "[Tool result search]: result",
            serialize_conversation(messages),
        )
        self.assertNotIn("ignored instructions", serialize_conversation(messages))

    def test_tool_arguments_are_sorted_and_oversized_values_are_clipped(self):
        self.assertEqual('a=1, z="last"', render_tool_args('{"z":"last","a":1}'))
        self.assertEqual("not json", render_tool_args("not json"))
        rendered = render_tool_args('{"body":"' + "x" * 500 + '"}')
        suffix = "\n\n[... 102 more characters truncated]"
        self.assertEqual(len("body=") + 400 + len(suffix), len(rendered))
        self.assertTrue(rendered.endswith(suffix))

    def test_truncate_counts_unicode_characters_and_trims_outer_space(self):
        self.assertEqual("hello", truncate_text("  hello  ", 5))
        self.assertEqual("\x1c hello", truncate_text("\x1c hello", 20))
        self.assertEqual(
            "你好\n\n[... 2 more characters truncated]",
            truncate_text("你好世界", 2),
        )

    def test_archive_omits_oldest_lines_to_fit_newest_within_budget(self):
        messages = [
            Message(role="user", content="old request"),
            Message(role="assistant", content="old answer"),
            Message(role="user", content="latest request"),
        ]
        newest_line = archive_line(messages[-1])
        archive = raw_archive(
            messages, self.estimator.estimate_string(newest_line), self.estimator
        )
        self.assertIn("[2 earlier messages omitted]", archive)
        self.assertIn("latest request", archive)
        self.assertNotIn("old request", archive)

    def test_archive_keeps_tool_call_context_and_skips_unknown_roles(self):
        messages = [
            Message(role="system", content="hidden"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        function=FunctionCall(
                            name="write_file", arguments='{"path":"/workspace/a.txt"}'
                        )
                    )
                ],
            ),
            Message(role="tool", name="write_file", content="saved"),
        ]
        archive = raw_archive(messages, 0, self.estimator)
        self.assertIn('write_file(path="/workspace/a.txt")', archive)
        self.assertIn("Tool[write_file]: saved", archive)
        self.assertNotIn("hidden", archive)


if __name__ == "__main__":
    unittest.main()
