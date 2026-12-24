import unittest

from rag_agentic.agent.compaction_fileops import FileOps, extract_file_ops
from rag_agentic.models.api import FunctionCall, Message, MessageContentPart, ToolCall


def tool_call(name, arguments):
    return Message(
        role="assistant",
        tool_calls=[ToolCall(function=FunctionCall(name=name, arguments=arguments))],
    )


class CompactionFileOpsTests(unittest.TestCase):
    def test_reads_and_modifications_are_classified_and_deduplicated(self):
        ops = extract_file_ops(
            "",
            [
                tool_call("write_sandbox_file", '{"path":"/workspace/out.html"}'),
                tool_call("edit_sandbox_file", '{"path":"/workspace/out.html"}'),
                tool_call("read_file", '{"path":"/workspace/input.txt"}'),
                tool_call("read_file", '{"path":"skill://pdf/SKILL.md"}'),
                tool_call("shell_exec", '{"command":"ls"}'),
            ],
        )
        self.assertEqual(
            (["/workspace/input.txt", "skill://pdf/SKILL.md"], ["/workspace/out.html"]),
            ops.resolve(),
        )

    def test_go_trim_space_preserves_non_space_control_characters_in_paths(self):
        ops = extract_file_ops(
            "", [tool_call("read_file", '{"path":"\\u001c/workspace/a\\u001c"}')]
        )
        self.assertEqual((["\x1c/workspace/a\x1c"], []), ops.resolve())

    def test_read_then_write_is_only_reported_as_modified(self):
        ops = extract_file_ops(
            "",
            [
                tool_call("read_sandbox_file", '{"path":"/workspace/out.html"}'),
                tool_call("write_sandbox_file", '{"path":"/workspace/out.html"}'),
            ],
        )
        self.assertEqual(([], ["/workspace/out.html"]), ops.resolve())

    def test_malformed_arguments_and_non_string_paths_are_ignored(self):
        ops = extract_file_ops(
            "",
            [
                tool_call("write_sandbox_file", '{"path":"/workspace/a","content":"'),
                tool_call("write_sandbox_file", '{"path":42}'),
            ],
        )
        self.assertEqual(([], []), ops.resolve())

    def test_previous_summary_file_block_is_inherited(self):
        earlier = FileOps(written=["/workspace/old.txt"], read=["/workspace/input.txt"])
        ops = extract_file_ops(
            "Earlier notes." + earlier.format(),
            [tool_call("write_sandbox_file", '{"path":"/workspace/new.txt"}')],
        )
        self.assertEqual(
            (["/workspace/input.txt"], ["/workspace/old.txt", "/workspace/new.txt"]),
            ops.resolve(),
        )

    def test_multipart_text_is_scanned_for_inherited_file_blocks(self):
        message = Message(
            role="user",
            multi_content=[
                MessageContentPart(
                    type="text",
                    text="<modified-files>\n/workspace/kept.txt\n</modified-files>",
                )
            ],
        )
        self.assertEqual(
            ([], ["/workspace/kept.txt"]), extract_file_ops("", [message]).resolve()
        )

    def test_file_block_is_empty_until_a_path_was_touched(self):
        self.assertEqual("", FileOps().format())

    def test_tracked_paths_are_bounded_to_the_most_recent_fifty(self):
        messages = [
            tool_call("write_sandbox_file", '{"path":"/workspace/%d.txt"}' % index)
            for index in range(60)
        ]
        _, modified = extract_file_ops("", messages).resolve()
        self.assertEqual(50, len(modified))
        self.assertNotIn("/workspace/0.txt", modified)
        self.assertEqual("/workspace/59.txt", modified[-1])


if __name__ == "__main__":
    unittest.main()
