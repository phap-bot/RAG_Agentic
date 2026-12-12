import unittest

from rag_agentic.agent.token import Estimator
from rag_agentic.agent.tool_result_budget import (
    compact_tool_message,
    compacted_tool_result_marker,
    tool_result_budget,
    trim_tool_results_to_budget,
)
from rag_agentic.models.api import FunctionCall, Message, ToolCall


class ToolResultBudgetTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def test_tool_result_budget_is_twenty_percent_clamped_to_eight_and_thirty_two_k(self):
        self.assertEqual(32_768, tool_result_budget(0))
        self.assertEqual(8_192, tool_result_budget(10_000))
        self.assertEqual(20_000, tool_result_budget(100_000))
        self.assertEqual(32_768, tool_result_budget(1_000_000))

    def test_trimming_keeps_newest_result_pairing_and_does_not_mutate_source(self):
        messages = [
            Message(role="user", content="the question"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id=f"call-{i}", function=FunctionCall(name=f"tool-{i}"))
                    for i in range(1, 4)
                ],
            ),
            Message(role="tool", name="one", tool_call_id="call-1", content="alpha beta gamma " * 1000),
            Message(role="tool", name="two", tool_call_id="call-2", content="delta epsilon zeta " * 1000),
            Message(role="tool", name="three", tool_call_id="call-3", content="newest result " * 100),
        ]
        newest_cost = self.estimator.estimate_message(messages[-1])
        marker_cost = sum(
            self.estimator.estimate_message(
                Message(
                    role="tool",
                    name=messages[index].name,
                    tool_call_id=messages[index].tool_call_id,
                    content=compacted_tool_result_marker(messages[index].content),
                )
            )
            for index in (2, 3)
        )
        trimmed, changed = trim_tool_results_to_budget(
            messages, self.estimator, newest_cost + marker_cost
        )
        self.assertTrue(changed)
        self.assertIn("Tool result compacted", trimmed[2].content)
        self.assertIn("Tool result compacted", trimmed[3].content)
        self.assertEqual(messages[4].content, trimmed[4].content)
        self.assertEqual(messages[1].tool_calls, trimmed[1].tool_calls)
        self.assertEqual("alpha beta gamma " * 1000, messages[2].content)
        self.assertLessEqual(
            sum(self.estimator.estimate_message(trimmed[index]) for index in (2, 3, 4)),
            newest_cost + marker_cost,
        )

    def test_trim_is_noop_when_under_budget_or_no_tool_results(self):
        messages = [Message(role="user", content="question"), Message(role="assistant", content="answer")]
        same, changed = trim_tool_results_to_budget(messages, self.estimator, 1)
        self.assertIs(messages, same)
        self.assertFalse(changed)
        same, changed = trim_tool_results_to_budget(
            [Message(role="tool", content="result")], self.estimator, 10_000
        )
        self.assertFalse(changed)
        self.assertEqual("result", same[0].content)
        same, changed = trim_tool_results_to_budget(messages, None, 0)
        self.assertIs(messages, same)
        self.assertFalse(changed)

    def test_mcp_tool_catalog_is_omitted_without_partial_schema_preview(self):
        message = Message(
            role="tool",
            name="discover_mcp_tools",
            content="complete catalog with parameter schemas " * 500,
        )
        original = message.content
        compacted = compact_tool_message(message, 20, self.estimator)
        self.assertIn("MCP directory result omitted", compacted.content)
        self.assertNotIn("preview omitted", compacted.content)
        self.assertEqual(original, message.content)

    def test_tool_preview_keeps_head_and_tail_with_original_byte_count(self):
        message = Message(role="tool", content="αβγδεζηθ " * 300)
        marker = compacted_tool_result_marker(message.content)
        self.assertIn(f"original_bytes={len(message.content.encode('utf-8'))}", marker)
        budget = self.estimator.estimate_message(
            Message(role="tool", content=marker + "\n\nαβγδ\n...[tool result preview omitted]...\nζηθ")
        )
        compacted = compact_tool_message(message, budget, self.estimator)
        self.assertIn("tool result preview omitted", compacted.content)
        self.assertTrue(compacted.content.startswith(marker))
        self.assertLessEqual(self.estimator.estimate_message(compacted), budget)


if __name__ == "__main__":
    unittest.main()
