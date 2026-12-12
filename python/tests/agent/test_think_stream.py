import unittest

from rag_agentic.agent.think_stream import (
    ThinkStreamSplitter,
    split_think_content,
    strip_think_blocks,
)


def feed_all(chunks):
    splitter = ThinkStreamSplitter()
    reasoning = []
    answer = []
    for chunk in chunks:
        thought, visible = splitter.feed(chunk)
        reasoning.append(thought)
        answer.append(visible)
    thought, visible = splitter.flush()
    reasoning.append(thought)
    answer.append(visible)
    return "".join(reasoning), "".join(answer)


class ThinkStreamTests(unittest.TestCase):
    def test_basic_think_blocks_and_split_tags(self):
        cases = [
            (["Hello ", "world"], "", "Hello world"),
            (["<think>reasoning</think>The answer is 42."], "reasoning", "The answer is 42."),
            (["<thi", "nk>secret</think>visible"], "secret", "visible"),
            (["<think>think part</thi", "nk>answer part"], "think part", "answer part"),
            (["prefix <think>mid</think> suffix"], "mid", "prefix  suffix"),
            (["<think>one</think>A<think>two</think>B"], "onetwo", "AB"),
            (["<think>still thinking"], "still thinking", ""),
            (["if a < ", "b then"], "", "if a < b then"),
        ]
        for chunks, expected_thought, expected_answer in cases:
            with self.subTest(chunks=chunks):
                self.assertEqual((expected_thought, expected_answer), feed_all(chunks))

    def test_nonce_tags_reconstruct_identically_at_every_chunk_boundary(self):
        cases = [
            ("<think:6124c78e>private reasoning\n步骤</think:6124c78e>完整报告", "private reasoning\n步骤", "完整报告"),
            ("before<think:abcdef>one</think:abcdef>middle<think>two</think>after", "onetwo", "beforemiddleafter"),
            ("<think:6124c78e>unfinished", "unfinished", ""),
            ("<think:6124c78e>hidden</think:deadbeef>still hidden", "hidden</think:deadbeef>still hidden", ""),
            ("literal <think:invalid> example", "", "literal <think:invalid> example"),
            ("literal <think:ab> example", "", "literal <think:ab> example"),
        ]
        for content, thought, answer in cases:
            for split in range(len(content) + 1):
                with self.subTest(content=content, split=split):
                    self.assertEqual(
                        (thought, answer),
                        feed_all([content[:split], content[split:]]),
                    )
            self.assertEqual(answer.strip(), strip_think_blocks(content))

    def test_nonce_orphan_closer_retracts_prefix_as_reasoning(self):
        content = "refs\n\n任务全部结束，先整理证据。Prepare complete summary.</think:6124c78e>## 进展\n\n真正的完整答案。"
        for split in range(len(content) + 1):
            splitter = ThinkStreamSplitter()
            thought_parts = []
            answer = ""
            for chunk in (content[:split], content[split:]):
                thought, visible = splitter.feed(chunk)
                if splitter.take_answer_reset():
                    answer = ""
                thought_parts.append(thought)
                answer += visible
            thought, visible = splitter.flush()
            thought_parts.append(thought)
            answer += visible
            self.assertEqual("refs\n\n任务全部结束，先整理证据。Prepare complete summary.", "".join(thought_parts))
            self.assertEqual("## 进展\n\n真正的完整答案。", answer)
            self.assertEqual(answer, strip_think_blocks(content))

    def test_markdown_code_and_escaped_closers_remain_literal(self):
        for content in (
            "Normal answer with </think> in its explanation.",
            "~~~xml\n<think:6124c78e>example</think:6124c78e>\n~~~\nNormal answer.",
            "Use `</think:6124c78e>` as a literal tag.",
            "```xml\n<think>example</think>\n```\nNormal answer.",
            "Escaped \\</think:6124c78e> example.",
            "Invalid </think:ab> and </think:xyz12345> remain.",
        ):
            for split in range(len(content) + 1):
                with self.subTest(content=content, split=split):
                    splitter = ThinkStreamSplitter()
                    self.assertEqual(
                        ("", content), feed_all([content[:split], content[split:]])
                    )
                    self.assertFalse(splitter.take_answer_reset())
            self.assertEqual(content, strip_think_blocks(content))

    def test_orphan_recovery_bounds_live_preview_but_not_final_reasoning(self):
        prefix = "内部规划" * 6_000
        splitter = ThinkStreamSplitter()
        _, first = splitter.feed(prefix)
        self.assertEqual(prefix, first)
        thought, answer = splitter.feed("</think:6124c78e>complete answer")
        self.assertTrue(splitter.take_answer_reset())
        self.assertLessEqual(len(thought.encode("utf-8")), 16 * 1024)
        self.assertEqual("complete answer", answer)
        full_thought, full_answer = split_think_content(
            prefix + "</think:6124c78e>complete answer"
        )
        self.assertEqual(prefix, full_thought)
        self.assertEqual(answer, full_answer)


if __name__ == "__main__":
    unittest.main()
