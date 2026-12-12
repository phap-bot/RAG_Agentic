import unittest

from rag_agentic.agent.compaction import CompactionSettings, summarizer_prompt_tokens
from rag_agentic.agent.compaction_prompts import (
    INITIAL_SUMMARIZATION_INSTRUCTIONS,
    SPLIT_TURN_SEPARATOR,
    SUMMARIZATION_SYSTEM_PROMPT,
    TURN_PREFIX_INSTRUCTIONS,
    UPDATE_SUMMARIZATION_INSTRUCTIONS,
)
from rag_agentic.agent.token import Estimator


class CompactionPromptTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def test_prompts_preserve_structured_memory_and_update_rules(self):
        self.assertIn("## Goal", INITIAL_SUMMARIZATION_INSTRUCTIONS)
        self.assertIn("## Critical Context", INITIAL_SUMMARIZATION_INSTRUCTIONS)
        self.assertIn("PRESERVE information from the previous summary", UPDATE_SUMMARIZATION_INSTRUCTIONS)
        self.assertIn("must not be longer than the previous summary", UPDATE_SUMMARIZATION_INSTRUCTIONS)
        self.assertIn("## Original Request", TURN_PREFIX_INSTRUCTIONS)
        self.assertIn("retained in the conversation", TURN_PREFIX_INSTRUCTIONS)
        self.assertIn("ONLY output the structured summary", SUMMARIZATION_SYSTEM_PROMPT)
        self.assertIn("Turn Context (split turn)", SPLIT_TURN_SEPARATOR)

    def test_prompt_token_budget_uses_longest_instruction_plus_slack(self):
        longest = max(
            self.estimator.estimate_string(INITIAL_SUMMARIZATION_INSTRUCTIONS),
            self.estimator.estimate_string(UPDATE_SUMMARIZATION_INSTRUCTIONS),
            self.estimator.estimate_string(TURN_PREFIX_INSTRUCTIONS),
        )
        expected = self.estimator.estimate_string(SUMMARIZATION_SYSTEM_PROMPT) + longest + 256
        self.assertEqual(expected, summarizer_prompt_tokens(self.estimator))

    def test_summarizer_input_budget_reserves_completion_prompt_and_summary(self):
        settings = CompactionSettings(max_context_tokens=50_000)
        previous = "Remember the user's original goal."
        completion_tokens = 2_000
        fixed = (
            completion_tokens
            + summarizer_prompt_tokens(self.estimator)
            + self.estimator.estimate_string(previous)
        )
        self.assertEqual(
            (50_000 - fixed) * 9 // 10,
            settings.summarizer_input_budget(self.estimator, previous, completion_tokens),
        )
        self.assertEqual(
            0,
            CompactionSettings().summarizer_input_budget(self.estimator, "", 100),
        )
        self.assertEqual(
            1,
            CompactionSettings(max_context_tokens=1).summarizer_input_budget(
                self.estimator, "", 100
            ),
        )


if __name__ == "__main__":
    unittest.main()
