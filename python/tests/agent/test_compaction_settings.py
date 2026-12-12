import unittest

from rag_agentic.agent.compaction import (
    DEFAULT_KEEP_RECENT_TOKENS,
    DEFAULT_RESERVE_TOKENS,
    DEFAULT_SUMMARIZATION_STALL_TIMEOUT_SECONDS,
    CompactionSettings,
)


class CompactionSettingsTests(unittest.TestCase):
    def test_normalize_fills_defaults_without_mutating_original(self):
        original = CompactionSettings(enabled=True)
        normalized = original.normalize()
        self.assertEqual(DEFAULT_RESERVE_TOKENS, normalized.reserve_tokens)
        self.assertEqual(DEFAULT_KEEP_RECENT_TOKENS, normalized.keep_recent_tokens)
        self.assertEqual(0, original.reserve_tokens)
        self.assertEqual(0, original.keep_recent_tokens)

    def test_keep_recent_is_quarter_of_usable_small_context(self):
        settings = CompactionSettings(
            max_context_tokens=20_000,
            reserve_tokens=8_000,
        ).normalize()
        self.assertEqual(3_000, settings.keep_recent_tokens)
        self.assertEqual(
            DEFAULT_KEEP_RECENT_TOKENS,
            CompactionSettings(max_context_tokens=200_000).normalize().keep_recent_tokens,
        )

    def test_threshold_uses_absolute_reserve_and_strict_boundary(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=128_000,
            reserve_tokens=28_672,
        ).normalize()
        self.assertEqual(99_328, settings.threshold())
        self.assertFalse(settings.should_compact(settings.threshold()))
        self.assertTrue(settings.should_compact(settings.threshold() + 1))

    def test_missing_window_and_disabled_settings_never_trigger(self):
        self.assertEqual(0, CompactionSettings(enabled=True).threshold())
        self.assertFalse(CompactionSettings(enabled=True).should_compact(1_000_000))
        disabled = CompactionSettings(max_context_tokens=1_000).normalize()
        self.assertFalse(disabled.should_compact(1_000_000))

    def test_summary_budgets_respect_caps_and_minimum(self):
        settings = CompactionSettings(
            reserve_tokens=10_000,
            keep_recent_tokens=4_000,
            max_summary_tokens=5_000,
        )
        self.assertEqual(4_000, settings.summary_budget())
        self.assertEqual(2_000, settings.turn_prefix_budget())
        self.assertEqual(
            1_024,
            CompactionSettings(reserve_tokens=1, keep_recent_tokens=1).summary_budget(),
        )

    def test_stall_timeout_uses_default_or_positive_override(self):
        self.assertEqual(
            DEFAULT_SUMMARIZATION_STALL_TIMEOUT_SECONDS,
            CompactionSettings().summarization_stall_timeout(),
        )
        self.assertEqual(7.5, CompactionSettings(stall_timeout_seconds=7.5).summarization_stall_timeout())


if __name__ == "__main__":
    unittest.main()
