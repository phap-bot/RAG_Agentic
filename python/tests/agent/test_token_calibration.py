import unittest

from rag_agentic.agent.token import Estimator
from rag_agentic.agent.token_calibration import (
    MAX_PLAUSIBLE_TOKEN_RATIO,
    MIN_CALIBRATION_TOKENS,
    MIN_PLAUSIBLE_TOKEN_RATIO,
    TokenCalibration,
    has_image_parts,
)
from rag_agentic.models.api import (
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Tool,
)


class TokenCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()
        self.calibration = TokenCalibration(self.estimator)
        self.messages = [
            Message(role="system", content="agent instructions"),
            Message(role="user", content="summarize the contract"),
        ]
        self.tools = []
        self.rewrites = 0

    def send(self, prompt_tokens):
        return self.calibration.observe(
            messages=self.messages,
            sent_count=len(self.messages),
            tools=self.tools,
            prompt_tokens=prompt_tokens,
            context_rewrites=self.rewrites,
        )

    def append_result(self, content):
        appended = [
            Message(role="assistant", content="I will search."),
            Message(role="tool", name="search_knowledge", content=content),
        ]
        self.messages.extend(appended)
        return sum(self.calibration.raw_estimator.estimate_message(m) for m in appended)

    def test_scale_uses_prompt_growth_over_appended_messages_only(self):
        self.send(500)
        estimated = self.append_result("合同第十二条约定，乙方应在验收合格后三十日内支付剩余款项。" * 40)
        self.send(500 + estimated * 6 // 10)
        self.assertAlmostEqual(0.6, self.estimator.scale, places=2)
        self.assertEqual(1.0, self.calibration.raw_estimator.scale)

    def test_repeated_tool_schema_cost_cancels_out_of_prompt_delta(self):
        self.tools = [
            Tool(
                type="function",
                function=FunctionDef(
                    name=f"tool_{index}",
                    description="does something useful. " * 40,
                    parameters={"type": "object"},
                ),
            )
            for index in range(40)
        ]
        schema_cost = self.calibration.raw_estimator.estimate_tools(self.tools)
        base = self.calibration.raw_estimator.estimate_messages(self.messages)
        self.send(base + schema_cost // 2)
        estimated = self.append_result("the payment is due within thirty days. " * 80)
        self.send(base + schema_cost // 2 + estimated)
        self.assertAlmostEqual(1.0, self.estimator.scale, places=2)

    def test_rewrite_invalidates_one_sample_then_establishes_new_baseline(self):
        self.send(500)
        first = self.append_result("important text " * 300)
        self.rewrites += 1
        self.send(500 + first * 6 // 10)
        self.assertEqual(1.0, self.estimator.scale)

        second = self.append_result("another large result " * 300)
        self.send(500 + first * 6 // 10 + second * 6 // 10)
        self.assertAlmostEqual(0.6, self.estimator.scale, places=2)

    def test_implausible_ratios_and_small_samples_are_skipped(self):
        self.send(5_000)
        small = self.append_result("ok")
        self.send(5_000 + small // 2)
        self.assertEqual(1.0, self.estimator.scale)
        self.assertLess(
            self.calibration.estimated_tokens,
            MIN_CALIBRATION_TOKENS,
        )

    def test_implausible_sample_is_discarded(self):
        self.send(5_000)
        estimated = self.append_result("large text " * 400)
        self.send(5_000 + estimated // 10)
        self.assertEqual(1.0, self.estimator.scale)
        self.assertEqual(0.0, self.calibration.estimated_tokens)

    def test_ratio_bounds_are_deliberately_wider_than_scale_clamp(self):
        self.assertLess(MIN_PLAUSIBLE_TOKEN_RATIO, 0.5)
        self.assertGreater(MAX_PLAUSIBLE_TOKEN_RATIO, 1.5)

    def test_zero_prompt_usage_does_not_change_the_previous_baseline(self):
        self.send(500)
        previous = self.calibration.previous_prompt_tokens
        self.send(0)
        self.assertEqual(previous, self.calibration.previous_prompt_tokens)

    def test_zero_prompt_usage_does_not_change_scale(self):
        self.send(500)
        self.append_result("some long content " * 300)
        self.send(500 + 300)
        scale = self.estimator.scale
        self.send(0)
        self.assertEqual(scale, self.estimator.scale)

    def test_reset_clears_turn_samples_and_preserves_calibrated_scale(self):
        self.estimator.set_scale(0.7)
        self.send(500)
        self.append_result("tool output " * 400)
        self.send(900)
        calibrated_scale = self.estimator.scale

        self.calibration.reset()

        self.assertEqual(0.0, self.calibration.provider_tokens)
        self.assertEqual(0.0, self.calibration.estimated_tokens)
        self.assertEqual(0, self.calibration.previous_prompt_tokens)
        self.assertEqual(0, self.calibration.previous_sent_count)
        self.assertEqual(calibrated_scale, self.estimator.scale)

    def test_image_pricing_is_excluded_from_calibration(self):
        self.send(500)
        estimated = self.append_result("large text " * 400)
        self.messages.append(
            Message(
                role="user",
                multi_content=[
                    MessageContentPart(
                        type="image_url", image_url=ImageURL(url="https://x/image.png")
                    )
                ],
            )
        )
        self.send(500 + estimated * 6 // 10 + 800)
        self.assertEqual(1.0, self.estimator.scale)
        self.assertTrue(has_image_parts(self.messages))
        self.assertFalse(has_image_parts([Message(role="user", content="no image")]))

if __name__ == "__main__":
    unittest.main()
