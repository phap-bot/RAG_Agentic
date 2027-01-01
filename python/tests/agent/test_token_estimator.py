import math
import unittest

from rag_agentic.agent.token import (
    ESTIMATED_IMAGE_TOKENS,
    MAX_SCALE,
    MIN_SCALE,
    Estimator,
)
from rag_agentic.models.api import (
    FunctionCall,
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Tool,
    ToolCall,
)


class TokenEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.estimator = Estimator()

    def test_cl100k_counts_strings_and_message_framing(self):
        self.assertEqual(0, self.estimator.estimate_string(""))
        self.assertEqual(2, self.estimator.estimate_string("hello world"))
        message = Message(role="assistant", content="hello")
        self.assertGreater(self.estimator.estimate_message(message), 1)
        messages = [message, Message(role="user", content="question")]
        self.assertEqual(
            sum(self.estimator.estimate_message(item) for item in messages) + 3,
            self.estimator.estimate_messages(messages),
        )

    def test_malformed_surrogate_text_uses_byte_count_fallback(self):
        self.assertEqual(1, self.estimator.estimate_string("\ud800"))

    def test_reasoning_content_and_protocol_tagged_artifacts_are_counted(self):
        plain = Message(role="assistant", content="short answer")
        reasoning = Message(
            role="assistant",
            content="short answer",
            reasoning_content="step " * 300,
            reasoning_signature="anthropic-messages:" + "sig " * 100,
            reasoning_metadata={"openai_responses_reasoning": ["opaque " * 400]},
        )
        delta = self.estimator.estimate_message(
            reasoning
        ) - self.estimator.estimate_message(plain)
        expected = self.estimator.estimate_string(
            reasoning.reasoning_content
        ) + self.estimator.estimate_reasoning_artifacts(reasoning)
        self.assertEqual(expected, delta)
        self.assertGreater(delta, 500)

    def test_anthropic_canonical_blocks_override_duplicated_display_fields(self):
        canonical = Message(
            role="assistant",
            reasoning_metadata={
                "anthropic_thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "x " * 600,
                        "signature": "sig " * 300,
                    },
                    {"type": "redacted_thinking", "data": "opaque-block"},
                ]
            },
        )
        duplicated = Message(
            role="assistant",
            reasoning_content="x " * 600,
            reasoning_signature="anthropic-messages:" + "sig " * 300,
            reasoning_metadata={
                **canonical.reasoning_metadata,
                "anthropic_redacted_thinking": ["opaque-block"],
            },
        )
        self.assertEqual(
            self.estimator.estimate_message(canonical),
            self.estimator.estimate_message(duplicated),
        )
        self.assertGreater(
            self.estimator.estimate_reasoning_artifacts(canonical),
            self.estimator.estimate_string("anthropic_thinking_blocks"),
        )

    def test_malformed_anthropic_blocks_fall_back_to_display_fields(self):
        plain = Message(
            role="assistant",
            reasoning_metadata={"anthropic_thinking_blocks": {"invalid": True}},
        )
        legacy = Message(
            role="assistant",
            reasoning_content="legacy reasoning " * 100,
            reasoning_signature="anthropic-messages:signature",
            reasoning_metadata=plain.reasoning_metadata,
        )
        self.assertEqual(
            self.estimator.estimate_string(legacy.reasoning_content)
            + self.estimator.estimate_string("signature"),
            self.estimator.estimate_message(legacy)
            - self.estimator.estimate_message(plain),
        )

    def test_tool_call_metadata_and_tool_schema_cost_are_counted(self):
        call = ToolCall(
            id="call-1",
            type="function",
            function=FunctionCall(name="search", arguments='{"q":"x"}'),
            provider_metadata={"thought_signature": "opaque " * 400},
        )
        message = Message(role="assistant", tool_calls=[call])
        self.assertGreater(self.estimator.estimate_message(message), 400)
        tool = Tool(
            type="function",
            function=FunctionDef(
                name="search",
                description="query",
                parameters={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            ),
        )
        self.assertGreater(self.estimator.estimate_tools([tool]), 8)
        self.assertEqual(0, self.estimator.estimate_tools([]))

    def test_reasoning_signature_protocol_tag_is_not_counted(self):
        payload = "c2ln" * 50
        tagged = Message(
            role="assistant", reasoning_signature="anthropic-messages:" + payload
        )
        untagged = Message(role="assistant", reasoning_signature=payload)

        self.assertEqual(
            self.estimator.estimate_reasoning_artifacts(untagged),
            self.estimator.estimate_reasoning_artifacts(tagged),
        )
        self.assertEqual(
            0,
            self.estimator.estimate_reasoning_artifacts(
                Message(role="user", content="question")
            ),
        )

    def test_tool_call_provider_metadata_is_counted_for_each_parallel_call(self):
        metadata = {"thought_signature": '"' + "CtoB" * 200 + '"'}
        call = ToolCall(
            id="call-1",
            type="function",
            function=FunctionCall(name="search", arguments="{}"),
            provider_metadata=metadata,
        )
        one = Message(role="assistant", tool_calls=[call])
        two = Message(role="assistant", tool_calls=[call, call])
        baseline = Message(role="assistant")

        single_cost = self.estimator.estimate_message(
            one
        ) - self.estimator.estimate_message(baseline)
        double_cost = self.estimator.estimate_message(
            two
        ) - self.estimator.estimate_message(baseline)

        self.assertGreater(single_cost, 300)
        self.assertGreaterEqual(double_cost, single_cost * 2 - 4)

    def test_image_estimate_uses_fixed_cost_without_double_counting(self):
        legacy = Message(role="user", content="what?", images=["https://x/image.png"])
        multi = Message(
            role="user",
            multi_content=[
                MessageContentPart(type="text", text="what?"),
                MessageContentPart(
                    type="image_url",
                    image_url=ImageURL(url="data:image/png;base64,AAAA"),
                ),
            ],
        )
        both = Message(
            role="user",
            content="what?",
            images=legacy.images,
            multi_content=multi.multi_content,
        )
        self.assertEqual(
            self.estimator.estimate_message(legacy)
            - self.estimator.estimate_message(Message(role="user", content="what?")),
            ESTIMATED_IMAGE_TOKENS,
        )
        self.assertEqual(
            self.estimator.estimate_message(multi)
            + self.estimator.estimate_string("what?"),
            self.estimator.estimate_message(both),
        )

    def test_scale_applies_to_text_only_and_is_clamped(self):
        raw = self.estimator.estimate_string("hello world")
        self.estimator.set_scale(0.6)
        self.assertEqual(0.6, self.estimator.scale)
        self.assertEqual(raw, self.estimator.unscaled().estimate_string("hello world"))
        self.assertEqual(
            math.floor(raw * 0.6 + 0.5),
            self.estimator.estimate_string("hello world"),
        )
        self.estimator.set_scale(0.1)
        self.assertEqual(MIN_SCALE, self.estimator.scale)
        self.estimator.set_scale(10)
        self.assertEqual(MAX_SCALE, self.estimator.scale)
        self.estimator.set_scale(math.nan)
        self.assertEqual(1.0, self.estimator.scale)

    def test_scale_rounds_half_up_like_go_math_round(self):
        self.estimator.set_scale(0.5)
        # "hello" is one cl100k token; Go math.Round(0.5) yields one.
        self.assertEqual(1, self.estimator.estimate_string("hello"))


if __name__ == "__main__":
    unittest.main()
