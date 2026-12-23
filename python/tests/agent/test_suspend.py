import json
import unittest

from rag_agentic.agent.suspend import (
    PendingCall,
    PendingRound,
    RunSnapshot,
    decode_run_snapshot,
    encode_run_snapshot,
)
from rag_agentic.models.agent import AgentStep, AgentToolCall, ToolResult


class RunSnapshotTests(unittest.TestCase):
    def test_snapshot_encoding_strips_json_nul_without_changing_escaped_literal(self):
        snapshot = RunSnapshot(
            query="before\x00after",
            user_messages={"literal": r"\u0000"},
        )

        encoded = encode_run_snapshot(snapshot)
        decoded = decode_run_snapshot(encoded)

        self.assertIn(b'"query":"beforeafter"', encoded)
        self.assertEqual("beforeafter", decoded.query)
        self.assertEqual(r"\u0000", decoded.user_messages["literal"])

    def test_snapshot_wire_round_trip_keeps_resume_data(self):
        snapshot = RunSnapshot(
            query="What happened?",
            image_urls=["https://example.test/image.png"],
            user_messages={"steer-1": "Use the latest source"},
            completed_steps=[AgentStep(iteration=0, thought="searching")],
            current_round=1,
            pending_round=PendingRound(
                step=AgentStep(iteration=1, thought="Need approval"),
                calls=[PendingCall("call-1", "approve", '{"path":"a"}', provider_metadata={"x": 1})],
                blocked_index=0,
            ),
        )

        decoded = decode_run_snapshot(json.dumps(snapshot.to_wire()))

        self.assertEqual(snapshot.version, decoded.version)
        self.assertEqual(snapshot.query, decoded.query)
        self.assertEqual(snapshot.user_messages, decoded.user_messages)
        self.assertEqual(snapshot.pending_round.calls[0].provider_metadata, decoded.pending_round.calls[0].provider_metadata)
        self.assertEqual("Need approval", decoded.pending_round.step.thought)

    def test_decode_rejects_malformed_json_and_unsupported_versions(self):
        with self.assertRaisesRegex(ValueError, "decode run snapshot"):
            decode_run_snapshot("{")
        with self.assertRaisesRegex(ValueError, "unsupported run snapshot version 2"):
            decode_run_snapshot('{"version":2}')

    def test_display_steps_adds_only_nonempty_pending_step(self):
        complete = AgentStep(iteration=0, thought="done")
        pending = AgentStep(iteration=1, user_messages_before=["steer-1"])
        snapshot = RunSnapshot(completed_steps=[complete], pending_round=PendingRound(step=pending))

        self.assertEqual([complete, pending], snapshot.display_steps())
        self.assertEqual([complete], RunSnapshot(completed_steps=[complete]).display_steps())

    def test_closed_steps_records_unfinished_calls_as_failed(self):
        completed_call = AgentToolCall(
            id="done", name="read", args={"path": "a"}, result=ToolResult(success=True)
        )
        snapshot = RunSnapshot(
            completed_steps=[AgentStep(iteration=0, thought="previous")],
            pending_round=PendingRound(
                step=AgentStep(iteration=1, thought="interrupted", tool_calls=[completed_call]),
                calls=[
                    PendingCall("done", "read", '{"path":"a"}'),
                    PendingCall("blocked", "approve", '{"path":"b"}'),
                    PendingCall("bad-json", "edit", "not json"),
                ],
                blocked_index=1,
            ),
        )

        closed = snapshot.closed_steps("run canceled")

        self.assertEqual(2, len(closed))
        self.assertEqual([completed_call.id, "blocked", "bad-json"], [call.id for call in closed[-1].tool_calls])
        self.assertTrue(closed[-1].tool_calls[0].result.success)
        self.assertEqual("run canceled", closed[-1].tool_calls[1].result.error)
        self.assertEqual({"path": "b"}, closed[-1].tool_calls[1].args)
        self.assertEqual({"_raw": "not json"}, closed[-1].tool_calls[2].args)
        self.assertEqual(1, len(snapshot.pending_round.step.tool_calls))


if __name__ == "__main__":
    unittest.main()
