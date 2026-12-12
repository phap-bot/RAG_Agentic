import json
import unittest
from datetime import datetime, timezone

from rag_agentic.models.agent import (
    AgentState,
    AgentStep,
    AgentToolCall,
    BackgroundInjection,
    HostApprovalSnapshot,
    ToolApprovalRecord,
    ToolCallTarget,
    ToolResult,
)
from rag_agentic.models.api import TokenUsage


class AgentContractTests(unittest.TestCase):
    def test_agent_step_preserves_go_wire_names_and_omitempty(self):
        step = AgentStep(
            iteration=2,
            thought="reasoning",
            timestamp=datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc),
            reasoning_content="private provider reasoning",
            reasoning_signature="sig",
            reasoning_metadata={"openai": {"encrypted": "payload"}},
            tool_calls=[AgentToolCall(id="c1", name="search", args={"q": "rag"})],
            background_injections=[BackgroundInjection(content="work ready", ack_ids=["ack-1"])],
            truncated=True,
        )
        wire = step.to_wire()
        self.assertEqual(
            "2026-12-13T09:30:00Z",
            wire["timestamp"],
        )
        self.assertEqual("reasoning", wire["thought"])
        self.assertEqual("private provider reasoning", wire["reasoning_content"])
        self.assertEqual({"ack_ids": ["ack-1"], "content": "work ready"}, wire["background_injections"][0])
        self.assertTrue(wire["truncated"])
        self.assertNotIn("progress", wire)
        self.assertNotIn("approvals", wire)
        self.assertEqual(wire, json.loads(json.dumps(wire)))

    def test_tool_call_and_result_omit_live_only_fields(self):
        result = ToolResult(
            success=False,
            output="denied",
            data={},
            error="permission denied",
            images=["data:image/png;base64,abc"],
            output_files=["file://temporary"],
            image_descriptions=["private runtime description"],
            image_detail="full",
            image_focus="chart",
            suspend={"pending_id": "p1"},
        )
        call = AgentToolCall(
            id="c2",
            name="browser",
            args={"url": "https://example.test"},
            result=result,
            duration=23,
            target=ToolCallTarget(
                name="proxy.browser",
                args={"url": "https://example.test"},
                service_name="Browser",
                tool_name="open",
            ),
            reflection="try a narrower query",
        )
        wire = call.to_wire()
        self.assertEqual({}, wire["result"]["data"])
        self.assertEqual("permission denied", wire["result"]["error"])
        self.assertEqual("proxy.browser", wire["target"]["name"])
        for transient in ("output_files", "image_descriptions", "image_detail", "image_focus", "suspend"):
            self.assertNotIn(transient, wire["result"])
        self.assertNotIn("provider_metadata", wire)

    def test_approval_wire_contract_preserves_required_false_values(self):
        approval = ToolApprovalRecord(
            pending_id="p1",
            tool_call_id="c1",
            host=HostApprovalSnapshot(reason="shell command", allow_session=False),
            resolved=True,
            approved=False,
        )
        wire = approval.to_wire()
        self.assertEqual("p1", wire["pending_id"])
        self.assertTrue(wire["resolved"])
        self.assertNotIn("approved", wire)
        self.assertEqual(
            {"reason": "shell command", "allow_session": False},
            wire["host"],
        )

    def test_step_observations_include_output_then_reflection_per_call(self):
        step = AgentStep(
            tool_calls=[
                AgentToolCall(result=ToolResult(output="result one"), reflection="recheck"),
                AgentToolCall(result=ToolResult(output=""), reflection=""),
                AgentToolCall(result=None, reflection="manual note"),
            ]
        )
        self.assertEqual(
            ["result one", "Reflection: recheck", "Reflection: manual note"],
            step.get_observations(),
        )

    def test_state_wire_excludes_pending_and_suspended_runtime_fields(self):
        step = AgentStep(iteration=1, thought="finished", truncated=True)
        state = AgentState(
            current_round=2,
            round_steps=[step],
            is_complete=True,
            final_answer="answer",
            knowledge_refs=[{"id": "chunk-1"}],
            turn_usage=TokenUsage(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                cache_reported=True,
                cache_status="hit",
                context_token_scale=1.2,
            ),
            pending_steer_messages=["runtime only"],
            pending_background=[BackgroundInjection(content="pending")],
            suspended={"pending_id": "p2"},
            suspended_step=step,
        )
        wire = state.to_wire()
        self.assertEqual(2, wire["current_round"])
        self.assertEqual("hit", wire["turn_usage"]["cache_status"])
        self.assertEqual(1.2, wire["turn_usage"]["context_token_scale"])
        for transient in (
            "pending_steer_messages", "pending_background", "suspended", "suspended_step"
        ):
            self.assertNotIn(transient, wire)

    def test_zero_state_keeps_non_omitempty_fields(self):
        state = AgentState()
        self.assertEqual(
            {
                "current_round": 0,
                "round_steps": [],
                "is_complete": False,
                "final_answer": "",
                "knowledge_refs": [],
                "turn_usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cache_reported": False,
                },
            },
            state.to_wire(),
        )

    def test_wire_state_round_trips_nested_steps_and_usage(self):
        original = AgentState(
            current_round=4,
            round_steps=[
                AgentStep(
                    iteration=3,
                    thought="looking up evidence",
                    timestamp=datetime(2026, 12, 13, 9, 30, 1, 123000, timezone.utc),
                    tool_calls=[
                        AgentToolCall(
                            id="call-7",
                            name="search",
                            args={"query": "python migration"},
                            result=ToolResult(success=True, output="found"),
                            reflection="evidence is relevant",
                        )
                    ],
                    approvals=[ToolApprovalRecord(pending_id="approval-7", approved=True)],
                    user_messages_before=["check source"],
                    truncated=True,
                )
            ],
            is_complete=True,
            final_answer="done",
            turn_usage=TokenUsage(
                prompt_tokens=31,
                completion_tokens=9,
                total_tokens=40,
                cached_tokens=5,
                cache_read_tokens=5,
                cache_reported=True,
                cache_status="hit",
                context_token_scale=1.15,
            ),
        )
        restored = AgentState.from_wire(json.loads(json.dumps(original.to_wire())))
        self.assertEqual(original.to_wire(), restored.to_wire())

    def test_from_wire_ignores_unrecognized_fields_and_runtime_only_values(self):
        restored = AgentState.from_wire(
            {
                "current_round": 1,
                "pending_steer_messages": ["should not restore as durable state"],
                "suspended": {"pending_id": "p1"},
                "round_steps": [
                    {
                        "iteration": 0,
                        "thought": "partial",
                        "timestamp": "2026-12-13T09:30:00Z",
                        "runtime_field": "ignore",
                        "tool_calls": [],
                    }
                ],
            }
        )
        self.assertEqual(1, restored.current_round)
        self.assertEqual([], restored.pending_steer_messages)
        self.assertIsNone(restored.suspended)
        self.assertEqual("2026-12-13T09:30:00Z", restored.to_wire()["round_steps"][0]["timestamp"])


if __name__ == "__main__":
    unittest.main()
