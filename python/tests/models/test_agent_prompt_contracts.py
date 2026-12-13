import json
import unittest
from datetime import datetime, timezone

from rag_agentic.models.agent_prompt import (
    PROMPT_HISTORY_STATUSES,
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    AgentPrompt,
    AgentPromptTransition,
    AgentRunSuspension,
    PendingPromptView,
    PromptSuspension,
)


class AgentPromptContractTests(unittest.TestCase):
    def test_agent_prompt_round_trip_preserves_wire_fields_and_timestamps(self):
        now = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)
        prompt = AgentPrompt(
            id="prompt-1",
            tenant_id=7,
            user_id="user:u1",
            session_id="session-1",
            assistant_message_id="message-1",
            request_id="request-1",
            kind="tool_approval",
            tool_call_id="call-1",
            suspendable=True,
            request={"tool": "write_file"},
            response={"approved": True},
            status=PROMPT_SUSPENDED,
            close_reason="",
            resolved_by="user:u1",
            resolved_at=now,
            owner_instance="worker-1",
            lease_until=now,
            expires_at=now,
            created_at=now,
            updated_at=now,
        )

        restored = AgentPrompt.from_wire(json.loads(json.dumps(prompt.to_wire())))

        self.assertEqual(prompt.to_wire(), restored.to_wire())
        self.assertTrue(restored.is_open())
        self.assertEqual("agent_prompts", AgentPrompt.table_name())

    def test_prompt_lifecycle_and_uuid_hook_match_go_behavior(self):
        prompt = AgentPrompt(status=PROMPT_PENDING)
        self.assertTrue(prompt.is_open())
        prompt.status = PROMPT_SUSPENDED
        self.assertTrue(prompt.is_open())
        prompt.status = "answered"
        self.assertFalse(prompt.is_open())
        prompt.assign_id()
        first_id = prompt.id
        prompt.assign_id()
        self.assertEqual(first_id, prompt.id)
        self.assertEqual(9, len(PROMPT_HISTORY_STATUSES))

    def test_prompt_timeline_and_suspension_omit_runtime_only_fields(self):
        created = datetime(2026, 12, 13, tzinfo=timezone.utc)
        prompt = AgentPrompt(
            id="p1",
            kind="ask_user",
            tool_call_id="call-1",
            status=PROMPT_PENDING,
            request={"question": "Continue?"},
            created_at=created,
        )
        view = prompt.timeline_view()
        self.assertIsInstance(view, PendingPromptView)
        self.assertEqual(prompt.id, view.id)
        self.assertEqual(prompt.request, view.request)
        self.assertEqual(prompt.status, view.status)

        suspension = PromptSuspension("p1", "ask_user", detached=True)
        self.assertEqual({"pending_id": "p1", "kind": "ask_user"}, suspension.to_wire())

    def test_run_suspension_wire_contract_and_transition_validation(self):
        now = datetime(2026, 12, 13, tzinfo=timezone.utc)
        suspension = AgentRunSuspension(
            assistant_message_id="message-1",
            tenant_id=7,
            session_id="session-1",
            prompt_id="prompt-1",
            snapshot_version=1,
            snapshot={"version": 1, "query": "Question"},
            created_at=now,
            updated_at=now,
        )
        restored = AgentRunSuspension.from_wire(suspension.to_wire())
        self.assertEqual(suspension.to_wire(), restored.to_wire())
        self.assertEqual("agent_run_suspensions", AgentRunSuspension.table_name())

        with self.assertRaisesRegex(ValueError, "requires from and to"):
            AgentPromptTransition().validate()
        AgentPromptTransition(from_statuses=[PROMPT_PENDING], to_status="answered").validate()

    def test_wire_decoder_rejects_wrong_json_field_types(self):
        for payload in (
            {"tenant_id": "7"},
            {"tenant_id": -1},
            {"suspendable": "false"},
            {"status": 3},
            {"created_at": 123},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                AgentPrompt.from_wire(payload)


if __name__ == "__main__":
    unittest.main()
