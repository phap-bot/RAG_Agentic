import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.ask_user_gate import AskUserGate, AskUserRequest
from rag_agentic.agent.prompt_broker import (
    AlreadyResolved,
    InvalidResponse,
    PromptBroker,
    ResolveRequest,
)
from rag_agentic.application.repository.agent_prompt import (
    SQLAgentPromptRepository,
    SQLAgentRunSuspensionRepository,
    metadata,
)
from rag_agentic.models.agent_prompt import PROMPT_DONE, PROMPT_SUSPENDED
from rag_agentic.models.ask_user import AskUserField, AskUserPromptRequest


class AskUserGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'ask-user.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.prompt_store = SQLAgentPromptRepository(sessions)
        self.snapshot_store = SQLAgentRunSuspensionRepository(sessions)
        self.broker = PromptBroker(
            self.prompt_store, self.snapshot_store,
            poll_interval=0.005, lease_ttl=1, renew_interval=0.1,
        )
        self.gate = AskUserGate(self.broker, timeout=1, hot_wait=0.01)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def request(self, **changes):
        values = {
            "tenant_id": 7, "user_id": "user-1", "session_id": "session-1",
            "assistant_message_id": "message-1", "request_id": "request-1",
            "tool_call_id": "call-1",
            "question": AskUserPromptRequest("Which environment?", options=["dev", "prod"]),
            "emit": lambda _event: None,
        }
        values.update(changes)
        return AskUserRequest(**values)

    def test_live_question_rejects_invalid_response_then_claims_valid_answer(self):
        events = []

        def emit(event):
            events.append(event)
            if event["type"] == "agent_prompt_required":
                pending_id = event["data"]["pending_id"]
                self.assertEqual({"question": "Which environment?", "options": ["dev", "prod"]}, event["data"]["request"])
                with self.assertRaises(InvalidResponse):
                    self.broker.resolve(ResolveRequest(
                        tenant_id=7, user_id="user-1", prompt_id=pending_id,
                        response={"selected": ["staging"]}, kind="ask_user", session_id="session-1",
                    ))
                self.broker.resolve(ResolveRequest(
                    tenant_id=7, user_id="user-1", prompt_id=pending_id,
                    response={"selected": ["prod"]}, kind="ask_user", session_id="session-1",
                ))
                with self.assertRaises(AlreadyResolved):
                    self.broker.resolve(ResolveRequest(
                        tenant_id=7, user_id="user-1", prompt_id=pending_id,
                        response={"selected": ["dev"]}, kind="ask_user", session_id="session-1",
                    ))

        answer = self.gate.ask_user(self.request(emit=emit))
        self.assertTrue(answer.answered)
        self.assertEqual(["prod"], answer.response.selected)
        self.assertEqual(["agent_prompt_required", "agent_prompt_resolved"], [item["type"] for item in events])
        self.assertTrue(events[1]["data"]["answered"])
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(answer.prompt_id).status)

    def test_declined_answer_carries_no_content_and_returns_reason(self):
        def emit(event):
            if event["type"] == "agent_prompt_required":
                self.broker.resolve(ResolveRequest(
                    tenant_id=7, user_id="user-1", session_id="session-1",
                    prompt_id=event["data"]["pending_id"], kind="ask_user",
                    response={"declined": True},
                ))

        answer = self.gate.ask_user(self.request(emit=emit))
        self.assertFalse(answer.answered)
        self.assertIn("declined", answer.reason)

    def test_suspend_resolve_and_resume_restores_answer(self):
        events = []
        request = self.request(
            question=AskUserPromptRequest(
                "Fill in details", fields=[AskUserField("env", "select", options=["dev", "prod"], required=True)],
            ),
            snapshot={"version": 1, "query": "do task"}, snapshot_version=1,
            emit=lambda event: events.append(event),
        )
        waiting = self.gate.ask_user(request)
        self.assertIsNotNone(waiting.suspended)
        self.assertEqual(PROMPT_SUSPENDED, self.prompt_store.get(waiting.prompt_id).status)
        resolution = self.broker.resolve(ResolveRequest(
            tenant_id=7, user_id="user-1", session_id="session-1", kind="ask_user",
            prompt_id=waiting.prompt_id, response={"values": {"env": "dev"}},
        ))
        self.assertTrue(resolution.resume)
        answer = self.gate.resume_answer(resolution.prompt, lambda event: events.append(event))
        self.assertTrue(answer.answered)
        self.assertEqual({"env": "dev"}, answer.response.values)
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(waiting.prompt_id).status)

    def test_invalid_question_is_rejected_before_persist(self):
        with self.assertRaisesRegex(ValueError, "question is required"):
            self.gate.ask_user(self.request(question=AskUserPromptRequest("  ")))
        self.assertEqual([], self.prompt_store.list_by_session("session-1", ["pending"]))


if __name__ == "__main__":
    unittest.main()
