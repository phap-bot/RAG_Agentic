import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.approval_gate import ApprovalGate
from rag_agentic.agent.prompt_broker import InvalidResponse, PromptBroker, ResolveRequest
from rag_agentic.agent.secure_form_gate import SecureFormGate, SecureFormRequest
from rag_agentic.application.repository.agent_prompt import SQLAgentPromptRepository, SQLAgentRunSuspensionRepository, metadata
from rag_agentic.models.agent_prompt import PROMPT_DONE, PROMPT_SUSPENDED
from rag_agentic.models.secure_form import SecureFormPromptRequest


class SecureFormGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'secure-form.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.prompt_store = SQLAgentPromptRepository(sessions)
        snapshots = SQLAgentRunSuspensionRepository(sessions)
        self.broker = PromptBroker(self.prompt_store, snapshots, poll_interval=0.005, lease_ttl=1, renew_interval=0.1)
        self.gate = SecureFormGate(self.broker, timeout=1, hot_wait=0.01)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def request(self, **changes):
        values = {
            "tenant_id": 7, "user_id": "web_user:u1", "session_id": "session-1",
            "assistant_message_id": "message-1", "request_id": "request-1", "tool_call_id": "call-1",
            "form": SecureFormPromptRequest("Log in", "github.com", kind="login"),
            "emit": lambda _event: None,
        }
        values.update(changes)
        return SecureFormRequest(**values)

    def test_live_submission_rejects_raw_values_and_uses_handle_only(self):
        events = []

        def emit(event):
            events.append(event)
            if event["type"] != "agent_prompt_required":
                return
            pending = event["data"]["pending_id"]
            self.assertEqual("secure_form", event["data"]["kind"])
            with self.assertRaises(ValueError):
                ApprovalGate(self.broker).resolve_response(ResolveRequest(
                    tenant_id=7, user_id="web_user:u1", session_id="session-1", kind="secure_form",
                    prompt_id=pending, response={"handle": "cred_1", "fields": ["password"]},
                ))
            with self.assertRaises(InvalidResponse):
                self.gate.resolve_secure_form(ResolveRequest(
                    tenant_id=7, user_id="web_user:u1", session_id="session-1",
                    prompt_id=pending, response={"handle": "cred_1", "fields": ["password"], "values": {"password": "secret"}},
                ))
            self.gate.resolve_secure_form(ResolveRequest(
                tenant_id=7, user_id="web_user:u1", session_id="session-1",
                prompt_id=pending, response={"handle": "cred_3", "fields": ["username", "password"], "username": "alice"},
            ))

        answer = self.gate.request_secure_form(self.request(emit=emit))
        self.assertTrue(answer.answered)
        self.assertEqual("cred_3", answer.response.handle)
        self.assertEqual("alice", answer.response.username)
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(answer.prompt_id).status)
        self.assertNotIn("secret", str(events))

    def test_declined_form_and_suspend_resume(self):
        declined = self.gate.request_secure_form(self.request(emit=lambda event: (
            self.gate.resolve_secure_form(ResolveRequest(
                tenant_id=7, user_id="web_user:u1", session_id="session-1",
                prompt_id=event["data"]["pending_id"], response={"declined": True},
            )) if event["type"] == "agent_prompt_required" else None
        )))
        self.assertFalse(declined.answered)
        self.assertIn("declined", declined.reason)

        pending = self.gate.request_secure_form(self.request(snapshot={"messages": []}, snapshot_version=1))
        self.assertIsNotNone(pending.suspended)
        self.assertEqual(PROMPT_SUSPENDED, self.prompt_store.get(pending.prompt_id).status)
        resolution = self.gate.resolve_secure_form(ResolveRequest(
            tenant_id=7, user_id="web_user:u1", session_id="session-1", prompt_id=pending.prompt_id,
            response={"handle": "cred_4", "fields": ["password"]},
        ))
        resumed = self.gate.resume_secure_form(resolution.prompt)
        self.assertTrue(resumed.answered)
        self.assertEqual("cred_4", resumed.response.handle)
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(pending.prompt_id).status)

    def test_form_validation_precedes_prompt_creation(self):
        with self.assertRaisesRegex(ValueError, "host name"):
            self.gate.request_secure_form(self.request(form=SecureFormPromptRequest("Login", "https://example.com")))
        self.assertEqual([], self.prompt_store.list_by_session("session-1", ["pending"]))


if __name__ == "__main__":
    unittest.main()
