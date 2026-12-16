import tempfile
import unittest
from pathlib import Path
from threading import Event

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.page_action_gate import PageActionGate, PageActionRequest
from rag_agentic.agent.prompt_broker import AlreadyResolved, InvalidResponse, PromptBroker, ResolveRequest
from rag_agentic.application.repository.agent_prompt import SQLAgentPromptRepository, SQLAgentRunSuspensionRepository, metadata
from rag_agentic.models.agent_prompt import PROMPT_DONE
from rag_agentic.models.page_action import PAGE_ACTION_READ, PageActionPromptRequest


class PageActionGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'page-action.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.prompt_store = SQLAgentPromptRepository(sessions)
        snapshots = SQLAgentRunSuspensionRepository(sessions)
        self.broker = PromptBroker(self.prompt_store, snapshots, poll_interval=0.005, lease_ttl=1, renew_interval=0.1)
        self.gate = PageActionGate(self.broker)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def request(self, **changes):
        values = {
            "tenant_id": 7, "user_id": "user-1", "session_id": "session-1",
            "assistant_message_id": "message-1", "request_id": "request-1", "tool_call_id": "call-1",
            "action": PageActionPromptRequest(PAGE_ACTION_READ), "emit": lambda _event: None,
        }
        values.update(changes)
        return PageActionRequest(**values)

    def test_page_response_is_validated_then_consumed_once(self):
        captured = []

        def emit(event):
            captured.append(event)
            if event["type"] == "agent_prompt_required":
                pending_id = event["data"]["pending_id"]
                self.assertEqual("page_action", event["data"]["kind"])
                self.assertEqual({"action": "read"}, event["data"]["request"])
                with self.assertRaises(InvalidResponse):
                    self.broker.resolve(ResolveRequest(
                        tenant_id=7, user_id="user-1", session_id="session-1", kind="page_action",
                        prompt_id=pending_id, response={"applied": [{"ref": "e1"}]},
                    ))
                self.broker.resolve(ResolveRequest(
                    tenant_id=7, user_id="user-1", session_id="session-1", kind="page_action",
                    prompt_id=pending_id, response={"location": "Docs", "snapshot": "heading"},
                ))
                with self.assertRaises(AlreadyResolved):
                    self.broker.resolve(ResolveRequest(
                        tenant_id=7, user_id="user-1", session_id="session-1", kind="page_action",
                        prompt_id=pending_id, response={"snapshot": "again"},
                    ))

        result = self.gate.request_page_action(self.request(emit=emit))
        self.assertTrue(result.answered)
        self.assertEqual("heading", result.response.snapshot)
        prompt_id = captured[0]["data"]["pending_id"]
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(prompt_id).status)

    def test_invalid_action_does_not_create_prompt(self):
        with self.assertRaisesRegex(ValueError, "unknown page action"):
            self.gate.request_page_action(self.request(action=PageActionPromptRequest("delete")))
        self.assertEqual([], self.prompt_store.list_by_session("session-1", ["pending"]))

    def test_missing_emitter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "event emitter"):
            self.gate.request_page_action(self.request(emit=None))

    def test_cancellation_closes_the_pending_page_action(self):
        canceled = Event()
        canceled.set()

        result = self.gate.request_page_action(self.request(cancellation_event=canceled))

        self.assertTrue(result.canceled)
        self.assertFalse(result.answered)


if __name__ == "__main__":
    unittest.main()
