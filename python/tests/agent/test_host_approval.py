import tempfile
import unittest
from pathlib import Path
from threading import Event

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.approval_gate import ApprovalGate
from rag_agentic.agent.host_approval import (
    HOST_PREVIEW_LIMIT,
    HostApprovalContext,
    HostApprovalCoordinator,
    host_payload,
)
from rag_agentic.agent.hostreview import HostActionRequest, ScriptFact, TargetFact, Verdict
from rag_agentic.application.repository.agent_prompt import (
    SQLAgentPromptRepository,
    SQLAgentRunSuspensionRepository,
    metadata,
)
from rag_agentic.agent.prompt_broker import PromptBroker
from rag_agentic.models.agent_prompt import PROMPT_DONE, PROMPT_EXECUTING, PROMPT_EXPIRED


class FakeReviewer:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def review(self, turn, request, *, cancellation_event=None):
        self.calls.append((turn, request, cancellation_event))
        return self.verdict


class HostApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'agent.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.prompt_store = SQLAgentPromptRepository(self.sessions)
        self.suspension_store = SQLAgentRunSuspensionRepository(self.sessions)
        self.broker = PromptBroker(
            self.prompt_store,
            self.suspension_store,
            poll_interval=0.005,
            lease_ttl=1,
            renew_interval=0.1,
        )
        self.user_gate = ApprovalGate(self.broker, timeout=0.2, hot_wait=0.01)
        self.context = HostApprovalContext(
            tenant_id=7,
            user_id="user-1",
            session_id="session-1",
            assistant_message_id="message-1",
            request_id="request-1",
            tool_call_id="call-1",
            emit=lambda _event: None,
        )

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_host_payload_masks_secrets_bounds_utf8_and_shows_executable_stdin(self):
        request = HostActionRequest(
            tool="shell_exec",
            command="bash",
            stdin="rm file",
            stdin_is_program=True,
            env={"BASH_ENV": "./startup", "API_TOKEN": "sensitive"},
            skill_name="cleanup",
            cwd="/workspace",
            allow_session=True,
            session_rules=["delete in /tmp"],
            file_path="/workspace/out.txt",
            write_mode="edit",
            write_bytes=99,
            write_content="new content",
            edit_diff="- old\n+ new",
            scripts=[ScriptFact(path="/workspace/run.py", content="print(1)")],
            targets=[TargetFact(path="/tmp/a", type="file")],
        )

        payload = host_payload(request, "user").to_wire()

        self.assertEqual("bash\nrm file", payload["command"])
        self.assertNotIn("stdin", payload)
        self.assertEqual("***", payload["env"]["API_TOKEN"])
        self.assertEqual("./startup", payload["env"]["BASH_ENV"])
        self.assertTrue(payload["allow_session"])
        self.assertEqual(["delete in /tmp"], payload["session_rules"])
        self.assertEqual("- old\n+ new", payload["write_preview"])
        self.assertEqual(len("new content"), payload["write_bytes"])
        self.assertEqual([{"path": "/workspace/run.py", "content": "print(1)"}], payload["scripts"])
        self.assertNotIn("targets", payload)

        oversized = host_payload(HostActionRequest(write_content="你" * HOST_PREVIEW_LIMIT), "user")
        self.assertLessEqual(len(oversized.write_preview.encode("utf-8")), HOST_PREVIEW_LIMIT)
        oversized.write_preview.encode("utf-8").decode("utf-8")

    def test_ask_mode_emits_host_card_and_clamps_session_scope(self):
        events = []

        def emit(event):
            events.append(event)
            if event["type"] == "tool_approval_required":
                self.user_gate.resolve_for_resume(
                    tenant_id=7,
                    user_id="user-1",
                    session_id="session-1",
                    pending_id=event["data"]["pending_id"],
                    approved=True,
                    scope="session",
                    access="read",
                )

        self.context.emit = emit
        coordinator = HostApprovalCoordinator(self.user_gate, None)
        decision = coordinator.approve(
            self.context,
            HostActionRequest(
                session_id="session-1", tool="shell_exec", command="rm /tmp/a",
                reason="delete", grant_path="/tmp", grant_access="write", allow_session=False,
                targets_complete=True,
            ),
            mode="ask",
        )

        self.assertTrue(decision.approved)
        self.assertFalse(decision.session)
        self.assertEqual("read", decision.access)
        self.assertEqual(["tool_approval_required", "tool_approval_resolved"], [item["type"] for item in events])
        required = events[0]["data"]
        self.assertEqual("host_command", required["kind"])
        self.assertEqual("shell_exec", required["registered_tool_name"])
        self.assertEqual("user", required["host"]["reviewer"])
        self.assertEqual(required["pending_id"], decision.pending_id)
        self.assertEqual(PROMPT_EXECUTING, self.prompt_store.get(decision.pending_id).status)
        self.user_gate.mark_executed(decision.pending_id)
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(decision.pending_id).status)

    def test_ask_mode_can_remember_only_when_action_allows_it(self):
        events = []

        def emit(event):
            events.append(event)
            if event["type"] == "tool_approval_required":
                self.user_gate.resolve_for_resume(
                    tenant_id=7,
                    user_id="user-1",
                    pending_id=event["data"]["pending_id"],
                    approved=True,
                    scope="session",
                )

        self.context.emit = emit
        decision = HostApprovalCoordinator(self.user_gate, None).approve(
            self.context,
            HostActionRequest(allow_session=True),
            mode="ask",
        )
        self.assertTrue(decision.approved)
        self.assertTrue(decision.session)

    def test_ask_mode_timeout_denies_and_records_resolution(self):
        events = []
        self.context.emit = events.append
        decision = HostApprovalCoordinator(self.user_gate, None).approve(
            self.context, HostActionRequest(), mode="ask",
        )
        self.assertFalse(decision.approved)
        self.assertTrue(decision.timed_out)
        self.assertEqual(PROMPT_EXPIRED, self.prompt_store.get(events[0]["data"]["pending_id"]).status)
        self.assertEqual("tool_approval_resolved", events[-1]["type"])

    def test_ask_mode_observes_cancellation_and_refuses(self):
        events = []
        cancellation = Event()
        cancellation.set()
        self.context.emit = events.append
        decision = HostApprovalCoordinator(self.user_gate, None).approve(
            self.context,
            HostActionRequest(),
            mode="ask",
            cancellation_event=cancellation,
        )
        self.assertFalse(decision.approved)
        self.assertTrue(decision.canceled)
        self.assertEqual("tool_approval_resolved", events[-1]["type"])

    def test_deferred_ask_returns_the_durable_run_suspension(self):
        events = []
        self.context.emit = events.append
        self.context.run_mode = "deferred"
        self.context.snapshot = {"version": 1, "query": "delete one file"}
        self.context.snapshot_version = 1

        decision = HostApprovalCoordinator(self.user_gate, None).approve(
            self.context, HostActionRequest(), mode="ask",
        )

        self.assertFalse(decision.approved)
        self.assertIsNotNone(decision.suspension)
        self.assertEqual(decision.pending_id, "")
        self.assertTrue(events[0]["data"]["suspendable"])
        self.assertEqual("host_command", events[0]["data"]["kind"])

    def test_auto_mode_emits_audit_pair_and_never_remembers_session_approval(self):
        events = []
        self.context.emit = events.append
        reviewer = FakeReviewer(Verdict(True, "requested action", "low"))
        request = HostActionRequest(session_id="session-1", tool="shell_exec", allow_session=True)
        cancellation = Event()

        decision = HostApprovalCoordinator(None, reviewer).approve(
            self.context, request, mode="auto", cancellation_event=cancellation,
        )

        self.assertTrue(decision.approved)
        self.assertFalse(decision.session)
        self.assertEqual("low", decision.risk_level)
        self.assertEqual(["tool_approval_required", "tool_approval_resolved"], [item["type"] for item in events])
        self.assertEqual("model", events[0]["data"]["host"]["reviewer"])
        self.assertFalse(events[0]["data"]["host"]["allow_session"])
        self.assertEqual("low", events[-1]["data"]["risk_level"])
        turn, called_request, _ = reviewer.calls[0]
        self.assertEqual(("session-1", "request-1"), (turn.session_id, turn.request_id))
        self.assertIs(called_request, request)
        self.assertIs(reviewer.calls[0][2], cancellation)

    def test_auto_mode_is_fail_closed_without_reviewer(self):
        events = []
        self.context.emit = events.append
        decision = HostApprovalCoordinator(None, None).approve(
            self.context, HostActionRequest(), mode="auto",
        )
        self.assertFalse(decision.approved)
        self.assertIn("unavailable", decision.reason)
        self.assertEqual([], events)


if __name__ == "__main__":
    unittest.main()
