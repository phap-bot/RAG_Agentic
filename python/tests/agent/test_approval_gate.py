import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.approval_gate import (
    DEFERRED_APPROVAL_REASON,
    UNATTENDED_APPROVAL_REASON,
    ApprovalGate,
    OAuthApprovalRequest,
    PendingApprovalRequest,
)
from rag_agentic.application.repository.agent_prompt import (
    SQLAgentGrantRepository,
    SQLAgentPromptRepository,
    SQLAgentRunSuspensionRepository,
    metadata,
)
from rag_agentic.agent.prompt_broker import AlreadyResolved, InvalidResponse, PromptBroker, ResolveRequest
from rag_agentic.models.agent_prompt import AgentPrompt, PROMPT_DONE, PROMPT_EXECUTING, PROMPT_PENDING, PROMPT_SUSPENDED
from rag_agentic.models.agent_grant import (
    GRANT_SCOPE_AUTOMATION,
    GRANT_SCOPE_SESSION,
    AgentGrant,
    GrantScope,
    grant_scopes,
)


class ApprovalGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'agent.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.prompt_store = SQLAgentPromptRepository(self.sessions)
        self.snapshot_store = SQLAgentRunSuspensionRepository(self.sessions)
        self.broker = PromptBroker(
            self.prompt_store, self.snapshot_store,
            poll_interval=0.005, lease_ttl=1, renew_interval=0.1,
        )
        self.gate = ApprovalGate(self.broker, timeout=1, hot_wait=0.01)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def request(self, **changes):
        values = {
            "tenant_id": 7,
            "user_id": "user-1",
            "session_id": "session-1",
            "assistant_message_id": "message-1",
            "request_id": "request-1",
            "tool_call_id": "call-1",
            "emit": lambda _event: None,
            "service_id": "service-1",
            "service_name": "Files",
            "mcp_tool_name": "write_file",
            "registered_tool_name": "mcp_files_write_file",
            "description": "Write a file",
            "args": {"path": "/tmp/a", "content": "original"},
            "grant": "files.write",
            "grant_scope": "folder /tmp",
            "grant_risk": "write",
            "grant_label": "folder /tmp",
        }
        values.update(changes)
        return PendingApprovalRequest(**values)

    def test_approval_emits_wire_events_claims_execution_and_marks_done(self):
        events = []
        request = self.request(emit=lambda event: events.append(event))

        def answer(event):
            events.append(event)
            if event["type"] == "tool_approval_required":
                self.gate.resolve_for_resume(
                    tenant_id=7, user_id="user-1", session_id="session-1",
                    pending_id=event["data"]["pending_id"], approved=True,
                    modified_args={"path": "/tmp/b"}, allow_in_session=True,
                )

        request.emit = answer
        decision = self.gate.request_and_wait(request)
        self.assertTrue(decision.approved)
        self.assertTrue(decision.allow_in_session)
        self.assertEqual({"path": "/tmp/b"}, decision.modified_args)
        self.assertEqual(["tool_approval_required", "tool_approval_resolved"], [event["type"] for event in events])
        self.assertEqual({"approved": True, "modified_args": {"path": "/tmp/b"}, "allow_in_session": True},
                         self.prompt_store.get(decision.pending_id).response)
        self.assertEqual(PROMPT_EXECUTING, self.prompt_store.get(decision.pending_id).status)
        self.gate.mark_executed(decision.pending_id)
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(decision.pending_id).status)

    def test_cancel_and_run_mode_policy_refuse_before_emitting(self):
        emit_calls = []
        self.assertEqual(
            UNATTENDED_APPROVAL_REASON,
            self.gate.request_and_wait(self.request(run_mode="unattended", emit=lambda event: emit_calls.append(event))).reason,
        )
        self.assertEqual(
            DEFERRED_APPROVAL_REASON,
            self.gate.request_and_wait(self.request(run_mode="deferred", snapshot=None)).reason,
        )
        self.assertEqual([], emit_calls)

    def test_deferred_prompt_suspends_immediately_with_saved_snapshot(self):
        events = []
        decision = self.gate.request_and_wait(self.request(
            run_mode="deferred", snapshot={"version": 1, "query": "q"},
            snapshot_version=1, emit=lambda event: events.append(event),
        ))
        self.assertIsNotNone(decision.suspended)
        row = self.prompt_store.get(decision.pending_id)
        self.assertEqual(PROMPT_SUSPENDED, row.status)
        self.assertTrue(events[0]["data"]["suspendable"])
        self.assertEqual({"version": 1, "query": "q"}, self.snapshot_store.get("message-1").snapshot)

    def test_invalid_decision_is_rejected_before_prompt_transition(self):
        prompt = AgentPrompt(
            tenant_id=7, user_id="user-1", session_id="session-1",
            assistant_message_id="message-1", kind="tool_approval",
            status=PROMPT_PENDING, request={"grant": "files.write", "grant_scope": "/tmp"},
        )
        self.prompt_store.create(prompt)
        with self.assertRaises(InvalidResponse):
            self.broker.resolve(ResolveRequest(
                tenant_id=7, user_id="user-1", prompt_id=prompt.id,
                response={"approved": False, "modified_args": {"path": "/tmp/file"}},
            ))
        self.assertEqual(PROMPT_PENDING, self.prompt_store.get(prompt.id).status)

    def test_scope_mismatch_and_double_resolution_fail(self):
        request = self.request()
        raised = []

        def answer(event):
            if event["type"] == "tool_approval_required":
                pending_id = event["data"]["pending_id"]
                with self.assertRaises(InvalidResponse):
                    self.broker.resolve(ResolveRequest(
                        tenant_id=7, user_id="user-1", prompt_id=pending_id,
                        response={"approved": False, "modified_args": {"path": "/tmp/file"}},
                    ))
                resolution = self.gate.resolve_for_resume(
                    tenant_id=7, user_id="user-1", pending_id=pending_id,
                    approved=False, reason="denied",
                )
                with self.assertRaises(AlreadyResolved):
                    self.gate.resolve_for_resume(
                        tenant_id=7, user_id="user-1", pending_id=pending_id, approved=True,
                    )
                raised.append(resolution.prompt.id)

        request.emit = answer
        decision = self.gate.request_and_wait(request)
        self.assertFalse(decision.approved)
        self.assertEqual([decision.pending_id], raised)

    def test_oauth_requires_trusted_resolution_and_claims_prompt_once(self):
        events = []
        request = OAuthApprovalRequest(
            tenant_id=7, user_id="user-1", session_id="session-1",
            assistant_message_id="message-1", request_id="request-1",
            tool_call_id="call-oauth", service_id="service-1",
            service_name="Files", mcp_tool_name="write_file",
            emit=lambda event: events.append(event),
        )

        def emit(event):
            events.append(event)
            if event["type"] == "mcp_oauth_required":
                with self.assertRaises(ValueError):
                    self.gate.resolve_response(ResolveRequest(
                        tenant_id=7, user_id="user-1", prompt_id=event["data"]["pending_id"],
                        kind="mcp_oauth", response={"authorized": True},
                    ))
                self.gate.resolve_for_resume(
                    tenant_id=7, user_id="user-1", session_id="session-1",
                    pending_id=event["data"]["pending_id"], kind="mcp_oauth", approved=True,
                )

        request.emit = emit
        decision = self.gate.request_oauth_and_wait(request)
        self.assertTrue(decision.approved)
        self.assertEqual(["mcp_oauth_required", "mcp_oauth_resolved"], [event["type"] for event in events])
        self.assertEqual(PROMPT_DONE, self.prompt_store.get(decision.pending_id).status)

    def test_approved_session_grant_skips_later_prompt_and_records_use(self):
        grants = SQLAgentGrantRepository(self.sessions)
        gate = ApprovalGate(self.broker, grant_store=grants, timeout=1, hot_wait=0.01)
        request = self.request()

        def emit(event):
            if event["type"] == "tool_approval_required":
                gate.resolve_for_resume(
                    tenant_id=7, user_id="user-1", session_id="session-1",
                    pending_id=event["data"]["pending_id"], approved=True,
                    allow_in_session=True,
                )

        request.emit = emit
        approved = gate.request_and_wait(request)
        self.assertTrue(approved.approved)
        scope = GrantScope(GRANT_SCOPE_SESSION, "session-1")
        saved = grants.find_grant(7, "user-1", scope, "files.write")
        self.assertIsNotNone(saved)
        self.assertEqual("write", saved.risk)
        self.assertEqual(approved.pending_id, saved.prompt_id)
        later_request = self.request(emit=lambda _event: self.fail("remembered grant must skip the prompt"))
        later = gate.request_and_wait(later_request)
        self.assertTrue(later.approved)
        self.assertTrue(later.granted)
        self.assertIsNotNone(grants.find_grant(7, "user-1", scope, "files.write").last_used_at)

    def test_expired_grant_is_reported_on_next_approval_prompt(self):
        grants = SQLAgentGrantRepository(self.sessions)
        now = datetime.now(timezone.utc)
        scope = GrantScope(GRANT_SCOPE_SESSION, "session-1")
        grants.save_grant(AgentGrant(
            tenant_id=7, user_id="user-1", scope=scope.scope, scope_id=scope.scope_id,
            grant_key="files.write", label="folder /tmp", expires_at=now - timedelta(seconds=1),
        ))
        gate = ApprovalGate(self.broker, grant_store=grants, timeout=1, hot_wait=0.01)
        observed_lapses = []

        def emit(event):
            if event["type"] == "tool_approval_required":
                observed_lapses.append(event["data"]["grant_lapsed"])
                gate.resolve_for_resume(
                    tenant_id=7, user_id="user-1", pending_id=event["data"]["pending_id"],
                    approved=False, reason="declined",
                )

        decision = gate.request_and_wait(self.request(emit=emit))
        self.assertFalse(decision.approved)
        self.assertEqual(["expired"], observed_lapses)

    def test_standing_automation_grant_can_cover_destructive_call_for_same_binding(self):
        grants = SQLAgentGrantRepository(self.sessions)
        run_scope = GrantScope(GRANT_SCOPE_SESSION, "session-1")
        standing_scope = GrantScope(GRANT_SCOPE_AUTOMATION, "automation-1", "binding-a")
        grants.save_grant(AgentGrant(
            tenant_id=7, user_id="user-1", scope=standing_scope.scope,
            scope_id=standing_scope.scope_id, grant_key="files.delete",
            risk="destructive", binding_hash="binding-a",
        ))
        gate = ApprovalGate(self.broker, grant_store=grants, timeout=1, hot_wait=0.01)
        request = self.request(
            grant="files.delete", grant_risk="destructive",
            emit=lambda _event: self.fail("standing grant should cover this call"),
        )
        with grant_scopes(run_scope, standing_scope):
            decision = gate.request_and_wait(request)
        self.assertTrue(decision.approved)
        self.assertTrue(decision.granted)


if __name__ == "__main__":
    unittest.main()
