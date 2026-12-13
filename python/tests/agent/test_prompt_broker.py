import threading
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.prompt_broker import (
    AlreadyResolved,
    InvalidResponse,
    PromptBroker,
    PromptDelegation,
    PromptNotFound,
    PromptSpec,
    ResolveRequest,
    SuspendSpec,
    TenantMismatch,
    UserMismatch,
    prompt_delegation,
)
from rag_agentic.application.repository.agent_prompt import (
    SQLAgentPromptRepository,
    SQLAgentRunSuspensionRepository,
    metadata,
)
from rag_agentic.models.agent_prompt import (
    PROMPT_ANSWERED,
    PROMPT_DONE,
    PROMPT_EXPIRED,
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    AgentPrompt,
    AgentPromptTransition,
    AgentRunSuspension,
)
from rag_agentic.agent.prompt_broker import PromptRunHooks


class PromptBrokerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(
            f"sqlite:///{Path(self.temp_dir.name) / 'prompts.db'}",
            connect_args={"check_same_thread": False},
        )
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.store = SQLAgentPromptRepository(self.sessions)
        self.snapshots = SQLAgentRunSuspensionRepository(self.sessions)
        self.broker = PromptBroker(
            self.store, self.snapshots, poll_interval=0.005,
            lease_ttl=0.1, renew_interval=0.02, suspend_expiry=60,
        )
        self.broker.register_kind("approve", self.validate_approval)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    @staticmethod
    def validate_approval(request, response):
        if not isinstance(response, dict) or type(response.get("approved")) is not bool:
            raise ValueError("approved must be a boolean")

    def prompt(self, **changes):
        values = {
            "tenant_id": 7, "user_id": "user-1", "session_id": "session-1",
            "assistant_message_id": "message-1", "kind": "approve",
            "request": {"tool": "shell"},
        }
        values.update(changes)
        return AgentPrompt(**values)

    def request(self, prompt, response=None, **changes):
        return ResolveRequest(
            tenant_id=changes.pop("tenant_id", 7), user_id=changes.pop("user_id", "user-1"),
            prompt_id=prompt.id, response={"approved": True} if response is None else response,
            **changes,
        )

    def test_answer_wakes_waiter_and_consume_claims_side_effect_once(self):
        observed = {}
        prompt = self.prompt()

        def emit(raised):
            resolution = self.broker.resolve(self.request(raised))
            observed["resolved"] = resolution.prompt.status

        result = self.broker.await_prompt(PromptSpec(prompt, timeout=1, emit=emit))
        self.assertEqual(PROMPT_ANSWERED, observed["resolved"])
        self.assertTrue(result.answered)
        self.assertEqual({"approved": True}, result.prompt.response)
        self.assertTrue(self.broker.consume(prompt.id, PROMPT_DONE, result.prompt.owner_instance))
        self.assertFalse(self.broker.consume(prompt.id, PROMPT_DONE, result.prompt.owner_instance))

    def test_resolve_checks_scope_identity_and_kind_validator(self):
        prompt = self.prompt(status=PROMPT_PENDING)
        self.store.create(prompt)
        with self.assertRaises(PromptNotFound):
            self.broker.resolve(self.request(prompt, session_id="other"))
        with self.assertRaises(TenantMismatch):
            self.broker.resolve(self.request(prompt, tenant_id=8))
        with self.assertRaises(UserMismatch):
            self.broker.resolve(self.request(prompt, user_id="user-2"))
        with self.assertRaises(InvalidResponse):
            self.broker.resolve(self.request(prompt, response={"approved": "yes"}))
        prompt.status = PROMPT_ANSWERED
        self.store.transition(prompt.id, AgentPromptTransition(
            from_statuses=[PROMPT_PENDING], to_status=PROMPT_ANSWERED,
        ))
        with self.assertRaises(AlreadyResolved):
            self.broker.resolve(self.request(prompt))

    def test_resolve_suspended_prompt_transfers_lease_for_resume(self):
        prompt = self.prompt(status=PROMPT_SUSPENDED, suspendable=True)
        self.store.create(prompt)
        self.snapshots.save(AgentRunSuspension(
            assistant_message_id=prompt.assistant_message_id, tenant_id=prompt.tenant_id,
            session_id=prompt.session_id, prompt_id=prompt.id,
            snapshot_version=1, snapshot={"version": 1},
        ))
        resolution = self.broker.resolve(self.request(prompt))
        self.assertTrue(resolution.resume)
        self.assertTrue(resolution.owner_gone)
        self.assertEqual(PROMPT_ANSWERED, resolution.prompt.status)
        self.assertTrue(resolution.prompt.owner_instance)

    def test_timeout_suspends_and_keeps_snapshot(self):
        prompt = self.prompt()
        result = self.broker.await_prompt(PromptSpec(
            prompt, timeout=0.01,
            suspend=SuspendSpec(snapshot={"version": 1, "query": "q"}, snapshot_version=1),
        ))
        self.assertTrue(result.suspended)
        self.assertEqual(PROMPT_SUSPENDED, self.store.get(prompt.id).status)
        self.assertIsNotNone(self.snapshots.get(prompt.assistant_message_id))

    def test_suspendable_timeout_keeps_saved_snapshot(self):
        prompt = self.prompt()
        result = self.broker.await_prompt(PromptSpec(
            prompt, timeout=0.01, timeout_reason="expired",
            suspend=SuspendSpec(snapshot={"version": 1}, snapshot_version=1),
        ))
        self.assertTrue(result.suspended)
        self.assertEqual(PROMPT_SUSPENDED, self.store.get(prompt.id).status)
        self.assertIsNotNone(self.snapshots.get(prompt.assistant_message_id))

    def test_plain_timeout_expires_prompt(self):
        prompt = self.prompt()
        result = self.broker.await_prompt(PromptSpec(prompt, timeout=0.01, timeout_reason="expired"))
        self.assertTrue(result.timed_out)
        self.assertEqual(PROMPT_EXPIRED, self.store.get(prompt.id).status)

    def test_canceled_suspendable_prompt_drops_snapshot(self):
        canceled = threading.Event()
        canceled.set()
        prompt = self.prompt()
        result = self.broker.await_prompt(PromptSpec(
            prompt, timeout=1,
            suspend=SuspendSpec(snapshot={"version": 1}, snapshot_version=1),
        ), canceled=canceled)
        self.assertTrue(result.canceled)
        self.assertIsNone(self.snapshots.get(prompt.assistant_message_id))

    def test_request_cancellation_closes_waiting_prompt(self):
        canceled = threading.Event()
        prompt = self.prompt()
        thread = threading.Thread(target=lambda: self.broker.await_prompt(
            PromptSpec(prompt, timeout=5), canceled=canceled,
        ))
        thread.start()
        try:
            for _ in range(100):
                row = self.store.get(prompt.id)
                if row is not None and row.status == PROMPT_PENDING:
                    break
                threading.Event().wait(0.005)
            canceled.set()
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            self.assertEqual("canceled", self.store.get(prompt.id).status)
        finally:
            canceled.set()
            thread.join(timeout=1)

    def test_mark_executed_completes_only_executing_prompt(self):
        prompt = self.prompt(status=PROMPT_ANSWERED, owner_instance="worker")
        self.store.create(prompt)
        self.assertTrue(self.broker.consume(prompt.id, "executing", "worker"))
        self.broker.mark_executed(prompt.id)
        self.assertEqual(PROMPT_DONE, self.store.get(prompt.id).status)

    def test_consume_confirms_commit_after_ambiguous_storage_error(self):
        prompt = self.prompt(status=PROMPT_ANSWERED, owner_instance="worker")
        self.store.create(prompt)

        class CommitThenRaise:
            failed = False

            def transition(inner_self, prompt_id, transition):
                changed = self.store.transition(prompt_id, transition)
                if transition.to_status == PROMPT_DONE and not inner_self.failed:
                    inner_self.failed = True
                    raise OSError("connection lost after commit")
                return changed

            def get(inner_self, prompt_id):
                return self.store.get(prompt_id)

        original = self.broker.store
        self.broker.store = CommitThenRaise()
        try:
            self.assertTrue(self.broker.consume(prompt.id, PROMPT_DONE, "worker"))
        finally:
            self.broker.store = original
        self.assertEqual(PROMPT_DONE, self.store.get(prompt.id).status)

    def test_delegated_wait_requires_snapshot_and_registers_before_prompt(self):
        with prompt_delegation(PromptDelegation()):
            with self.assertRaisesRegex(ValueError, "durable snapshot"):
                self.broker.await_prompt(PromptSpec(self.prompt(), timeout=5))

        order = []
        prompt = self.prompt()
        with prompt_delegation(PromptDelegation(
            register=lambda row: order.append(("register", row.id, self.store.get(row.id))),
        )):
            result = self.broker.await_prompt(PromptSpec(
                prompt, timeout=5,
                suspend=SuspendSpec(snapshot={"version": 1}, snapshot_version=1),
            ))
        self.assertTrue(result.suspended)
        self.assertEqual([("register", prompt.id, None)], order)
        self.assertEqual(PROMPT_SUSPENDED, self.store.get(prompt.id).status)

    def test_delegation_fence_rejects_stale_worker_before_persist(self):
        def reject_stale_worker():
            raise RuntimeError("worker lease lost")

        with prompt_delegation(PromptDelegation(check=reject_stale_worker)):
            with self.assertRaisesRegex(RuntimeError, "lease lost"):
                self.broker.await_prompt(PromptSpec(self.prompt(), timeout=1))
        self.assertEqual([], self.store.list_by_session("session-1", [PROMPT_PENDING]))

    def test_reaper_suspends_orphaned_waiter_and_runs_hook(self):
        from datetime import datetime, timedelta, timezone

        prompt = self.prompt(
            status=PROMPT_PENDING, suspendable=True, owner_instance="dead-worker",
            lease_until=datetime.now(timezone.utc) - timedelta(seconds=10),
        )
        self.store.create(prompt)
        self.snapshots.save(AgentRunSuspension(
            assistant_message_id=prompt.assistant_message_id,
            tenant_id=prompt.tenant_id, session_id=prompt.session_id,
            prompt_id=prompt.id, snapshot_version=1, snapshot={"version": 1},
        ))
        observed = []
        n = self.broker.reap(hooks=PromptRunHooks(suspended=lambda row, state: observed.append(state.prompt_id)))
        self.assertEqual(1, n)
        self.assertEqual([prompt.id], observed)
        self.assertEqual(PROMPT_SUSPENDED, self.store.get(prompt.id).status)
        self.assertEqual("", self.store.get(prompt.id).owner_instance)

    def test_reaper_expires_saved_run_and_cleans_snapshot(self):
        from datetime import datetime, timedelta, timezone

        prompt = self.prompt(
            status=PROMPT_SUSPENDED, suspendable=True,
            expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        )
        self.store.create(prompt)
        state = AgentRunSuspension(
            assistant_message_id=prompt.assistant_message_id,
            tenant_id=prompt.tenant_id, session_id=prompt.session_id,
            prompt_id=prompt.id, snapshot_version=1, snapshot={"version": 1},
        )
        self.snapshots.save(state)
        closed = []
        n = self.broker.reap(hooks=PromptRunHooks(closed=lambda row, _state, reason: closed.append(reason)))
        self.assertEqual(1, n)
        self.assertEqual(PROMPT_EXPIRED, self.store.get(prompt.id).status)
        self.assertEqual(1, len(closed))
        self.assertIsNone(self.snapshots.get(prompt.assistant_message_id))


if __name__ == "__main__":
    unittest.main()
