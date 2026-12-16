import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationTaskRuntime, CollaborationWork
from rag_agentic.application.repository.agent_collaboration import (
    CollaborationClosed,
    CollaborationConflict,
    SQLAgentCollaborationStore,
)
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.agent_collaboration import (
    CollaborationEvent,
    CollaborationPromptState,
    CollaborationScope,
)


class CollaborationTaskRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'tasks.db'}", connect_args={"timeout": 5})
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.store = SQLAgentCollaborationStore(sessions)
        self.runtime = CollaborationTaskRuntime(self.store)
        self.scope = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="group-1")
        self.store.ensure(self.scope)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_concurrent_spawn_is_idempotent_and_scope_is_preserved(self):
        def spawn():
            return self.runtime.spawn(self.scope, "same-call", "research", "agent", '{"x":1}', "question")

        with ThreadPoolExecutor(max_workers=12) as pool:
            ids = list(pool.map(lambda _: spawn(), range(12)))
        self.assertEqual(1, len(set(ids)))
        group = self.store.read(self.scope)
        self.assertEqual(1, len(group.members))
        self.assertEqual(ids[0], group.members[0].id)
        self.assertEqual("queued", group.members[0].runs[0].state)

    def test_child_prompt_registration_is_fenced_to_active_run(self):
        self.runtime.spawn(self.scope, "spawn", "research", "agent", "{}", "Find sources")
        now = self.runtime._clock()

        def claim(group):
            run = group.members[0].runs[-1]
            run.state = "running"
            run.owner = "worker-owner"
            run.lease = now + timedelta(minutes=1)

        self.store.change(self.scope, claim)
        group = self.store.read(self.scope)
        member = group.members[0]
        work = CollaborationWork(self.scope, member, member.runs[-1])
        prompt = CollaborationPromptState(
            id="prompt-1", kind="tool_approval", status="pending", tool_call_id="tool-call",
        )

        self.runtime.await_prompt(work, prompt)

        saved = self.store.read(self.scope).members[0].runs[-1]
        self.assertEqual("prompt-1", saved.prompt_id)
        self.assertEqual(prompt, saved.prompt)

        stale = replace(work, run=replace(work.run, owner="other-worker"))
        with self.assertRaises(CollaborationConflict):
            self.runtime.await_prompt(stale, CollaborationPromptState(id="prompt-2"))

    def test_prompt_reconciliation_transitions_waiting_runs_once(self):
        for status, expected in (
            ("pending", "waiting"),
            ("suspended", "waiting"),
            ("answered", "queued"),
            ("expired", "interrupted"),
            ("executing", "needs_attention"),
        ):
            with self.subTest(status=status):
                self.runtime.spawn(self.scope, f"spawn-{status}", f"worker_{status}", "agent", "{}", "task")
                now = self.runtime._clock()

                def prepare(group):
                    run = group.members[-1].runs[-1]
                    run.state = "waiting"
                    run.owner = ""
                    run.prompt_id = f"prompt-{status}"
                    run.prompt = CollaborationPromptState(id=run.prompt_id, kind="tool_approval", status="pending")
                    run.lease = now - timedelta(seconds=1)

                self.store.change(self.scope, prepare)
                group = self.store.read(self.scope)
                member = group.members[-1]
                work = CollaborationWork(self.scope, member, member.runs[-1])
                prompt = CollaborationPromptState(
                    id=work.run.prompt_id, kind="tool_approval", status=status, decision="approved",
                )

                self.runtime.reconcile_prompt(work, prompt)
                event_count = len(self.store.read(self.scope).events or [])
                self.runtime.reconcile_prompt(work, prompt)
                current_group = self.store.read(self.scope)
                current = current_group.members[-1].runs[-1]
                self.assertEqual(expected, current.state)
                self.assertEqual(event_count, len(current_group.events or []))

    def test_parent_acquisition_continues_only_completed_children_in_a_fresh_group(self):
        parent = self.runtime.acquire_parent(self.scope)
        member_id = self.runtime.spawn(
            self.scope, "spawn", "novelist", "agent", "{}", "outline", parent_owner=parent.owner,
        )
        group = self.store.read(self.scope)
        previous_run = group.members[0].runs[-1]
        original_session = group.members[0].session_id

        def complete(group):
            member = group.members[0]
            member.runs[-1].state = "succeeded"
            member.runs[-1].result.answer = "choose A or B"
            member.mail = [CollaborationEvent(99, "root", previous_run.id, "followup", "stale guidance")]
            group.requests["old-request"] = previous_run.id
            group.publish_run(member, member.runs[-1])

        self.store.change(self.scope, complete, parent_owner=parent.owner)
        group = self.store.read(self.scope)
        self.assertTrue(self.runtime.finish(self.scope, group.next_sequence, parent_owner=parent.owner))

        next_scope = replace(self.scope, id="next-human-message")
        next_parent = self.runtime.acquire_parent(next_scope)
        self.assertEqual(next_scope, next_parent.scope)
        self.assertFalse(next_parent.recovered)
        continued = self.store.read(next_scope)
        self.assertEqual("next-human-message", continued.parent_message_id)
        self.assertEqual([], continued.events or [])
        self.assertEqual({}, continued.requests)
        self.assertEqual(1, len(continued.members))
        child = continued.members[0]
        self.assertTrue(child.inherited)
        self.assertEqual(original_session, child.session_id)
        self.assertEqual([], child.mail)
        self.assertTrue(child.runs[0].inherited)
        self.assertEqual([], continued.status_view().tasks)

        next_run = self.runtime.send(
            next_scope, "continue", member_id, "write chapter one", previous_run.id, True,
            parent_owner=next_parent.owner,
        )
        self.assertNotEqual(previous_run.id, next_run)
        self.assertEqual(2, len(self.store.read(next_scope).members[0].runs))

    def test_parent_acquisition_respects_latest_cancelled_group_barrier(self):
        self.runtime.spawn(self.scope, "spawn", "old_child", "agent", "{}", "q")
        self.store.change(self.scope, lambda group: (
            setattr(group, "status", "completed"),
            setattr(group.members[0].runs[0], "state", "succeeded"),
        ))
        cancelled_scope = replace(self.scope, id="cancelled-later")
        self.store.ensure(cancelled_scope)
        self.runtime.cancel(cancelled_scope)

        next_scope = replace(self.scope, id="new-turn")
        self.runtime.acquire_parent(next_scope)
        self.assertEqual([], self.store.read(next_scope).members or [])

    def test_parent_acquisition_recovers_a_reserved_successor_after_crash(self):
        self.runtime.spawn(self.scope, "spawn", "writer", "agent", "{}", "outline")
        self.store.change(self.scope, lambda group: (
            setattr(group, "status", "completed"),
            setattr(group, "successor_id", "successor-reserved-before-crash"),
            setattr(group.members[0].runs[0], "state", "succeeded"),
        ))

        requested = replace(self.scope, id="new-message-after-crash")
        binding = self.runtime.acquire_parent(requested)
        self.assertEqual("successor-reserved-before-crash", binding.scope.id)
        group = self.store.read(binding.scope)
        self.assertEqual("new-message-after-crash", group.parent_message_id)
        self.assertEqual(1, len(group.members))
        self.assertTrue(group.members[0].inherited)

    def test_parent_acquisition_takes_over_existing_active_group_after_lease_expiry(self):
        first = self.runtime.claim_parent(self.scope)
        self.store.change(self.scope, lambda group: setattr(
            group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc),
        ))
        requested = replace(self.scope, id="new-user-message")
        recovered = self.runtime.acquire_parent(requested)
        self.assertEqual(self.scope, recovered.scope)
        self.assertTrue(recovered.recovered)
        self.assertEqual("new-user-message", self.store.read(self.scope).parent_message_id)
        with self.assertRaises(CollaborationConflict):
            first.check()

    def test_concurrent_parent_acquisition_reserves_one_successor(self):
        self.runtime.spawn(self.scope, "spawn", "writer", "agent", "{}", "outline")
        self.store.change(self.scope, lambda group: (
            setattr(group, "status", "completed"),
            setattr(group.members[0].runs[0], "state", "succeeded"),
        ))

        def acquire(index):
            scope = replace(self.scope, id=f"human-{index}")
            try:
                return self.runtime.acquire_parent(scope)
            except ValueError:  # a competing parent already owns the unique successor
                return None

        with ThreadPoolExecutor(max_workers=12) as pool:
            winners = [binding for binding in pool.map(acquire, range(12)) if binding is not None]
        self.assertEqual(1, len(winners))
        predecessor = self.store.read(self.scope)
        self.assertEqual(winners[0].scope.id, predecessor.successor_id)
        active = [scope for scope in self.store.pending() if self.store.read(scope).status == "active"]
        self.assertEqual(1, len(active))

    def test_concurrent_first_parent_acquisition_attaches_to_the_unique_active_group(self):
        base_scope = replace(self.scope, session_id="first-turn-session", id="unused")

        def acquire(index):
            try:
                return self.runtime.acquire_parent(replace(base_scope, id=f"message-{index}"))
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=12) as pool:
            winners = [binding for binding in pool.map(acquire, range(12)) if binding is not None]
        self.assertEqual(1, len(winners))
        active = self.store.active_for_parent(base_scope)
        self.assertIsNotNone(active)
        self.assertEqual(winners[0].scope, active)

    def test_spawn_validation_limits_and_turn_member_cap(self):
        with self.assertRaisesRegex(ValueError, "invalid task name"):
            self.runtime.spawn(self.scope, "bad", "Upper", "agent", "{}", "q")
        with self.assertRaisesRegex(ValueError, "maximum 16000 bytes"):
            self.runtime.spawn(self.scope, "large", "large", "agent", "{}", "😀" * 4001)

        for index in range(16):
            self.runtime.spawn(self.scope, f"spawn-{index}", f"task_{index}", "agent", "{}", "q")
        with self.assertRaisesRegex(ValueError, "maximum 16 child agents"):
            self.runtime.spawn(self.scope, "spawn-16", "task_16", "agent", "{}", "q")

    def test_send_guidance_then_followup_and_idempotent_retries(self):
        member_id = self.runtime.spawn(self.scope, "spawn", "research", "agent", "{}", "initial")
        current_id = self.store.read(self.scope).members[0].runs[0].id

        message_id = self.runtime.send(self.scope, "guide", member_id, "consider recent sources")
        self.assertEqual(current_id, message_id)
        again = self.runtime.send(self.scope, "guide", member_id, "consider recent sources")
        self.assertEqual(message_id, again)
        group = self.store.read(self.scope)
        self.assertEqual("message", group.members[0].mail[0].kind)
        self.assertEqual(1, group.members[0].mail[0].sequence)

        self.store.change(self.scope, lambda updated: setattr(updated.members[0].runs[0], "state", "succeeded"))
        next_run = self.runtime.send(self.scope, "continue", "/root/research", "write a summary", current_id, True)
        self.assertNotEqual(current_id, next_run)
        self.assertEqual(next_run, self.runtime.send(
            self.scope, "continue", member_id, "write a summary", current_id, True,
        ))
        group = self.store.read(self.scope)
        self.assertEqual(2, len(group.members[0].runs))
        self.assertEqual("queued", group.members[0].runs[-1].state)

    def test_stale_expected_run_rejected_and_needs_attention_not_replayed(self):
        member_id = self.runtime.spawn(self.scope, "spawn", "research", "agent", "{}", "initial")
        with self.assertRaises(CollaborationConflict):
            self.runtime.send(self.scope, "msg", member_id, "new info", "old-run", True)
        self.store.change(self.scope, lambda group: setattr(group.members[0].runs[0], "state", "needs_attention"))
        with self.assertRaisesRegex(ValueError, "outcome is uncertain"):
            self.runtime.send(self.scope, "continue", member_id, "retry", followup=True)

    def test_interrupt_and_cancel_publish_terminal_events_and_ignore_stale_stop(self):
        member_id = self.runtime.spawn(self.scope, "spawn", "research", "agent", "{}", "initial")
        run_id = self.store.read(self.scope).members[0].runs[0].id
        with self.assertRaises(CollaborationConflict):
            self.runtime.interrupt(self.scope, member_id, "stale-run")
        self.runtime.interrupt(self.scope, member_id, run_id)
        group = self.store.read(self.scope)
        self.assertEqual("interrupted", group.members[0].runs[0].state)
        self.assertTrue(group.members[0].runs[0].cancel_requested)
        self.assertEqual("interrupted", group.events[0].kind)

        self.runtime.cancel(self.scope, message_id="old-turn")
        self.assertEqual("active", self.store.read(self.scope).status)
        other = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-2", id="group-2")
        self.store.ensure(other)
        self.runtime.spawn(other, "spawn", "child", "agent", "{}", "q")
        self.runtime.cancel(other)
        canceled = self.store.read(other)
        self.assertEqual("cancelled", canceled.status)
        self.assertEqual("cancelled", canceled.members[0].runs[0].state)
        self.assertEqual("cancelled", canceled.events[0].kind)
        with self.assertRaises(CollaborationClosed):
            self.runtime.spawn(other, "after-stop", "later", "agent", "{}", "q")


if __name__ == "__main__":
    unittest.main()
