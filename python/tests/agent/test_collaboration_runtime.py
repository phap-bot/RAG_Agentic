import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationTaskRuntime
from rag_agentic.application.repository.agent_collaboration import (
    CollaborationClosed,
    CollaborationConflict,
    SQLAgentCollaborationStore,
)
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.agent_collaboration import CollaborationScope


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
