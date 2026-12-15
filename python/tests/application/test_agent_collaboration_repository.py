import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.agent_collaboration import (
    CollaborationConflict,
    CollaborationHistoryLimit,
    CollaborationStoreError,
    CollaborationScopeError,
    SQLAgentCollaborationStore,
)
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.agent_collaboration import (
    CollaborationEvent,
    CollaborationMember,
    CollaborationRun,
    CollaborationScope,
)


class AgentCollaborationRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'collaboration.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.now = datetime(2026, 12, 15, tzinfo=timezone.utc)
        self.store = SQLAgentCollaborationStore(self.sessions, clock=lambda: self.now)
        self.scope = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="group-1")
        self.store.ensure(self.scope)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_ensure_read_scope_fence_and_noop_change(self):
        group = self.store.read(self.scope)
        self.assertEqual(1, group.revision)
        self.assertEqual("active", group.status)
        with self.assertRaises(CollaborationScopeError):
            self.store.read(CollaborationScope(tenant_id=8, user_id="user-1", session_id="session-1", id="group-1"))

        self.store.change(self.scope, lambda _group: None)
        self.assertEqual(1, self.store.read(self.scope).revision)

    def test_change_commits_before_status_callback_and_uses_owner_lease_fence(self):
        observed = []

        def on_status(group):
            persisted = self.store.read(self.scope)
            observed.append((group.revision, persisted.revision, persisted.status_view().to_wire()))

        store = SQLAgentCollaborationStore(self.sessions, clock=lambda: self.now, on_status=on_status)

        def add_child(group):
            group.members = [CollaborationMember(
                id="member-1", name="research", agent_id="agent-1", session_id="child-session",
                runs=[CollaborationRun(id="run-1", state="queued", query="search")],
            )]

        store.change(self.scope, add_child)
        self.assertEqual(1, len(observed))
        self.assertEqual((2, 2), observed[0][:2])
        self.assertEqual("queued", observed[0][2]["tasks"][0]["status"])

        def grant_parent(group):
            group.parent_owner = "owner-1"
            group.parent_lease = self.now + timedelta(minutes=1)

        store.change(self.scope, grant_parent)
        with self.assertRaises(CollaborationConflict):
            store.change(self.scope, lambda group: setattr(group, "root_query", "stale"), parent_owner="owner-2")

    def test_pending_includes_active_and_cancelling_only(self):
        other = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-2", id="group-2")
        self.store.ensure(other)
        self.store.change(other, lambda group: setattr(group, "status", "cancelling"))
        found = self.store.pending()
        self.assertEqual(["group-1", "group-2"], [scope.id for scope in found])
        self.store.change(self.scope, lambda group: setattr(group, "status", "completed"))
        self.assertEqual(["group-2"], [scope.id for scope in self.store.pending()])

    def test_database_allows_only_one_active_group_per_owner_session(self):
        duplicate = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="group-duplicate")
        with self.assertRaises(CollaborationStoreError):
            self.store.ensure(duplicate)

    def test_oversize_active_change_closes_and_compacts_before_rejecting(self):
        store = SQLAgentCollaborationStore(self.sessions, clock=lambda: self.now, max_aggregate_bytes=3000)

        def add_large_event(group):
            group.events = [CollaborationEvent(sequence=1, from_name="child", kind="message", content="x" * 4000)]
            group.next_sequence = 1

        with self.assertRaises(CollaborationHistoryLimit):
            store.change(self.scope, add_large_event)
        closed = store.read(self.scope)
        self.assertEqual("cancelled", closed.status)
        self.assertIsNone(closed.events)  # the oversized mutation is discarded before forced close

    def test_terminal_aggregate_is_compacted_to_fit_history_limit(self):
        self.store.change(self.scope, lambda group: (
            setattr(group, "status", "completed"),
            setattr(group, "events", [CollaborationEvent(sequence=1, from_name="child", kind="message", content="x" * 5000)]),
        ))
        store = SQLAgentCollaborationStore(self.sessions, clock=lambda: self.now, max_aggregate_bytes=3000)
        store.change(self.scope, lambda _group: None)
        compacted = store.read(self.scope)
        self.assertEqual("completed", compacted.status)
        self.assertLessEqual(len(compacted.events[0].content), 2100)


if __name__ == "__main__":
    unittest.main()
