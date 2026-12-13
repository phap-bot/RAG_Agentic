import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.agent_prompt import SQLAgentGrantRepository, metadata
from rag_agentic.models.agent_grant import AgentGrant, GrantScope, GRANT_SCOPE_SESSION


class AgentGrantRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'grants.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        self.now = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)
        sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.repository = SQLAgentGrantRepository(sessions, clock=lambda: self.now)
        self.scope = GrantScope(GRANT_SCOPE_SESSION, "root")

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def grant(self, **changes):
        values = {
            "tenant_id": 7, "user_id": "u1", "scope": self.scope.scope,
            "scope_id": self.scope.scope_id, "grant_key": "mcp:svc/write#abc",
            "label": "first", "binding_hash": "binding",
        }
        values.update(changes)
        return AgentGrant(**values)

    def test_save_find_upsert_revive_and_scope_deletion(self):
        self.repository.save_grant(self.grant())
        first = self.repository.find_grant(7, "u1", self.scope, "mcp:svc/write#abc")
        self.assertTrue(first.id)
        self.assertEqual(self.now, first.created_at)
        self.assertIsNone(self.repository.find_grant(8, "u1", self.scope, "mcp:svc/write#abc"))
        self.assertTrue(self.repository.revoke_grant(7, "u1", first.id, self.now))
        self.assertEqual([], self.repository.list_grants(7, "u1", self.scope.scope, self.scope.scope_id))

        later = self.now + timedelta(hours=1)
        self.repository._clock = lambda: later
        self.repository.save_grant(self.grant(label="again", expires_at=later + timedelta(days=1)))
        restored = self.repository.find_grant(7, "u1", self.scope, "mcp:svc/write#abc")
        self.assertEqual(first.id, restored.id)
        self.assertEqual("again", restored.label)
        self.assertIsNone(restored.revoked_at)
        self.assertIsNone(restored.last_used_at)
        self.assertEqual(later, restored.updated_at)

        self.repository.delete_scopes(7, GRANT_SCOPE_SESSION, ["root"])
        self.assertIsNone(self.repository.find_grant(7, "u1", self.scope, "mcp:svc/write#abc"))

    def test_lookup_touch_listing_and_owner_scoped_revoke(self):
        self.repository.save_grant(self.grant())
        first = self.repository.find_grant(7, "u1", self.scope, "mcp:svc/write#abc")
        used = self.now + timedelta(minutes=5)
        self.repository.touch_grant(first.id, used)
        listed = self.repository.list_grants(7, "u1", self.scope.scope, self.scope.scope_id)
        self.assertEqual(used, listed[0].last_used_at)
        self.assertFalse(self.repository.revoke_grant(7, "other-user", first.id, used))
        self.assertTrue(self.repository.revoke_grant(7, "u1", first.id, used))
        self.assertFalse(self.repository.revoke_grant(7, "u1", first.id, used))

    def test_missing_identity_is_rejected_and_empty_scope_deletion_is_a_noop(self):
        with self.assertRaisesRegex(ValueError, "identity is required"):
            self.repository.save_grant(AgentGrant())
        self.repository.delete_scopes(7, GRANT_SCOPE_SESSION, [])


if __name__ == "__main__":
    unittest.main()
