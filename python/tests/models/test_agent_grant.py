import unittest
from datetime import datetime, timedelta, timezone

from rag_agentic.models.agent_grant import (
    GRANT_LAPSE_CHANGED,
    GRANT_LAPSE_EXPIRED,
    GRANT_LAPSE_IDLE,
    GRANT_LAPSE_REVOKED,
    GRANT_SCOPE_AUTOMATION,
    GRANT_SCOPE_SESSION,
    AgentGrant,
    AutomationBinding,
    GrantScope,
    current_grant_scope,
    current_standing_grant_scope,
    grant_scopes,
)


class AgentGrantModelTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)

    def test_lapse_reasons_preserve_expiry_binding_idle_and_revocation_order(self):
        self.assertEqual("", AgentGrant(scope=GRANT_SCOPE_SESSION).lapse_at(self.now, ""))
        expired = AgentGrant(expires_at=self.now)
        self.assertEqual(GRANT_LAPSE_EXPIRED, expired.lapse_at(self.now, ""))
        changed = AgentGrant(binding_hash="before", expires_at=self.now + timedelta(hours=1))
        self.assertEqual(GRANT_LAPSE_CHANGED, changed.lapse_at(self.now, "after"))
        idle = AgentGrant(
            scope=GRANT_SCOPE_AUTOMATION,
            created_at=self.now - timedelta(days=90),
        )
        self.assertEqual(GRANT_LAPSE_IDLE, idle.lapse_at(self.now, ""))
        idle.last_used_at = self.now - timedelta(days=1)
        self.assertEqual("", idle.lapse_at(self.now, ""))
        idle.revoked_at = self.now - timedelta(seconds=1)
        self.assertEqual(GRANT_LAPSE_REVOKED, idle.lapse_at(self.now, ""))
        self.assertFalse(idle.active_at(self.now, ""))

    def test_binding_hash_sorts_tools_and_services_and_uses_go_json_order(self):
        first = AutomationBinding(
            agent_id="a", tools=("z", "a"), mcp_service_ids=("svc-2", "svc-1"),
            system_prompt="safe < prompt", owner_role="owner", ceiling="auto_write",
        )
        sorted_binding = AutomationBinding(
            agent_id="a", tools=("a", "z"), mcp_service_ids=("svc-1", "svc-2"),
            system_prompt="safe < prompt", owner_role="owner", ceiling="auto_write",
        )
        self.assertEqual(first.hash(), sorted_binding.hash())
        self.assertEqual(64, len(first.hash()))
        self.assertNotEqual(first.hash(), AutomationBinding(**{**first.__dict__, "owner_role": "admin"}).hash())

    def test_grant_context_keeps_run_and_standing_scope_separate(self):
        run = GrantScope(GRANT_SCOPE_SESSION, "conversation")
        standing = GrantScope(GRANT_SCOPE_AUTOMATION, "automation", "binding")
        self.assertIsNone(current_grant_scope())
        with grant_scopes(run, standing):
            self.assertEqual(run, current_grant_scope())
            self.assertEqual(standing, current_standing_grant_scope())
            with grant_scopes(GrantScope(GRANT_SCOPE_SESSION, "child")):
                self.assertEqual("child", current_grant_scope().scope_id)
                self.assertIsNone(current_standing_grant_scope())
            self.assertEqual(run, current_grant_scope())
        self.assertIsNone(current_grant_scope())

    def test_wire_contract_omits_binding_and_user_and_round_trips_timestamps(self):
        grant = AgentGrant(
            id="g1", tenant_id=4, user_id="u1", scope=GRANT_SCOPE_SESSION,
            scope_id="s1", grant_key="doc.write", label="folder /tmp",
            binding_hash="secret-binding", prompt_id="p1", created_at=self.now,
            updated_at=self.now, last_used_at=self.now - timedelta(minutes=1),
        )
        wire = grant.to_wire()
        self.assertNotIn("user_id", wire)
        self.assertNotIn("binding_hash", wire)
        restored = AgentGrant.from_wire({**wire, "user_id": "u1", "binding_hash": "secret-binding"})
        self.assertEqual(grant.created_at, restored.created_at)
        self.assertEqual(grant.last_used_at, restored.last_used_at)


if __name__ == "__main__":
    unittest.main()
