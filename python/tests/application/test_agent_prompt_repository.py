import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from rag_agentic.application.repository.agent_prompt import (
    SQLAgentPromptRepository,
    SQLAgentRunSuspensionRepository,
    metadata,
)
from rag_agentic.models.agent_prompt import (
    PROMPT_ANSWERED,
    PROMPT_DONE,
    PROMPT_PENDING,
    PROMPT_SUSPENDED,
    AgentPrompt,
    AgentPromptTransition,
    AgentRunSuspension,
)


class AgentPromptRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with self.engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self.now = datetime(2026, 12, 13, 10, tzinfo=timezone.utc)
        self.prompt_store = SQLAgentPromptRepository(self.sessions, clock=lambda: self.now)
        self.suspension_store = SQLAgentRunSuspensionRepository(self.sessions, clock=lambda: self.now)

    async def asyncTearDown(self):
        await self.engine.dispose()

    async def _create_prompt(self, **changes):
        values = {
            "id": "p1",
            "tenant_id": 7,
            "user_id": "user:u1",
            "session_id": "s1",
            "assistant_message_id": "m1",
            "kind": "tool_approval",
            "tool_call_id": "call-1",
            "status": PROMPT_PENDING,
            "owner_instance": "worker-1",
            "lease_until": self.now + timedelta(minutes=1),
        }
        values.update(changes)
        row = AgentPrompt(**values)
        await self.prompt_store.create(row)
        return row

    async def test_create_assigns_id_and_get_returns_none_or_row(self):
        self.assertIsNone(await self.prompt_store.get("missing"))
        with self.assertRaisesRegex(ValueError, "row is nil"):
            await self.prompt_store.create(None)

        row = await self._create_prompt(id="")

        self.assertTrue(row.id)
        self.assertEqual(self.now, row.created_at)
        self.assertEqual(self.now, row.updated_at)
        restored = await self.prompt_store.get(row.id)
        self.assertEqual(row.to_wire(), restored.to_wire())

    async def test_transition_is_compare_and_set_and_honors_fences(self):
        await self._create_prompt(expires_at=self.now + timedelta(minutes=3))
        changed = await self.prompt_store.transition(
            "p1",
            AgentPromptTransition(
                from_statuses=[PROMPT_PENDING],
                to_status=PROMPT_ANSWERED,
                response={"approved": True},
                close_reason="",
                resolved_by="user:u1",
                expected_owner="worker-1",
                unexpired_at=self.now,
                lease_before=self.now + timedelta(minutes=2),
            ),
        )
        self.assertTrue(changed)
        restored = await self.prompt_store.get("p1")
        self.assertEqual(PROMPT_ANSWERED, restored.status)
        self.assertEqual({"approved": True}, restored.response)
        self.assertEqual("", restored.close_reason)
        self.assertEqual("user:u1", restored.resolved_by)
        self.assertFalse(
            await self.prompt_store.transition(
                "p1",
                AgentPromptTransition(
                    from_statuses=[PROMPT_PENDING], to_status=PROMPT_DONE
                ),
            )
        )
        with self.assertRaisesRegex(ValueError, "requires from and to"):
            await self.prompt_store.transition("p1", AgentPromptTransition())

    async def test_transition_rejects_expired_wrong_owner_and_late_lease(self):
        await self._create_prompt(expires_at=self.now, lease_until=self.now - timedelta(seconds=1))
        for transition in (
            AgentPromptTransition(
                from_statuses=[PROMPT_PENDING], to_status=PROMPT_DONE,
                unexpired_at=self.now,
            ),
            AgentPromptTransition(
                from_statuses=[PROMPT_PENDING], to_status=PROMPT_DONE,
                expected_owner="another-worker",
            ),
            AgentPromptTransition(
                from_statuses=[PROMPT_PENDING], to_status=PROMPT_DONE,
                lease_before=self.now - timedelta(seconds=2),
            ),
        ):
            self.assertFalse(await self.prompt_store.transition("p1", transition))
        self.assertEqual(PROMPT_PENDING, (await self.prompt_store.get("p1")).status)

    async def test_lease_renewal_requires_leased_status_and_current_owner(self):
        await self._create_prompt()
        until = self.now + timedelta(minutes=5)
        self.assertFalse(await self.prompt_store.renew_lease("p1", "other", until))
        self.assertTrue(await self.prompt_store.renew_lease("p1", "worker-1", until))
        self.assertEqual(until, (await self.prompt_store.get("p1")).lease_until)
        self.assertTrue(
            await self.prompt_store.transition(
                "p1",
                AgentPromptTransition(
                    from_statuses=[PROMPT_PENDING], to_status=PROMPT_SUSPENDED
                ),
            )
        )
        self.assertFalse(await self.prompt_store.renew_lease("p1", "worker-1", until))

    async def test_stale_expired_session_and_message_queries_keep_go_ordering(self):
        await self._create_prompt(
            id="stale-2", lease_until=self.now - timedelta(minutes=2),
            created_at=self.now - timedelta(minutes=4),
        )
        await self._create_prompt(
            id="stale-1", lease_until=self.now - timedelta(minutes=1),
            created_at=self.now - timedelta(minutes=3),
        )
        await self._create_prompt(
            id="expired", status=PROMPT_SUSPENDED, expires_at=self.now - timedelta(seconds=1),
            created_at=self.now - timedelta(minutes=2),
        )
        await self._create_prompt(
            id="live", status=PROMPT_SUSPENDED, expires_at=self.now + timedelta(minutes=1),
            created_at=self.now - timedelta(minutes=1),
        )
        stale = await self.prompt_store.list_stale_leases(
            [PROMPT_PENDING], self.now, 10
        )
        self.assertEqual(["stale-2", "stale-1"], [row.id for row in stale])
        self.assertEqual(["stale-2"], [
            row.id for row in await self.prompt_store.list_stale_leases([PROMPT_PENDING], self.now, 1)
        ])
        self.assertEqual(["expired"], [
            row.id for row in await self.prompt_store.list_expired(self.now, 10)
        ])
        session_rows = await self.prompt_store.list_by_session("s1", [PROMPT_SUSPENDED])
        self.assertEqual(["expired", "live"], [row.id for row in session_rows])
        message_rows = await self.prompt_store.list_by_messages(
            "s1", ["m1"], [PROMPT_SUSPENDED]
        )
        self.assertEqual(["expired", "live"], [row.id for row in message_rows])
        self.assertEqual([], await self.prompt_store.list_by_messages("s1", [], [PROMPT_PENDING]))

    async def test_suspension_upsert_preserves_created_time_and_delete_is_conditional(self):
        row = AgentRunSuspension(
            assistant_message_id="m1",
            tenant_id=7,
            session_id="s1",
            prompt_id="p1",
            snapshot_version=1,
            snapshot={"version": 1, "query": "first"},
        )
        await self.suspension_store.save(row)
        self.assertEqual(self.now, row.created_at)
        first_created = row.created_at
        row.prompt_id = "p2"
        row.snapshot = {"version": 1, "query": "second"}
        later = self.now + timedelta(minutes=1)
        self.suspension_store._clock = lambda: later
        await self.suspension_store.save(row)

        restored = await self.suspension_store.get("m1")
        self.assertEqual("p2", restored.prompt_id)
        self.assertEqual({"version": 1, "query": "second"}, restored.snapshot)
        self.assertEqual(first_created, restored.created_at)
        self.assertEqual(later, restored.updated_at)
        await self.suspension_store.delete("m1", "stale-prompt")
        self.assertIsNotNone(await self.suspension_store.get("m1"))
        await self.suspension_store.delete("m1", "p2")
        self.assertIsNone(await self.suspension_store.get("m1"))

    async def test_suspension_save_requires_assistant_message_id(self):
        with self.assertRaisesRegex(ValueError, "assistant message id"):
            await self.suspension_store.save(AgentRunSuspension())


if __name__ == "__main__":
    unittest.main()
