import unittest
from datetime import datetime, timezone

from rag_agentic.models.agent_collaboration import (
    CollaborationEvent,
    CollaborationGroup,
    CollaborationMember,
    CollaborationProgress,
    CollaborationPromptState,
    CollaborationRun,
    CollaborationScope,
    ParentWait,
    prompt_state_notice,
)


class AgentCollaborationModelTests(unittest.TestCase):
    def test_nil_slices_and_maps_keep_go_storage_nulls(self):
        group = CollaborationGroup(scope=CollaborationScope(), status="active")
        wire = group.to_storage_wire()
        self.assertIsNone(wire["Members"])
        self.assertIsNone(wire["Events"])
        self.assertIsNone(wire["Requests"])
        restored = CollaborationGroup.from_storage_wire(wire)
        self.assertIsNone(restored.members)
        self.assertIsNone(restored.events)
        self.assertIsNone(restored.requests)

    def test_group_storage_wire_matches_go_field_names_and_private_run_owner(self):
        timestamp = datetime(2026, 12, 14, 10, 30, tzinfo=timezone.utc)
        group = CollaborationGroup(
            scope=CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="group-1"),
            status="active", deadline=timestamp, revision=12,
            parent_wait=ParentWait(snapshot=b'{"messages":[]}', after=4, until=timestamp),
            members=[CollaborationMember(
                id="member-1", name="research", agent_id="agent-2", session_id="child-session",
                config_snapshot='{"agent_id":"agent-2"}',
                runs=[CollaborationRun(
                    id="run-1", state="running", query="find sources", owner="lease-owner",
                    lease=timestamp, attempt=2,
                )],
            )],
        )

        wire = group.to_storage_wire()
        self.assertNotIn("Revision", wire)
        self.assertEqual({"TenantID": 7, "UserID": "user-1", "SessionID": "session-1", "ID": "group-1"}, wire["Scope"])
        self.assertEqual("lease-owner", wire["Members"][0]["runs"][0]["owner"])
        self.assertEqual("eyJtZXNzYWdlcyI6W119", wire["ParentWait"]["Snapshot"])
        self.assertEqual(timestamp.isoformat().replace("+00:00", "Z"), wire["Deadline"])

        restored = CollaborationGroup.from_storage_wire(wire, revision=12)
        self.assertEqual(group, restored)

    def test_status_view_excludes_inherited_children_and_projects_current_run_only(self):
        group = CollaborationGroup(
            scope=CollaborationScope(id="group-1"), status="active", revision=8,
            members=[
                CollaborationMember(id="old", name="old_task", inherited=True, runs=[CollaborationRun(id="old-run", state="done")]),
                CollaborationMember(
                    id="child", name="research", agent_id="a1", session_id="s1",
                    runs=[
                        CollaborationRun(id="previous", state="done"),
                        CollaborationRun(
                            id="current", state="running", cancel_requested=True,
                            prompt_id="prompt-1", progress=CollaborationProgress(phase="reading"),
                        ),
                    ],
                ),
            ],
            events=[
                CollaborationEvent(sequence=1, from_name="research", run_id="previous", kind="message", content="old"),
                CollaborationEvent(sequence=2, from_name="research", run_id="current", kind="message", content="latest"),
            ],
        )

        status = group.status_view()
        self.assertEqual(8, status.revision)
        self.assertEqual(1, len(status.tasks))
        self.assertEqual("cancelling", status.tasks[0].status)
        self.assertEqual("latest", status.tasks[0].latest_message)
        self.assertEqual("prompt-1", status.tasks[0].prompt_id)
        self.assertNotIn("config_snapshot", str(status.to_wire()))
        members = group.member_views("/root/research")
        self.assertEqual("current", members[0].run_id)
        self.assertTrue(members[0].cancel_requested)

    def test_prompt_state_notice_is_allowlisted_and_tracks_resume_decision(self):
        member = CollaborationMember(id="m1", name="research")
        run = CollaborationRun(
            id="r1", prompt_id="p1",
            prompt=CollaborationPromptState(
                id="p1", kind="tool_approval", tool_call_id="call-1", service="mcp", tool="write", decision="approved",
            ),
        )
        notice = prompt_state_notice(member, run, "resumed", 11)
        self.assertEqual("approval_resolved", notice.type)
        self.assertEqual("approved", notice.decision)
        self.assertEqual(11, notice.sequence)
        self.assertNotIn("arguments", notice.to_wire())


if __name__ == "__main__":
    unittest.main()
