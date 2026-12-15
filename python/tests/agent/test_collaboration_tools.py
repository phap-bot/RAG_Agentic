import json
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationTaskRuntime
from rag_agentic.agent.collaboration_tools import CollaborationToolSet
from rag_agentic.agent.engine import AgentLoop
from rag_agentic.agent.round_runner import AgentRoundRunner
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.suspend import PendingCall, PendingRound, RunSnapshot
from rag_agentic.application.repository.agent_collaboration import SQLAgentCollaborationStore
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.agent import AgentStep
from rag_agentic.models.agent_collaboration import CollaborationEvent, CollaborationScope
from rag_agentic.models.api import Message
from rag_agentic.models.stream import ResponseType, StreamResponse


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        yield from self.responses.pop(0)


def answer(content):
    return StreamResponse(response_type=ResponseType.ANSWER, content=content, done=True, finish_reason="stop")


class CollaborationToolTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'tools.db'}", connect_args={"timeout": 5})
        with self.db.begin() as connection:
            metadata.create_all(connection)
        self.store = SQLAgentCollaborationStore(sessionmaker(self.db, expire_on_commit=False))
        self.runtime = CollaborationTaskRuntime(self.store)
        self.scope = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="message-1")
        self.binding = self.runtime.acquire_parent(self.scope)
        self.resolved = []
        self.tools = CollaborationToolSet(self.binding, lambda agent_id: self.resolved.append(agent_id) or '{"safe":true}')
        self.handlers = self.tools.handlers
        self.context = ToolCallContext("call-1", 2, "session-1", "message-1")

    def tearDown(self):
        self.db.dispose()
        self.temp_dir.cleanup()

    def test_definitions_use_strict_schemas_and_scoped_parent_operations(self):
        self.assertEqual(
            {"spawn_agent", "list_agents", "send_message", "followup_task", "interrupt_agent", "wait_agent"},
            {tool.function.name for tool in self.tools.definitions},
        )
        for tool in self.tools.definitions:
            self.assertFalse(tool.function.parameters["additionalProperties"])

        spawned = self.handlers["spawn_agent"].execute_with_context(
            {"agent_id": "template-1", "task_name": "research", "message": "Find primary sources"},
            self.context,
        )
        self.assertTrue(spawned.success, spawned.error)
        member_id = json.loads(spawned.output)["member_id"]
        repeated = self.handlers["spawn_agent"].execute_with_context(
            {"agent_id": "template-1", "task_name": "research", "message": "Find primary sources"},
            self.context,
        )
        self.assertEqual(member_id, json.loads(repeated.output)["member_id"])
        self.assertEqual(["template-1", "template-1"], self.resolved)
        group = self.store.read(self.scope)
        self.assertEqual(1, len(group.members))
        self.assertEqual(self.binding.owner, group.parent_owner)
        self.assertEqual('{"safe":true}', group.members[0].config_snapshot)

    def test_list_send_followup_and_interrupt_match_runtime_state(self):
        member_id = self.runtime.spawn(
            self.scope, "seed", "research", "template-1", "{}", "Find sources",
            parent_owner=self.binding.owner,
        )
        listed = self.handlers["list_agents"].execute_with_context({}, self.context)
        task = json.loads(listed.output)[0]
        self.assertEqual(member_id, task["member_id"])
        run_id = task["run_id"]

        sent = self.handlers["send_message"].execute_with_context(
            {"target": "/root/research", "message": "Check the official docs", "expected_run_id": run_id},
            self.context,
        )
        self.assertTrue(sent.success, sent.error)
        self.assertEqual(run_id, json.loads(sent.output)["run_id"])
        group = self.store.read(self.scope)
        self.assertEqual("message", group.members[0].mail[0].kind)

        followed = self.handlers["followup_task"].execute_with_context(
            {"target": "research", "message": "Write the summary", "expected_run_id": run_id},
            ToolCallContext("call-followup", 3, "session-1", "message-1"),
        )
        self.assertTrue(followed.success, followed.error)
        group = self.store.read(self.scope)
        self.assertEqual("followup", group.members[0].mail[-1].kind)

        interrupted = self.handlers["interrupt_agent"].execute_with_context(
            {"target": member_id, "expected_run_id": run_id},
            ToolCallContext("call-interrupt", 4, "session-1", "message-1"),
        )
        self.assertTrue(interrupted.success, interrupted.error)
        self.assertTrue(json.loads(interrupted.output)["cancellation_requested"])

    def test_rejects_unknown_arguments_stale_run_ids_and_parent_self_target(self):
        bad = self.handlers["spawn_agent"].execute_with_context(
            {"task_name": "research", "message": "Find sources", "tenant_id": 999}, self.context,
        )
        self.assertFalse(bad.success)
        self.assertIn("unsupported arguments", bad.error)

        self.runtime.spawn(
            self.scope, "seed", "research", "template-1", "{}", "Find sources",
            parent_owner=self.binding.owner,
        )
        stale = self.handlers["send_message"].execute_with_context(
            {"target": "research", "message": "Do this", "expected_run_id": "old-run"},
            ToolCallContext("call-stale", 3, "session-1", "message-1"),
        )
        self.assertFalse(stale.success)
        self.assertIn("collaboration changed", stale.error)
        self.assertEqual([], self.store.read(self.scope).members[0].mail)

        self_call = self.handlers["send_message"].execute_with_context(
            {"target": "/root", "message": "self message"},
            ToolCallContext("call-self", 4, "session-1", "message-1"),
        )
        self.assertFalse(self_call.success)
        self.assertIn("cannot send messages to /root", self_call.error)

    def test_missing_resolver_returns_tool_error_without_creating_child(self):
        tools = CollaborationToolSet(self.binding)
        result = tools.handlers["spawn_agent"].execute_with_context(
            {"task_name": "research", "message": "Find sources"}, self.context,
        )

        self.assertFalse(result.success)
        self.assertIn("resolver unavailable", result.error)
        self.assertFalse(self.store.read(self.scope).members)

    def test_wait_agent_persists_checkpoint_and_observes_events_committed_before_wait(self):
        member_id = self.runtime.spawn(
            self.scope, "seed", "research", "template-1", "{}", "Find sources",
            parent_owner=self.binding.owner,
        )
        def publish_child_message(group):
            group.next_sequence += 1
            group.events = group.events or []
            group.events.append(CollaborationEvent(
                group.next_sequence, "research", group.members[0].runs[0].id, "message", "Found a source",
            ))

        self.store.change(self.scope, publish_child_message)

        result = self.handlers["wait_agent"].execute_with_context(
            {"timeout_ms": 1000},
            ToolCallContext("call-wait", 2, "session-1", "message-1", b'{"saved":true}'),
        )

        self.assertTrue(result.success, result.error)
        self.assertEqual({"updated": True, "timed_out": False, "interrupted": False}, json.loads(result.output))
        group = self.store.read(self.scope)
        self.assertIsNone(group.parent_wait)
        self.assertEqual(1, group.next_sequence)
        self.assertEqual(1, self.binding.wait_cursor)
        self.assertEqual(member_id, group.members[0].id)

    def test_recovery_resumes_wait_agent_snapshot_then_returns_to_parent_model(self):
        snapshot = RunSnapshot(
            query="Research this",
            current_round=0,
            collaboration_wait=True,
            collaboration_cursor=0,
            request={"agent_id": "agent-1", "message_id": "message-1"},
            pending_round=PendingRound(
                step=AgentStep(iteration=0, thought="Waiting for research"),
                calls=[PendingCall(
                    id="wait-call",
                    name="wait_agent",
                    arguments='{"timeout_ms":1000}',
                )],
                blocked_index=0,
            ),
        )
        chat = FakeChat([[answer("The child result is reviewed")]])
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3)

        result = loop.resume_collaboration_tool_wait(
            snapshot,
            [Message(role="system", content="Agent prompt")],
            collaboration=self.binding,
        )

        self.assertEqual("The child result is reviewed", result.state.final_answer)
        self.assertEqual("completed", self.store.read(self.scope).status)
        self.assertIn("wait_agent", {tool.function.name for tool in chat.calls[0][1].tools})
        self.assertTrue(any(
            message.role == "tool" and '"timed_out":true' in message.content
            for message in chat.calls[0][0]
        ))
