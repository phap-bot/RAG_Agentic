import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationTaskRuntime, CollaborationWork
from rag_agentic.agent.background import BackgroundNotice, MemoryNoticeInbox, SessionRef
from rag_agentic.agent.engine import AgentLoop, AgentTurnResult
from rag_agentic.application.agent_collaboration import (
    AgentCollaborationExecutor,
    DelegatedMCPCallGuard,
)
from rag_agentic.agent.mcp_catalog import MCPDirectoryTool, MCPRequestScope, MCPService, MCPToolDefinition
from rag_agentic.application.repository.agent_collaboration import SQLAgentCollaborationStore
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.agent.round_runner import AgentRoundRunner, RoundAction, ToolCallContext
from rag_agentic.models.agent_collaboration import (
    CollaborationResult,
    CollaborationScope,
    DelegatedTranscript,
)
from rag_agentic.models.agent import AgentState, AgentStep, BackgroundInjection, ToolResult
from rag_agentic.models.agent_prompt import (
    AgentPrompt,
    AgentRunSuspension,
    PROMPT_ANSWERED,
    PROMPT_SUSPENDED,
    PROMPT_KIND_TOOL_APPROVAL,
)
from rag_agentic.models.api import FunctionCall, FunctionDef, LLMToolCall, Message, Options, Tool
from rag_agentic.models.stream import ResponseType, StreamResponse
from rag_agentic.agent.suspend import PendingCall, PendingRound, RunSnapshot


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        yield from self.responses.pop(0)


def answer(content="", *, calls=None):
    return StreamResponse(
        response_type=ResponseType.ANSWER,
        content=content,
        tool_calls=calls,
        done=True,
        finish_reason="stop",
    )


class FakeEngine:
    def __init__(self, action, effect=None, error=None):
        self.action = action
        self.effect = effect
        self.error = error
        self.kwargs = None

    def run_turn(self, messages, **kwargs):
        self.kwargs = kwargs
        if self.effect is not None:
            self.effect(kwargs["collaboration"])
        if self.error is not None:
            raise self.error
        return SimpleNamespace(last_round=SimpleNamespace(action=self.action))


class AgentCollaborationExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'executor.db'}", connect_args={"timeout": 5})
        with db.begin() as connection:
            metadata.create_all(connection)
        self.db = db
        sessions = sessionmaker(db, expire_on_commit=False)
        self.store = SQLAgentCollaborationStore(sessions)
        self.runtime = CollaborationTaskRuntime(self.store, lease_seconds=3)
        self.executor = AgentCollaborationExecutor(self.runtime)
        self.scope = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="message-1")

    def tearDown(self):
        self.db.dispose()
        self.temp_dir.cleanup()

    def test_finished_parent_turn_closes_its_empty_group(self):
        engine = FakeEngine(RoundAction.FINISH)
        result = self.executor.run_parent_turn(
            engine,
            self.scope,
            [Message(role="user", content="Question")],
            request_snapshot={"agent_id": "agent-1", "message_id": "message-1"},
        )

        group = self.store.read(self.scope)
        self.assertIsNotNone(result)
        self.assertEqual("completed", group.status)
        self.assertIs(engine.kwargs["collaboration"].runtime, self.runtime)
        self.assertEqual("session-1", engine.kwargs["session_id"])
        self.assertEqual("message-1", engine.kwargs["message_id"])

    def test_suspended_parent_releases_lease_for_a_later_execution(self):
        engine = FakeEngine(RoundAction.SUSPENDED)
        self.executor.run_parent_turn(engine, self.scope, [], request_snapshot={"agent_id": "agent-1"})

        group = self.store.read(self.scope)
        self.assertEqual("active", group.status)
        self.assertEqual("", group.parent_owner)
        self.assertEqual(datetime.min.replace(tzinfo=timezone.utc), group.parent_lease)

    def test_parent_failure_cancels_delegated_work(self):
        engine = FakeEngine(
            RoundAction.CONTINUE,
            effect=lambda binding: self.runtime.spawn(
                self.scope,
                "spawn-call",
                "research",
                "agent-1",
                "{}",
                "Find the source",
                parent_owner=binding.owner,
            ),
            error=RuntimeError("parent failed"),
        )

        with self.assertRaisesRegex(RuntimeError, "parent failed"):
            self.executor.run_parent_turn(engine, self.scope, [], request_snapshot={"agent_id": "agent-1"})

        group = self.store.read(self.scope)
        self.assertIn(group.status, {"cancelled", "cancelling"})
        self.assertIn(group.members[0].runs[0].state, {"interrupted", "cancelled"})

    def test_invalid_request_snapshot_fails_before_claiming_parent(self):
        with self.assertRaises(TypeError):
            self.executor.run_parent_turn(FakeEngine(RoundAction.FINISH), self.scope, [], request_snapshot=object())
        with self.assertRaises(TypeError):
            self.executor.run_parent_turn(FakeEngine(RoundAction.FINISH), self.scope, [], request_snapshot=None)

        self.assertIsNone(self.store.active_for_parent(self.scope))

    def test_caller_cancellation_is_visible_before_the_engine_starts(self):
        cancellation = Event()
        cancellation.set()
        engine = FakeEngine(RoundAction.CANCELLED)
        self.executor.run_parent_turn(
            engine,
            self.scope,
            [],
            request_snapshot={"agent_id": "agent-1"},
            cancellation_event=cancellation,
        )

        self.assertTrue(engine.kwargs["cancellation_event"].is_set())

    def test_delegated_mcp_guard_matches_owned_prompt_and_modified_arguments(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find order",
            parent_owner=parent.owner,
        )
        group = self.store.read(self.scope)
        member = group.members[0]
        def activate(current):
            current.members[0].runs[-1].state = "running"
            current.members[0].runs[-1].prompt_id = "child-prompt"
            current.members[0].runs[-1].message_id = "child-message"

        self.store.change(
            self.scope,
            activate,
            parent_owner=parent.owner,
        )
        prompt = AgentPrompt(
            id="child-prompt",
            tenant_id=self.scope.tenant_id,
            user_id=self.scope.user_id,
            session_id=member.session_id,
            assistant_message_id="child-message",
            kind=PROMPT_KIND_TOOL_APPROVAL,
            status=PROMPT_SUSPENDED,
            request={
                "service_id": "orders",
                "mcp_tool_name": "update_order",
                "args": {"id": 1, "tags": ["a", "b"]},
            },
        )

        class Prompts:
            def get(self, prompt_id):
                return prompt if prompt_id == prompt.id else None

        guard = DelegatedMCPCallGuard(self.runtime, Prompts())
        target = MCPDirectoryTool(
            MCPService(id="orders", name="Orders"),
            MCPToolDefinition(name="update_order"),
        )
        context = ToolCallContext(
            "parent-call", 0, session_id=self.scope.session_id,
            message_id=self.scope.id, collaboration=parent,
        )
        result = guard.check(
            MCPRequestScope(self.scope.tenant_id, self.scope.user_id),
            target,
            {"tags": ["a", "b"], "id": 1.0},
            context,
        )
        self.assertEqual("delegated_call_in_progress", result.data["code"])
        self.assertEqual(member.name, result.data["task_name"])

        prompt.status = "executing"
        prompt.response = {"approved": True, "modified_args": {"id": 2}}
        modified = guard.check(
            MCPRequestScope(self.scope.tenant_id, self.scope.user_id),
            target,
            {"id": 2.0},
            context,
        )
        self.assertEqual("delegated_call_in_progress", modified.data["code"])
        self.assertIsNone(guard.check(
            MCPRequestScope(self.scope.tenant_id, self.scope.user_id),
            target,
            {"id": 1},
            context,
        ))

    def test_parent_binding_reaches_contextual_tool_execution(self):
        parent = self.runtime.acquire_parent(self.scope)
        received = []

        class ContextualTool:
            def execute_with_context(self, _arguments, context):
                received.append(context)
                return ToolResult(success=True, output="done")

        chat = FakeChat([[
            answer(calls=[LLMToolCall(
                id="mcp-call",
                function=FunctionCall(name="call_mcp_tool", arguments="{}"),
            )]),
        ]])
        runner = AgentRoundRunner(chat, {})
        runner.run_round(
            [Message(role="user", content="Run the tool")],
            AgentState(),
            options=Options(tools=[Tool(
                type="function",
                function=FunctionDef(
                    name="call_mcp_tool", parameters={"type": "object", "properties": {}},
                ),
            )]),
            extra_tool_handlers={"call_mcp_tool": ContextualTool()},
            session_id=self.scope.session_id,
            message_id=self.scope.id,
            collaboration=parent,
        )
        self.assertEqual(1, len(received))
        self.assertIs(parent, received[0].collaboration)
        self.assertEqual(self.scope.session_id, received[0].session_id)
        self.assertEqual(self.scope.id, received[0].message_id)

    def test_delegated_mcp_guard_drops_match_when_child_finishes_during_lookup(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find order",
            parent_owner=parent.owner,
        )
        group = self.store.read(self.scope)
        member = group.members[0]
        def activate(current):
            current.members[0].runs[-1].state = "running"
            current.members[0].runs[-1].prompt_id = "child-prompt"
            current.members[0].runs[-1].message_id = "child-message"

        self.store.change(self.scope, activate, parent_owner=parent.owner)
        prompt = AgentPrompt(
            id="child-prompt", tenant_id=self.scope.tenant_id,
            user_id=self.scope.user_id, session_id=member.session_id,
            assistant_message_id="child-message", kind=PROMPT_KIND_TOOL_APPROVAL,
            status=PROMPT_SUSPENDED,
            request={"service_id": "orders", "mcp_tool_name": "update_order", "args": {"id": 1}},
        )

        self_outer = self

        class Prompts:
            reads = 0

            def get(self, prompt_id):
                self.reads += 1
                if self.reads == 1:
                    self_outer.store.change(
                        self_outer.scope,
                        lambda current: setattr(current.members[0].runs[-1], "state", "succeeded"),
                        parent_owner=parent.owner,
                    )
                return prompt if prompt_id == prompt.id else None

        guard = DelegatedMCPCallGuard(self.runtime, Prompts())
        result = guard.check(
            MCPRequestScope(self.scope.tenant_id, self.scope.user_id),
            MCPDirectoryTool(
                MCPService(id="orders", name="Orders"), MCPToolDefinition(name="update_order")
            ),
            {"id": 1},
            ToolCallContext(
                "parent-call", 0, session_id=self.scope.session_id,
                message_id=self.scope.id, collaboration=parent,
            ),
        )
        self.assertIsNone(result)

    def test_child_turn_uses_agent_loop_and_returns_durable_result_metadata(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find a source",
            parent_owner=parent.owner,
        )
        now = datetime.now(timezone.utc)

        def claim_child(group):
            run = group.members[0].runs[-1]
            run.state = "running"
            run.owner = "worker-owner"
            run.lease = now + timedelta(minutes=1)
            run.message_id = "child-message"

        self.store.change(self.scope, claim_child, parent_owner=parent.owner)
        member = self.store.read(self.scope).members[0]
        work = CollaborationWork(self.scope, member, member.runs[-1])
        chat = FakeChat([[answer("The official source confirms it.")]])
        engine = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2)

        result = self.executor.run_child_turn(
            engine,
            work,
            [Message(role="user", content="Find a source")],
            request_snapshot={"agent_id": "agent-1", "message_id": "child-message"},
        )

        self.assertEqual("The official source confirms it.", result.answer)
        self.assertEqual("child-message", result.message_id)
        self.assertFalse(result.suspended)
        self.assertIn("<delegated_task>", chat.calls[0][0][0].content)
        self.assertIn("/root/research", chat.calls[0][0][0].content)

    def test_child_turn_persists_transcript_before_returning_result(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find a source",
            parent_owner=parent.owner,
        )
        now = datetime.now(timezone.utc)

        def claim_child(group):
            run = group.members[0].runs[-1]
            run.state = "running"
            run.owner = "worker-owner"
            run.lease = now + timedelta(minutes=1)

        self.store.change(self.scope, claim_child, parent_owner=parent.owner)
        member = self.store.read(self.scope).members[0]
        work = CollaborationWork(self.scope, member, member.runs[-1])

        class Transcripts:
            def __init__(self):
                self.calls = []
                self.timeline = []

            def begin_turn(self, current_work):
                self.calls.append(("begin", current_work.run.id))
                return DelegatedTranscript(current_work.member.session_id, "user-message", "assistant-message")

            def resume_turn(self, _work):
                raise AssertionError("new turn must not resume")

            def finish_turn(self, _work, transcript, turn, *, suspended, error="", duration_ms=0):
                self.calls.append(("finish", transcript, turn, suspended, error))
                self.timeline.append("persist")
                return [{"url": "res://child/report.csv", "file_name": "report.csv"}]

        transcripts = Transcripts()
        inbox = MemoryNoticeInbox()
        session_ref = SessionRef(self.scope.tenant_id, work.member.session_id)
        inbox.push(
            session_ref,
            BackgroundNotice("sj_child", "shell", "build finished", datetime.now(timezone.utc)),
        )

        class TurnEngine:
            def run_turn(self, _messages, **kwargs):
                self.kwargs = kwargs
                return AgentTurnResult(
                    state=AgentState(final_answer="Child answer", is_complete=True),
                    messages=[],
                    last_round=SimpleNamespace(action=RoundAction.FINISH),
                    completion_steps=[
                        AgentStep(
                            background_injections=[
                                BackgroundInjection("<background_notices>build finished</background_notices>", ["sj_child"])
                            ]
                        )
                    ],
                )

        engine = TurnEngine()
        executor = AgentCollaborationExecutor(
            self.runtime,
            transcripts=transcripts,
            background_inbox=inbox,
            after_turn_persisted=lambda *_args: transcripts.timeline.append("effects"),
        )
        result = executor.run_child_turn(
            engine, work, [Message(role="user", content="Find a source")],
            request_snapshot={"agent_id": "agent-1"},
        )

        self.assertEqual("assistant-message", engine.kwargs["message_id"])
        stored_run = self.store.read(self.scope).members[0].runs[-1]
        self.assertEqual("user-message", stored_run.user_message_id)
        self.assertEqual("assistant-message", stored_run.message_id)
        self.assertEqual("Child answer", result.answer)
        self.assertEqual(
            [{"url": "res://child/report.csv", "file_name": "report.csv"}],
            result.artifacts,
        )
        self.assertEqual(["begin", "finish"], [call[0] for call in transcripts.calls])
        self.assertIsNotNone(transcripts.calls[-1][2])
        self.assertEqual("Child answer", transcripts.calls[-1][2].state.final_answer)
        self.assertFalse(transcripts.calls[-1][3])
        self.assertEqual(["persist", "effects"], transcripts.timeline)
        self.assertEqual([], inbox.pending(session_ref))

    def test_child_engine_error_is_saved_as_transcript_failure(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find a source",
            parent_owner=parent.owner,
        )
        now = datetime.now(timezone.utc)

        def claim_child(group):
            run = group.members[0].runs[-1]
            run.state = "running"
            run.owner = "worker-owner"
            run.lease = now + timedelta(minutes=1)

        self.store.change(self.scope, claim_child, parent_owner=parent.owner)
        member = self.store.read(self.scope).members[0]
        work = CollaborationWork(self.scope, member, member.runs[-1])

        class Transcripts:
            saved_error = ""

            def begin_turn(self, current_work):
                return DelegatedTranscript(current_work.member.session_id, "user-message", "assistant-message")

            def resume_turn(self, _work):
                raise AssertionError("new turn must not resume")

            def finish_turn(self, _work, _transcript, turn, *, suspended, error="", duration_ms=0):
                self.saved_error = error
                self.saved_turn = turn
                self.suspended = suspended
                return []

        transcripts = Transcripts()
        executor = AgentCollaborationExecutor(self.runtime, transcripts=transcripts)
        with self.assertRaisesRegex(RuntimeError, "engine failed"):
            executor.run_child_turn(
                FakeEngine(RoundAction.FINISH, error=RuntimeError("engine failed")),
                work, [], request_snapshot={"agent_id": "agent-1"},
            )

        self.assertEqual("engine failed", transcripts.saved_error)
        self.assertIsNone(transcripts.saved_turn)
        self.assertFalse(transcripts.suspended)

    def test_child_resume_requires_matching_answered_prompt_snapshot(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find a source",
            parent_owner=parent.owner,
        )
        now = datetime.now(timezone.utc)

        def claim_child(group):
            run = group.members[0].runs[-1]
            run.state = "running"
            run.owner = "worker-owner"
            run.lease = now + timedelta(minutes=1)
            run.message_id = "child-message"
            run.user_message_id = "child-user-message"
            run.prompt_id = "prompt-child"

        self.store.change(self.scope, claim_child, parent_owner=parent.owner)
        member = self.store.read(self.scope).members[0]
        work = CollaborationWork(self.scope, member, member.runs[-1])
        prompt = AgentPrompt(
            id="prompt-child", tenant_id=7, user_id="user-1", session_id=member.session_id,
            assistant_message_id="child-message", tool_call_id="approval-call", status=PROMPT_ANSWERED,
        )
        snapshot = RunSnapshot(
            query="Find a source",
            pending_round=PendingRound(
                step=AgentStep(iteration=0, thought="Waiting for approval"),
                calls=[PendingCall(id="approval-call", name="write_file")],
                blocked_index=0,
            ),
        )
        suspension = AgentRunSuspension(
            assistant_message_id="child-message", tenant_id=7, session_id=member.session_id,
            prompt_id="prompt-child", snapshot_version=1, snapshot=snapshot.to_wire(),
        )
        chat = FakeChat([[answer("The approved action completed.")]])
        engine = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2)

        class Transcripts:
            finished = None

            def begin_turn(self, _work):
                raise AssertionError("resumed turn must reuse its transcript")

            def resume_turn(self, current_work):
                return DelegatedTranscript(
                    current_work.member.session_id,
                    current_work.run.user_message_id,
                    current_work.run.message_id,
                )

            def finish_turn(self, _work, transcript, turn, *, suspended, error="", duration_ms=0):
                self.finished = (transcript, turn, suspended, error)
                return []

        transcripts = Transcripts()
        executor = AgentCollaborationExecutor(self.runtime, transcripts=transcripts)

        result = executor.resume_child_turn(
            engine, work, [Message(role="system", content="Child system")],
            prompt=prompt, suspension=suspension,
            answered_result=ToolResult(success=True, output="approved"),
        )

        self.assertEqual("The approved action completed.", result.answer)
        self.assertEqual("child-message", transcripts.finished[0].assistant_message_id)
        self.assertFalse(transcripts.finished[2])
        self.assertEqual("", transcripts.finished[3])
        self.assertIn("<delegated_task>", chat.calls[0][0][0].content)
        self.assertEqual({"send_message"}, {tool.function.name for tool in chat.calls[0][1].tools})

        prompt.id = "other-prompt"
        with self.assertRaisesRegex(ValueError, "no longer resumable"):
            executor.resume_child_turn(
                engine, work, [], prompt=prompt, suspension=suspension,
                answered_result=ToolResult(success=True),
            )

    def test_scheduler_reconciles_answered_child_prompt_from_prompt_store(self):
        parent = self.runtime.acquire_parent(self.scope)
        self.runtime.spawn(
            self.scope, "spawn-child", "research", "agent-1", "{}", "Find a source",
            parent_owner=parent.owner,
        )

        def wait_for_prompt(group):
            run = group.members[0].runs[-1]
            run.state = "waiting"
            run.prompt_id = "prompt-child"
            run.prompt = None
            run.message_id = "child-message"
            group.publish_prompt_state(group.members[0], run, "waiting")

        self.store.change(self.scope, wait_for_prompt, parent_owner=parent.owner)
        member = self.store.read(self.scope).members[0]
        prompt = AgentPrompt(
            id="prompt-child", tenant_id=7, user_id="user-1", session_id=member.session_id,
            assistant_message_id="child-message", tool_call_id="approval-call", kind="tool_approval",
            request={"service_name": "Drive", "mcp_tool_name": "write"},
            response={"approved": True}, status=PROMPT_ANSWERED,
        )

        class PromptStore:
            def get(self, prompt_id):
                return prompt if prompt_id == prompt.id else None

        self.executor.reconcile_child_prompts(self.scope, PromptStore())

        group = self.store.read(self.scope)
        run = group.members[0].runs[-1]
        self.assertEqual("queued", run.state)
        self.assertEqual("approved", run.prompt.decision)
        self.assertEqual(["waiting", "resumed"], [event.kind for event in group.events])

    def test_parent_loop_exposes_tools_spawns_child_and_waits_for_its_result(self):
        self.runtime.runner = lambda _cancel, _work: CollaborationResult(answer="child evidence")
        self.runtime.start()
        spawn = LLMToolCall(
            id="call_spawn",
            type="function",
            function=FunctionCall(
                name="spawn_agent",
                arguments=json.dumps({"task_name": "research", "message": "Find primary sources"}),
            ),
        )
        chat = FakeChat([
            [answer(calls=[spawn])],
            [answer("Final answer after reviewing child evidence")],
            [answer("Final answer after reviewing child evidence")],
        ])
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=5)

        try:
            result = AgentCollaborationExecutor(
                self.runtime,
                resolve_agent=lambda _agent_id: '{"agent":"inherited"}',
            ).run_parent_turn(
                loop,
                self.scope,
                [Message(role="user", content="Research this topic")],
                request_snapshot={"agent_id": "agent-1", "message_id": "message-1"},
            )
        finally:
            self.runtime.stop(timeout=5)

        self.assertEqual("Final answer after reviewing child evidence", result.state.final_answer)
        self.assertEqual("completed", self.store.read(self.scope).status)
        self.assertEqual(1, len(self.store.read(self.scope).members))
        self.assertIn("spawn_agent", {tool.function.name for tool in chat.calls[0][1].tools})
        self.assertTrue(any(
            "FINAL_ANSWER" in message.content and "child evidence" in message.content
            for messages, _, _ in chat.calls[1:] for message in messages
        ))
