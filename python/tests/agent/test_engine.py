import json
import unittest
from threading import Event

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compactor import CompactionReason, CompactionResult
from rag_agentic.agent.context_window import ContextWindowController
from rag_agentic.agent.background import BackgroundDelivery
from rag_agentic.agent.empty_response_retry import (
    EMPTY_RESPONSE_RETRY_NOTICE,
    STALLED_ANSWER_FALLBACK,
)
from rag_agentic.agent.tool_loop_guard import (
    MAX_REPEATED_TOOL_ROUNDS,
    REPEATED_TOOL_ROUND_NOTICE,
    TOOL_LOOP_NO_PROGRESS,
)
from rag_agentic.agent.round_runner import AgentRoundRunner, RoundAction
from rag_agentic.agent.steer import STEER_CONTINUATION_GUIDANCE, has_pending_input
from rag_agentic.agent.system_prompt import BuildSystemPromptOptions, KnowledgeBasePromptInfo
from rag_agentic.agent.runtime_context import RuntimeContextOptions
from rag_agentic.agent.token import Estimator
from rag_agentic.agent.page_navigation_tools import OpenPageToolContext, bind_page_navigation_tools
from rag_agentic.agent.page_tools import PageToolContext, bind_page_tools
from rag_agentic.agent.engine import (
    FINAL_SYNTHESIS_NOTICE,
    MAX_ITERATIONS_FALLBACK,
    AgentLoop,
    completion_budget_for,
)
from rag_agentic.agent.suspend import CollaborationDelivery, PendingCall, PendingRound, RunSnapshot
from rag_agentic.models.agent_collaboration import CollaborationEvent
from rag_agentic.models.agent import AgentState, AgentStep, AgentToolCall, BackgroundInjection, ToolResult
from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    FunctionDef,
    LLMToolCall,
    Message,
    Options,
    TokenUsage,
    Tool,
    ToolCall,
)
from rag_agentic.models.stream import ResponseType, StreamResponse


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_stream(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((list(messages), options, cancellation_event))
        yield from self.responses.pop(0)


class StubPageGate:
    def request_page_action(self, _request):
        raise AssertionError("this test does not request a browser action")


class FakeBackgroundRun:
    def __init__(self, *, round_start=(), before_final=(), seen_batches=()):
        self.round_start_deliveries = list(round_start)
        self.before_final_deliveries = list(before_final)
        self.seen_batches = list(seen_batches)

    def round_start(self, *, cancellation_event=None):
        if self.round_start_deliveries:
            return self.round_start_deliveries.pop(0)
        return BackgroundDelivery()

    def before_final(self, *, cancellation_event=None):
        if self.before_final_deliveries:
            return self.before_final_deliveries.pop(0)
        return BackgroundDelivery()

    def take_seen(self):
        if self.seen_batches:
            return self.seen_batches.pop(0)
        return []


def test_has_pending_input_ignores_blank_steer_events_without_consuming_them():
    class Sink:
        def __init__(self, events):
            self.events = events
            self.calls = []

        def poll_steer(self, session_id, message_id, last_offset, *, cancellation_event=None):
            self.calls.append((session_id, message_id, last_offset, cancellation_event))
            return self.events, last_offset

    sink = Sink(
        [
            {"content": " \r\n "},
            {"content": 17},
        ]
    )

    assert has_pending_input(sink, "session", "message") is False
    sink.events.append({"content": "\r\ncontinue the task\r"})
    assert has_pending_input(sink, "session", "message") is True
    assert sink.calls == [("session", "message", 0, None)] * 2
    assert len(sink.events) == 3


class FakeParentCollaboration:
    def __init__(self, finish_results=(), polls=()):
        self.finish_results = list(finish_results)
        self.poll_results = list(polls)
        self.seen = 0
        self.has_input = None
        self.saved = []
        self.cleared = 0

    def poll(self):
        if self.poll_results:
            events = self.poll_results.pop(0)
            if events:
                self.seen = max(self.seen, max(event.sequence for event in events))
            return events
        return []

    def before_finish(self, _cancellation_event=None):
        return self.finish_results.pop(0)

    def save_wait(self, snapshot, until):
        self.saved.append((snapshot, until))

    def clear_wait(self):
        self.cleared += 1

    def has_delegated_work(self):
        return True

    def delivered_events(self):
        return []


class StubCompactor:
    def __init__(self, settings, results):
        self.settings = settings
        self.results = list(results)
        self.calls = []

    def compact(self, messages, reason, *, cancellation_event=None):
        self.calls.append((messages, reason))
        return self.results.pop(0)


def answer(content="", *, calls=None, finish="stop"):
    return StreamResponse(
        response_type=ResponseType.ANSWER,
        content=content,
        tool_calls=calls,
        done=True,
        finish_reason=finish,
    )


def llm_call():
    return LLMToolCall(
        id="call_search",
        type="function",
        function=FunctionCall(name="search", arguments='{"query":"q"}'),
    )


class AgentLoopTests(unittest.TestCase):
    def test_repeated_successful_tool_calls_warn_then_synthesize_without_tools(self):
        tool_rounds = [[answer(calls=[llm_call()], finish="tool_calls")] for _ in range(MAX_REPEATED_TOOL_ROUNDS)]
        chat = FakeChat([*tool_rounds, [answer("I found no matching evidence.")]])
        state = AgentState()
        loop = AgentLoop(
            AgentRoundRunner(chat, {"search": lambda _: ToolResult(success=True, output="No matches.")}),
            max_iterations=10,
        )

        result = loop.run_turn([Message(role="user", content="Find the record")], state=state)

        self.assertEqual(MAX_REPEATED_TOOL_ROUNDS + 1, len(chat.calls))
        self.assertEqual(REPEATED_TOOL_ROUND_NOTICE, chat.calls[3][1].runtime_notice)
        self.assertEqual("none", chat.calls[-1][1].tool_choice)
        self.assertEqual([], chat.calls[-1][1].tools)
        self.assertTrue(all(options.tool_choice != "none" for _, options, _ in chat.calls[:-1]))
        self.assertEqual(TOOL_LOOP_NO_PROGRESS, state.tool_loop_stop)
        self.assertEqual("I found no matching evidence.", result.state.final_answer)
        self.assertTrue(result.state.is_complete)

    def test_steer_input_before_next_model_request_resets_tool_loop_warning(self):
        class SteerSink:
            def __init__(self):
                self.poll_count = 0

            def poll_steer(
                self, _session_id, _message_id, _offset, *, cancellation_event=None
            ):
                self.poll_count += 1
                if self.poll_count == 4:
                    return [{"id": "correction", "content": "check the new source"}], 1
                return [], self.poll_count - 1

            def persist_steer_message(
                self,
                _session_id,
                _message_id,
                _steer_id,
                _content,
                _mentioned_items,
                _channel,
                *,
                cancellation_event=None,
            ):
                return "steer-row"

        repeated_tools = [
            [answer(calls=[llm_call()], finish="tool_calls")]
            for _ in range(MAX_REPEATED_TOOL_ROUNDS)
        ]
        chat = FakeChat([*repeated_tools, [answer("Done with the correction.")]])
        state = AgentState()
        result = AgentLoop(
            AgentRoundRunner(
                chat,
                {"search": lambda _args: ToolResult(success=True, output="same")},
            ),
            max_iterations=10,
        ).run_turn(
            [Message(role="user", content="Inspect the source")],
            state=state,
            steer_sink=SteerSink(),
            session_id="session-1",
            message_id="message-1",
        )

        self.assertEqual(7, len(chat.calls))
        self.assertNotEqual(REPEATED_TOOL_ROUND_NOTICE, chat.calls[3][1].runtime_notice)
        self.assertTrue(any("check the new source" in message.content for message in chat.calls[3][0]))
        self.assertEqual("", state.tool_loop_stop)
        self.assertEqual("Done with the correction.", result.state.final_answer)

    def test_completion_budget_matches_go_defaults_sandbox_floor_and_model_cap(self):
        self.assertEqual(24_576, completion_budget_for())
        self.assertEqual(4_096, completion_budget_for(4_096))
        self.assertEqual(
            8_192, completion_budget_for(4_096, sandbox_config_id="sandbox-1")
        )
        self.assertEqual(
            8_192,
            completion_budget_for(
                32_000,
                model_max_output_tokens=8_192,
                sandbox_config_id="sandbox-1",
            ),
        )

    def test_turn_caps_model_budget_and_updates_context_reserve(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=100_000,
            reserve_tokens=16_384,
            keep_recent_tokens=20_000,
        ).normalize()
        controller = ContextWindowController(None, Estimator(), settings=settings)
        chat = FakeChat([[answer("done")]])
        AgentLoop(
            AgentRoundRunner(chat, {}, context_controller=controller),
            max_iterations=1,
            max_completion_tokens=32_000,
            model_max_output_tokens=8_192,
            sandbox_config_id="sandbox-1",
        ).run_turn([Message(role="user", content="question")])

        self.assertEqual(8_192, chat.calls[0][1].max_completion_tokens)
        self.assertEqual(8_192, controller.completion_budget)
        self.assertEqual(16_384, controller.settings.reserve_tokens)
        self.assertEqual(8_192, controller.settings.max_summary_tokens)

    def test_turn_injects_runtime_context_into_model_user_message_only(self):
        chat = FakeChat([[answer("Document checked")]])
        messages = [Message(role="user", content="What is in this file?", images=["https://example.test/image.png"])]
        state = AgentState()

        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=1).run_turn(
            messages,
            state=state,
            runtime_context=RuntimeContextOptions(
                session_id="session-1",
                pinned_documents=[{"knowledge_id": "doc-1", "title": "Quarterly report"}],
                current_date="2025-02-03",
            ),
        )

        sent_user = next(message for message in chat.calls[0][0] if message.role == "user")
        self.assertIn('<runtime_context scope="this_turn">', sent_user.content)
        self.assertIn("Quarterly report", sent_user.content)
        self.assertIn('knowledge_id="doc://1"', sent_user.content)
        self.assertNotIn('knowledge_id="doc-1"', sent_user.content)
        self.assertTrue(sent_user.content.endswith("What is in this file?"))
        self.assertEqual("What is in this file?", state.turn_query)
        self.assertEqual("What is in this file?", messages[0].content)
        self.assertEqual(["https://example.test/image.png"], state.turn_image_urls)
        self.assertEqual("Document checked", result.state.final_answer)

    def test_turn_redacts_stale_retrieval_history_unless_enabled(self):
        historical = [
            Message(role="assistant", tool_calls=[
                ToolCall(id="old-call", type="function", function=FunctionCall(name="wiki_search", arguments="{}")),
                ToolCall(id="math-call", type="function", function=FunctionCall(name="calculator", arguments="{}")),
            ]),
            Message(role="tool", name="wiki_search", content="old wiki results", tool_call_id="old-call"),
            Message(role="tool", name="calculator", content="2", tool_call_id="math-call"),
            Message(role="user", content="Follow up"),
        ]
        chat = FakeChat([[answer("Fresh results used")]])

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=1).run_turn(historical)

        sent = chat.calls[0][0]
        self.assertIn("Previous retrieval result omitted", next(m.content for m in sent if m.role == "tool"))
        self.assertIn("2", [m.content for m in sent if m.role == "tool"])
        self.assertEqual("old wiki results", historical[1].content)

        retained_chat = FakeChat([[answer("History retained")]])
        AgentLoop(AgentRoundRunner(retained_chat, {}), max_iterations=1).run_turn(
            historical,
            retain_retrieval_history=True,
        )
        self.assertEqual("old wiki results", next(m.content for m in retained_chat.calls[0][0] if m.role == "tool"))

    def test_turn_builds_agent_prompt_from_final_tool_registry(self):
        class RuntimeToolSetStub:
            definitions = [Tool(type="function", function=FunctionDef(name="wiki_search"))]
            handlers = {"wiki_search": object()}

        chat = FakeChat([[answer("Completed")]])
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=1)
        loop.run_turn(
            [Message(role="system", content="Custom role: {{web_search_status}}"),
             Message(role="user", content="Question")],
            options=Options(tools=[Tool(type="function", function=FunctionDef(name="web_search"))]),
            runtime_tool_sets=[RuntimeToolSetStub()],
            agent_prompt_options=BuildSystemPromptOptions(language="English"),
            agent_knowledge_bases=[KnowledgeBasePromptInfo(id="kb-1")],
        )

        system_prompt = next(message.content for message in chat.calls[0][0] if message.role == "system")
        assert "Custom role: Enabled" in system_prompt
        assert "web_search is available" in system_prompt
        assert "wiki_search" in system_prompt
        assert [tool.function.name for tool in chat.calls[0][1].tools] == ["web_search", "wiki_search"]

    def test_parent_final_answer_waits_for_children_and_saves_recoverable_checkpoint(self):
        child_result = CollaborationEvent(
            1,
            "researcher",
            "run-1",
            "succeeded",
            '{"result":{"answer":"evidence found"},"session_id":"child-session"}',
        )
        collaboration = FakeParentCollaboration(
            finish_results=[([child_result], False, False), ([], False, True)],
        )
        chat = FakeChat([[answer("Preliminary answer")], [answer("Final answer")]])
        events = []
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=5)
        result = loop.run_turn(
            [Message(role="user", content="Question")],
            collaboration=collaboration,
            suspend_request={"agent_id": "agent-1"},
            on_event=events.append,
        )

        self.assertEqual("Final answer", result.state.final_answer)
        self.assertEqual(2, len(chat.calls))
        system_prompt = next(message.content for message in chat.calls[0][0] if message.role == "system")
        self.assertIn("<agent_coordination>", system_prompt)
        self.assertIn("<agent_messages>", system_prompt)
        second_transcript = chat.calls[1][0]
        self.assertTrue(any("FINAL_ANSWER" in message.content and "evidence found" in message.content
                            for message in second_transcript))
        self.assertEqual(1, collaboration.cleared)
        self.assertEqual(2, len(collaboration.saved))
        snapshot = RunSnapshot.from_wire(json.loads(collaboration.saved[0][0]))
        self.assertTrue(snapshot.collaboration_wait)
        self.assertTrue(snapshot.between_rounds)
        self.assertTrue(snapshot.completed_steps[-1].intermediate_answer)
        self.assertEqual({"agent_id": "agent-1"}, snapshot.request)
        answer_events = [event for event in events if event.kind == "answer"]
        self.assertTrue(answer_events)
        self.assertTrue(answer_events[-1].done)
        self.assertTrue(all(not event.done for event in answer_events[:-1]))

    def test_resume_collaboration_wait_replays_events_at_saved_step_boundaries(self):
        completed_step = AgentStep(
            iteration=0,
            thought="Prior work",
            user_messages_before=["steer-1"],
            background_injections=[BackgroundInjection(content="background context")],
            tool_calls=[AgentToolCall(
                id="tool-1", name="search", args={}, result=ToolResult(success=True, output="tool output"),
            )],
        )
        before_users = CollaborationEvent(1, "writer", "run-1", "message", "before users")
        after_users = CollaborationEvent(2, "writer", "run-1", "message", "after users")
        snapshot = RunSnapshot(
            query="Question",
            completed_steps=[completed_step],
            current_round=1,
            collaboration_cursor=2,
            collaboration_wait=True,
            between_rounds=True,
            request={"agent_id": "agent-1"},
            user_messages={"steer-1": "change the order"},
            collaboration_deliveries=[
                CollaborationDelivery(0, True, [before_users.to_wire()]),
                CollaborationDelivery(0, False, [after_users.to_wire()]),
            ],
        )
        collaboration = FakeParentCollaboration(finish_results=[([], False, True)])
        chat = FakeChat([[answer("Completed")]])
        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=5).resume_collaboration_wait(
            snapshot,
            [Message(role="system", content="system prompt")],
            collaboration=collaboration,
        )

        self.assertEqual("Completed", result.state.final_answer)
        self.assertEqual(2, collaboration.seen)
        self.assertEqual(1, collaboration.cleared)
        transcript = chat.calls[0][0]
        system_prompt = next(message.content for message in transcript if message.role == "system")
        self.assertEqual(1, system_prompt.count("<agent_coordination>"))
        content = "\n".join(message.content for message in transcript)
        before_event = content.index("before users")
        steer = content.index("<steer_message>")
        after_event = content.index("after users")
        background = content.index("background context")
        observation = content.index("tool output")
        self.assertLess(before_event, steer)
        self.assertLess(steer, after_event)
        self.assertLess(after_event, background)
        self.assertLess(background, observation)

    def test_completion_steps_preserve_suspended_and_pending_boundary_data(self):
        existing = AgentStep(iteration=0, thought="completed")
        suspended = AgentStep(iteration=1, thought="waiting on input")
        state = AgentState(
            round_steps=[existing],
            pending_steer_messages=["steer-row"],
            pending_background=[
                BackgroundInjection(
                    content="<background_notices>still running</background_notices>",
                    ack_ids=["sj_pending"],
                )
            ],
            suspended={"prompt_id": "p1"},
            suspended_step=suspended,
        )
        background = FakeBackgroundRun(seen_batches=[["sj_seen"]])
        cancellation = Event()
        cancellation.set()

        result = AgentLoop(AgentRoundRunner(FakeChat([]), {})).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            cancellation_event=cancellation,
            background_run=background,
        )

        self.assertEqual([existing, suspended], result.completion_steps[:2])
        trailing = result.completion_steps[-1]
        self.assertEqual(["steer-row"], trailing.user_messages_before)
        self.assertEqual(["sj_pending"], trailing.background_injections[0].ack_ids)
        self.assertEqual(["sj_seen"], trailing.background_seen_ids)
        self.assertEqual([existing], state.round_steps)

    def test_turn_runs_tool_round_then_finishes_naturally(self):
        chat = FakeChat(
            [
                [answer("Searching", calls=[llm_call()])],
                [answer("<think>join evidence</think>Final response")],
            ]
        )
        runner = AgentRoundRunner(
            chat, {"search": lambda _: ToolResult(success=True, output="source")}
        )
        state = AgentState()
        result = AgentLoop(runner, max_iterations=5).run_turn(
            [Message(role="user", content="Question")], state=state
        )
        self.assertEqual("Final response", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(1, state.current_round)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(RoundAction.FINISH, result.last_round.action)

    def test_answer_with_successful_page_button_finishes_without_an_extra_llm_round(self):
        page_call = LLMToolCall(
            id="page-call",
            type="function",
            function=FunctionCall(name="open_page", arguments='{"page":"agents"}'),
        )
        chat = FakeChat([[answer("| agent | model |", calls=[page_call], finish="tool_calls")]])
        opened = []
        events = []
        loop = AgentLoop(
            AgentRoundRunner(chat, {"open_page": lambda args: opened.append(args) or ToolResult(success=True)}),
            max_iterations=3,
        )

        result = loop.run_turn(
            [Message(role="user", content="List the agents")], on_event=events.append,
        )

        self.assertEqual("| agent | model |", result.state.final_answer)
        self.assertEqual(1, len(chat.calls))
        self.assertEqual([{"page": "agents"}], opened)
        self.assertEqual(1, len(result.state.round_steps))
        self.assertEqual("", result.state.round_steps[0].thought)
        self.assertEqual(1, len(result.state.round_steps[0].tool_calls))
        self.assertFalse(any(event.kind == "progress" for event in events))

    def test_failed_page_button_becomes_progress_and_model_can_repair_it(self):
        page_call = LLMToolCall(
            id="page-call",
            type="function",
            function=FunctionCall(name="open_page", arguments='{"page":"agents"}'),
        )
        chat = FakeChat([
            [answer("the report", calls=[page_call], finish="tool_calls")],
            [answer("the report after fixing the link")],
        ])
        events = []
        loop = AgentLoop(
            AgentRoundRunner(chat, {"open_page": lambda _: ToolResult(success=False, error="not found")}),
            max_iterations=3,
        )

        result = loop.run_turn(
            [Message(role="user", content="List the agents")], on_event=events.append,
        )

        self.assertEqual("the report after fixing the link", result.state.final_answer)
        self.assertEqual(2, len(chat.calls))
        first_step = result.state.round_steps[0]
        self.assertEqual("the report", first_step.progress)
        progress = [event for event in events if event.kind == "progress"]
        self.assertEqual(1, len(progress))
        self.assertEqual("the report", progress[0].content)
        self.assertEqual(first_step.progress_event_id, progress[0].event_id)
        self.assertEqual("not found", first_step.tool_calls[0].result.error)

    def test_view_page_is_regular_tool_work_even_with_answer_text(self):
        view_call = LLMToolCall(
            id="view-call",
            type="function",
            function=FunctionCall(name="view_page", arguments='{"page":"agents"}'),
        )
        chat = FakeChat([
            [answer("Let me check the page", calls=[view_call], finish="tool_calls")],
            [answer("the page is ready")],
        ])
        loop = AgentLoop(
            AgentRoundRunner(chat, {"view_page": lambda _: ToolResult(success=True, output="page content")}),
            max_iterations=3,
        )

        result = loop.run_turn([Message(role="user", content="Check the page")])

        self.assertEqual("the page is ready", result.state.final_answer)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual("Let me check the page", result.state.round_steps[0].thought)

    def test_run_turn_composes_page_tool_definitions_and_handlers_per_turn(self):
        page_call = LLMToolCall(
            id="page-call",
            type="function",
            function=FunctionCall(name="open_page", arguments='{"page":"settings"}'),
        )
        chat = FakeChat([[answer("Open settings", calls=[page_call], finish="tool_calls")]])
        navigation = bind_page_navigation_tools(
            None,
            OpenPageToolContext(tenant_id=1, user_id="u1", session_id="s1"),
        )
        current_page = bind_page_tools(
            None,
            PageToolContext(tenant_id=1, user_id="u1", session_id="s1"),
        )
        # Tools that need browser access are withheld; open_page remains available.
        runtime_sets = [navigation, current_page]
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2)

        result = loop.run_turn(
            [Message(role="user", content="Open settings")], runtime_tool_sets=runtime_sets,
        )

        self.assertEqual("Open settings", result.state.final_answer)
        self.assertEqual(1, len(chat.calls))
        self.assertEqual(["open_page"], [tool.function.name for tool in chat.calls[0][1].tools])
        self.assertEqual({}, loop.runner.tool_handlers)

    def test_runtime_page_tools_respect_read_only_registration(self):
        chat = FakeChat([[answer("ready")]])
        gate = StubPageGate()
        navigation = bind_page_navigation_tools(
            gate,
            OpenPageToolContext(tenant_id=1, user_id="u1", session_id="s1"),
        )
        current_page = bind_page_tools(
            gate,
            PageToolContext(tenant_id=1, user_id="u1", session_id="s1", read_only=True),
        )
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=1)

        loop.run_turn(
            [Message(role="user", content="Check settings")],
            runtime_tool_sets=[navigation, current_page],
        )

        names = [tool.function.name for tool in chat.calls[0][1].tools]
        self.assertEqual(["open_page", "view_page", "read_page", "select_tab"], names)
        self.assertNotIn("fill_page", current_page.handlers)

    def test_runtime_tool_collisions_fail_before_calling_the_model(self):
        navigation = bind_page_navigation_tools(
            None,
            OpenPageToolContext(tenant_id=1, user_id="u1", session_id="s1"),
        )
        for runner, options, sets in (
            (AgentRoundRunner(FakeChat([]), {"open_page": lambda _: ToolResult(success=True)}), None, [navigation]),
            (AgentRoundRunner(FakeChat([]), {}), Options(tools=[Tool(type="function", function=FunctionDef(name="open_page"))]), [navigation]),
            (AgentRoundRunner(FakeChat([]), {}), None, [navigation, navigation]),
        ):
            with self.subTest(options=options, tool_sets=len(sets)):
                with self.assertRaisesRegex(ValueError, "runtime tool names are already registered"):
                    AgentLoop(runner).run_turn(
                        [Message(role="user", content="Open settings")], options=options,
                        runtime_tool_sets=sets,
                    )
                self.assertEqual([], runner.chat.calls)

    def test_turn_returns_on_suspension_without_final_synthesis(self):
        suspension = {"prompt_id": "prompt-1"}
        chat = FakeChat([[answer("Waiting", calls=[llm_call()])]])
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _: ToolResult(success=False, suspend=suspension)},
        )
        state = AgentState()

        result = AgentLoop(runner, max_iterations=5).run_turn(
            [Message(role="user", content="Question")], state=state
        )

        self.assertEqual(RoundAction.SUSPENDED, result.last_round.action)
        self.assertIs(suspension, state.suspended)
        self.assertIsNotNone(state.suspended_step)
        self.assertEqual([], state.round_steps)
        self.assertEqual(1, len(chat.calls))

    def test_resume_replays_completed_calls_answers_blocked_call_then_continues(self):
        completed = AgentStep(
            iteration=0,
            thought="Previous round",
            tool_calls=[
                AgentToolCall(
                    id="old-call",
                    name="old_tool",
                    args={"q": "old"},
                    result=ToolResult(success=True, output="old observation"),
                )
            ],
        )
        already_done = AgentToolCall(
            id="done-call",
            name="first",
            args={"x": 1},
            result=ToolResult(success=True, output="first result"),
        )
        snapshot = RunSnapshot(
            query="Question",
            completed_steps=[completed],
            current_round=1,
            pending_round=PendingRound(
                step=AgentStep(iteration=1, thought="Waiting for approval", tool_calls=[already_done]),
                calls=[
                    PendingCall("done-call", "first", '{"x":1}'),
                    PendingCall("blocked-call", "approval", '{"x":2}', provider_metadata={"p": "m"}),
                    PendingCall("later-call", "search", '{"q":"next"}'),
                ],
                blocked_index=1,
            ),
        )
        chat = FakeChat([[answer("Done")]])
        later_calls = []
        resumed = []
        runner = AgentRoundRunner(
            chat,
            {"search": lambda args: later_calls.append(args) or ToolResult(success=True, output="later result")},
        )

        result = AgentLoop(runner, max_iterations=5).resume_turn(
            snapshot,
            [Message(role="system", content="system")],
            answered_call_id="blocked-call",
            answered_result=ToolResult(success=True, output="approved"),
            resume_blocked_tool=lambda call, result: (
                resumed.append((call.id, result.output))
                or ToolResult(success=True, output="approval consumed")
            ),
        )

        self.assertEqual("Done", result.state.final_answer)
        self.assertEqual([{"q": "next"}], later_calls)
        self.assertEqual(2, result.state.current_round)
        self.assertEqual([("blocked-call", "approved")], resumed)
        self.assertEqual("approval consumed", result.state.round_steps[1].tool_calls[1].result.output)
        sent = chat.calls[0][0]
        self.assertIn("old observation", [message.content for message in sent])
        self.assertIn("first result", [message.content for message in sent])
        self.assertIn("approval consumed", [message.content for message in sent])
        self.assertIn("later result", [message.content for message in sent])

    def test_resume_preserves_runtime_tool_sets_for_remaining_calls_and_next_round(self):
        class RuntimeToolSetStub:
            definitions = [Tool(type="function", function=FunctionDef(
                name="runtime_lookup",
                parameters={"type": "object", "properties": {"q": {"type": "string"}}},
            ))]

            def __init__(self, calls):
                self.handlers = {
                    "runtime_lookup": lambda args: calls.append(args)
                    or ToolResult(success=True, output="runtime result"),
                }

        snapshot = RunSnapshot(
            query="Question",
            pending_round=PendingRound(
                step=AgentStep(iteration=0),
                calls=[
                    PendingCall("blocked", "approval", "{}"),
                    PendingCall("runtime-call", "runtime_lookup", '{"q":"next"}'),
                ],
                blocked_index=0,
            ),
        )
        runtime_calls = []
        chat = FakeChat([[answer("Done")]])
        loop = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3)

        result = loop.resume_turn(
            snapshot,
            [Message(role="system", content="system")],
            answered_call_id="blocked",
            answered_result=ToolResult(success=True, output="approved"),
            runtime_tool_sets=[RuntimeToolSetStub(runtime_calls)],
        )

        self.assertEqual("Done", result.state.final_answer)
        self.assertEqual([{"q": "next"}], runtime_calls)
        self.assertIn("runtime result", [message.content for message in chat.calls[0][0]])
        self.assertIn("runtime_lookup", [tool.function.name for tool in chat.calls[0][1].tools])

    def test_resume_rejects_mismatched_answer_and_unsupported_collaboration_wait(self):
        snapshot = RunSnapshot(
            query="Question",
            pending_round=PendingRound(
                calls=[PendingCall("blocked", "approval", "{}")],
                blocked_index=0,
            ),
        )
        loop = AgentLoop(AgentRoundRunner(FakeChat([]), {}))

        with self.assertRaisesRegex(ValueError, "does not match blocked call"):
            loop.resume_turn(
                snapshot,
                [],
                answered_call_id="other",
                answered_result=ToolResult(success=True),
            )
        snapshot.collaboration_wait = True
        with self.assertRaisesRegex(ValueError, "require collaboration ownership"):
            loop.resume_turn(
                snapshot,
                [],
                answered_call_id="blocked",
                answered_result=ToolResult(success=True),
            )

    def test_resume_can_suspend_again_on_a_later_tool_call(self):
        next_suspension = {"prompt_id": "prompt-next"}
        snapshot = RunSnapshot(
            query="Question",
            pending_round=PendingRound(
                step=AgentStep(iteration=0, thought="Need approval"),
                calls=[
                    PendingCall("blocked", "approval", "{}"),
                    PendingCall("next", "review", '{"path":"a"}'),
                ],
                blocked_index=0,
            ),
        )
        loop = AgentLoop(
            AgentRoundRunner(
                FakeChat([]),
                {"review": lambda _: ToolResult(success=False, suspend=next_suspension)},
            )
        )

        result = loop.resume_turn(
            snapshot,
            [],
            answered_call_id="blocked",
            answered_result=ToolResult(success=True, output="approved"),
        )

        self.assertEqual(RoundAction.SUSPENDED, result.last_round.action)
        self.assertIs(next_suspension, result.state.suspended)
        self.assertEqual(1, result.state.suspension_snapshot.pending_round.blocked_index)
        self.assertEqual(1, len(result.state.suspension_snapshot.pending_round.step.tool_calls))
        self.assertEqual("approved", result.state.suspension_snapshot.pending_round.step.tool_calls[0].result.output)

    def test_iteration_budget_uses_text_only_final_synthesis(self):
        chat = FakeChat(
            [
                [answer("Looking", calls=[llm_call()])],
                [answer("<think>compose a brief answer</think>Summary of evidence")],
            ]
        )
        runner = AgentRoundRunner(
            chat, {"search": lambda _: ToolResult(success=True, output="evidence")}
        )
        original_options = Options(tools=[], tool_choice="auto", thinking=True)
        state = AgentState()
        result = AgentLoop(runner, max_iterations=1).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            options=original_options,
        )
        self.assertEqual("Summary of evidence", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(2, len(chat.calls))
        final_options = chat.calls[-1][1]
        self.assertEqual(FINAL_SYNTHESIS_NOTICE, final_options.runtime_notice)
        self.assertEqual([], final_options.tools)
        self.assertEqual("none", final_options.tool_choice)
        self.assertFalse(final_options.thinking)
        self.assertEqual("auto", original_options.tool_choice)
        self.assertTrue(original_options.thinking)
        self.assertEqual("", result.last_round.verdict.final_answer)

    def test_zero_budget_synthesizes_without_running_react(self):
        chat = FakeChat([[answer("Direct summary")]])
        state = AgentState()
        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
            [Message(role="user", content="Question")], state=state
        )
        self.assertEqual("Direct summary", state.final_answer)
        self.assertEqual([], state.round_steps)
        self.assertEqual(1, len(chat.calls))

    def test_truncated_final_synthesis_is_recorded_as_a_truncated_step(self):
        for finish_reason, truncated in (("length", True), ("max_tokens", True), ("stop", False)):
            with self.subTest(finish_reason=finish_reason):
                chat = FakeChat([[answer("Partial summary", finish=finish_reason)]])
                prior = AgentStep(
                    iteration=0,
                    tool_calls=[
                        AgentToolCall(
                            id="call_search",
                            name="search",
                            args={"query": "q"},
                            result=ToolResult(success=True, output="evidence"),
                        )
                    ],
                )
                state = AgentState(round_steps=[prior], current_round=1)
                events = []

                AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                    [Message(role="user", content="Question")],
                    state=state,
                    on_event=events.append,
                )

                self.assertEqual("Partial summary", state.final_answer)
                self.assertTrue(state.is_complete)
                self.assertEqual(1 + int(truncated), len(state.round_steps))
                self.assertIs(prior, state.round_steps[0])
                if truncated:
                    self.assertEqual(1, state.round_steps[1].iteration)
                    self.assertEqual("Partial summary", state.round_steps[1].thought)
                    self.assertTrue(state.round_steps[1].truncated)
                terminal = next(event for event in events if event.kind == "answer" and event.done)
                self.assertEqual(truncated, terminal.data.get("truncated", False))

    def test_empty_response_runtime_notice_reaches_only_retry_requests(self):
        chat = FakeChat([[answer()], [answer()], [answer("Recovered answer")]])
        state = AgentState()
        original_options = Options(runtime_notice="caller notice")

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            options=original_options,
        )

        self.assertEqual("Recovered answer", state.final_answer)
        self.assertEqual(3, len(chat.calls))
        self.assertEqual("caller notice", chat.calls[0][1].runtime_notice)
        self.assertEqual(
            "caller notice\n" + EMPTY_RESPONSE_RETRY_NOTICE,
            chat.calls[1][1].runtime_notice,
        )
        self.assertEqual(
            "caller notice\n" + EMPTY_RESPONSE_RETRY_NOTICE,
            chat.calls[2][1].runtime_notice,
        )
        self.assertEqual("caller notice", original_options.runtime_notice)

    def test_reused_agent_loop_resets_empty_response_retries_each_turn(self):
        chat = FakeChat([[answer()] for _ in range(6)])
        runner = AgentRoundRunner(chat, {})
        loop = AgentLoop(runner, max_iterations=2)

        first = loop.run_turn([Message(role="user", content="first")])
        second = loop.run_turn([Message(role="user", content="second")])

        self.assertEqual(STALLED_ANSWER_FALLBACK, first.state.final_answer)
        self.assertEqual(STALLED_ANSWER_FALLBACK, second.state.final_answer)
        self.assertEqual(6, len(chat.calls))
        for index in (0, 3):
            self.assertEqual("", chat.calls[index][1].runtime_notice)
        for index in (1, 2, 4, 5):
            self.assertEqual(EMPTY_RESPONSE_RETRY_NOTICE, chat.calls[index][1].runtime_notice)

    def test_steer_message_is_persisted_before_first_model_request(self):
        event = {
            "id": "steer-1",
            "content": "  use the latest prices\r\nwith citations  ",
            "mentioned_items": [{"type": "document", "id": "doc-1"}],
            "channel": "api",
        }

        class SteerSink:
            def __init__(self):
                self.pending = [event]
                self.persisted = []

            def poll_steer(self, session_id, message_id, last_offset, *, cancellation_event=None):
                self.poll_args = (session_id, message_id, last_offset)
                return list(self.pending), len(self.pending)

            def persist_steer_message(
                self, session_id, message_id, steer_id, content, mentioned_items, channel,
                *, cancellation_event=None,
            ):
                self.persisted.append(
                    (session_id, message_id, steer_id, content, mentioned_items, channel)
                )
                self.pending.clear()
                return "user-row-1"

        chat = FakeChat([[answer("Done")]])
        sink = SteerSink()
        events = []
        state = AgentState()
        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3).run_turn(
            [Message(role="user", content="Original question")],
            state=state,
            steer_sink=sink,
            session_id="session-1",
            message_id="message-1",
            on_event=events.append,
        )

        model_messages = chat.calls[0][0]
        injected = next(message for message in model_messages if "<steer_message>" in message.content)
        self.assertIn("use the latest prices\nwith citations", injected.content)
        self.assertIn(STEER_CONTINUATION_GUIDANCE, injected.content)
        self.assertEqual(
            [("session-1", "message-1", "steer-1", "use the latest prices\nwith citations", event["mentioned_items"], "api")],
            sink.persisted,
        )
        self.assertEqual(("session-1", "message-1", 0), sink.poll_args)
        self.assertEqual(["user-row-1"], state.round_steps[0].user_messages_before)
        self.assertTrue(any(item.kind == "user_message_injected" for item in events))
        self.assertEqual("Done", result.state.final_answer)

    def test_loop_end_steer_reopens_answer_once_past_iteration_cap(self):
        class SteerSink:
            def __init__(self):
                self.poll_count = 0
                self.pending = []

            def poll_steer(self, _session_id, _message_id, _last_offset, *, cancellation_event=None):
                self.poll_count += 1
                if self.poll_count == 2:
                    self.pending.append({"id": "late", "content": "include the new constraint"})
                return list(self.pending), len(self.pending)

            def persist_steer_message(
                self, _session_id, _message_id, steer_id, _content, _mentioned_items, _channel,
                *, cancellation_event=None,
            ):
                self.pending.clear()
                return "late-user-row"

        chat = FakeChat([[answer("Initial answer")], [answer("Revised answer")]])
        sink = SteerSink()
        state = AgentState()
        events = []
        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=1).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            steer_sink=sink,
            session_id="session-1",
            message_id="message-1",
            on_event=events.append,
        )

        self.assertEqual(1, sum(event.kind == "answer" and event.done for event in events))
        self.assertEqual("Revised answer", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertTrue(state.round_steps[0].intermediate_answer)
        self.assertEqual(1, state.current_round)
        self.assertEqual(2, len(chat.calls))
        self.assertIn("Initial answer", chat.calls[1][0][-2].content)
        self.assertIn("include the new constraint", chat.calls[1][0][-1].content)
        self.assertEqual(["late-user-row"], state.round_steps[1].user_messages_before)
        self.assertEqual(3, sink.poll_count)

    def test_steer_persistence_failure_does_not_leak_unstored_text(self):
        class SteerSink:
            def __init__(self):
                self.persist_attempts = 0

            def poll_steer(self, _session_id, _message_id, _last_offset, *, cancellation_event=None):
                return [{"id": "pending", "content": "do not lose this instruction"}], 1

            def persist_steer_message(
                self, _session_id, _message_id, _steer_id, _content, _mentioned_items, _channel,
                *, cancellation_event=None,
            ):
                self.persist_attempts += 1
                return ""

        chat = FakeChat([[answer("Answer")]])
        sink = SteerSink()
        state = AgentState()
        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2).run_turn(
            [Message(role="user", content="Question")], state=state, steer_sink=sink
        )

        self.assertEqual(2, sink.persist_attempts)
        self.assertFalse(any("<steer_message>" in message.content for message in chat.calls[0][0]))
        self.assertEqual([], state.pending_steer_messages)
        self.assertEqual("Answer", state.final_answer)

    def test_content_filter_does_not_trigger_loop_end_steer_poll(self):
        class SteerSink:
            def __init__(self):
                self.poll_count = 0

            def poll_steer(self, _session_id, _message_id, _last_offset, *, cancellation_event=None):
                self.poll_count += 1
                return [], 0

            def persist_steer_message(self, *_args):
                self.fail("content-filtered turns must not persist steer messages")

        chat = FakeChat([[answer("Blocked", finish="content_filter")]])
        sink = SteerSink()
        state = AgentState()
        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2).run_turn(
            [Message(role="user", content="Question")], state=state, steer_sink=sink
        )

        self.assertEqual(1, sink.poll_count)
        self.assertEqual(1, len(chat.calls))
        self.assertTrue(state.is_complete)

    def test_cancellation_before_round_skips_model_and_synthesis(self):
        chat = FakeChat([])
        cancellation = Event()
        cancellation.set()
        state = AgentState()
        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            cancellation_event=cancellation,
        )
        self.assertFalse(state.is_complete)
        self.assertIsNone(result.last_round)
        self.assertEqual([], chat.calls)

    def test_cancellation_with_prior_tool_calls_completes_without_synthesis(self):
        chat = FakeChat([])
        cancellation = Event()
        cancellation.set()
        state = AgentState(
            round_steps=[
                AgentStep(
                    iteration=0,
                    tool_calls=[
                        AgentToolCall(
                            id="call_search",
                            name="search",
                            args={"query": "q"},
                            result=ToolResult(success=True, output="source"),
                        )
                    ],
                )
            ]
        )

        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            cancellation_event=cancellation,
        )

        self.assertTrue(state.is_complete)
        self.assertEqual("", state.final_answer)
        self.assertIsNone(result.last_round)
        self.assertEqual([], chat.calls)

    def test_cancellation_during_stream_does_not_synthesize_or_complete(self):
        cancellation = Event()

        class CancellingChat(FakeChat):
            def chat_stream(self, messages, options=None, *, cancellation_event=None):
                self.calls.append((list(messages), options, cancellation_event))
                yield StreamResponse(response_type=ResponseType.ANSWER, content="partial")
                cancellation.set()
                yield StreamResponse(response_type=ResponseType.ERROR, content="cancelled", done=True)

        chat = CancellingChat([])
        state = AgentState()
        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=3).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            cancellation_event=cancellation,
        )

        self.assertEqual(RoundAction.CANCELLED, result.last_round.action)
        self.assertEqual(1, len(chat.calls))
        self.assertFalse(state.is_complete)
        self.assertEqual("", state.final_answer)
        self.assertEqual("partial", state.round_steps[0].thought)

    def test_cancellation_during_final_synthesis_does_not_complete_with_fallback(self):
        cancellation = Event()

        class CancellingSynthesisChat(FakeChat):
            def chat_stream(self, messages, options=None, *, cancellation_event=None):
                self.calls.append((list(messages), options, cancellation_event))
                if len(self.calls) == 1:
                    yield answer(calls=[llm_call()], finish="tool_calls")
                    return
                yield StreamResponse(
                    response_type=ResponseType.ANSWER,
                    content="partial summary",
                    usage=TokenUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10),
                )
                cancellation.set()
                yield StreamResponse(response_type=ResponseType.ERROR, content="cancelled", done=True)

        chat = CancellingSynthesisChat([])
        state = AgentState()
        events = []
        result = AgentLoop(
            AgentRoundRunner(chat, {"search": lambda _: ToolResult(success=True, output="source")}),
            max_iterations=1,
        ).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            on_event=events.append,
            cancellation_event=cancellation,
        )

        self.assertEqual(2, len(chat.calls))
        self.assertFalse(state.is_complete)
        self.assertEqual("", state.final_answer)
        self.assertEqual(10, state.turn_usage.total_tokens)
        partial = next(event for event in events if "partial summary" in event.content)
        self.assertFalse(partial.done)
        self.assertFalse(
            any(
                event.kind == "answer" and event.done
                for event in events[events.index(partial) + 1 :]
            )
        )
        self.assertEqual(RoundAction.CONTINUE, result.last_round.action)

    def test_synthesis_failure_sets_go_compatible_fallback_and_propagates(self):
        chat = FakeChat([RuntimeError("provider unavailable")])
        state = AgentState()
        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                [Message(role="user", content="Question")], state=state
            )
        self.assertTrue(state.is_complete)
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)

    def test_final_synthesis_rejects_protocol_artifact_without_retry(self):
        artifact = "authorized=false</arg_value:6124c78e>"
        chat = FakeChat(
            [
                [
                    StreamResponse(response_type=ResponseType.ANSWER, content=artifact),
                    StreamResponse(response_type=ResponseType.ANSWER, done=True, finish_reason="stop"),
                ],
                [answer("must not be requested")],
            ]
        )
        state = AgentState()
        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                [Message(role="user", content="Question")], state=state
            )
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)
        self.assertEqual(1, len(chat.calls))

    def test_final_synthesis_rejects_tool_calls_even_when_answer_text_is_present(self):
        runner = AgentRoundRunner(FakeChat([]), {})
        runner.collect_response = lambda *_args, **_kwargs: ChatResponse(
            content="This answer came with an unhandled tool call.",
            tool_calls=[
                LLMToolCall(
                    id="unexpected-tool-call",
                    function=FunctionCall(name="search", arguments="{}"),
                )
            ],
        )
        state = AgentState()

        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(runner, max_iterations=0).run_turn(
                [Message(role="user", content="Question")], state=state
            )

        self.assertTrue(state.is_complete)
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)

    def test_final_synthesis_resets_streamed_answer_when_rejecting_tool_calls(self):
        chat = FakeChat(
            [
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="partial answer",
                    ),
                    answer(" terminal answer", calls=[llm_call()]),
                ]
            ]
        )
        events = []
        state = AgentState()

        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                [Message(role="user", content="Question")],
                state=state,
                on_event=events.append,
            )

        answers = [event for event in events if event.kind == "answer"]
        resets = [event for event in events if event.kind == "answer_reset"]
        self.assertTrue(answers)
        self.assertEqual(1, len(resets))
        self.assertTrue(resets[0].reset_answer)
        self.assertEqual(answers[0].event_id, resets[0].event_id)
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)

    def test_final_synthesis_does_not_retry_transient_errors_and_keeps_failed_usage(self):
        usage = TokenUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12)
        chat = FakeChat(
            [
                [
                    StreamResponse(
                        response_type=ResponseType.ANSWER,
                        content="partial draft",
                        usage=usage,
                    ),
                    StreamResponse(
                        response_type=ResponseType.ERROR,
                        content="provider returned 503",
                        done=True,
                    ),
                ],
                [answer("must not be requested")],
            ]
        )
        state = AgentState()

        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
                [Message(role="user", content="Question")], state=state
            )

        self.assertEqual(1, len(chat.calls))
        self.assertEqual(12, state.turn_usage.total_tokens)
        self.assertEqual(10, state.turn_usage.prompt_tokens)
        self.assertEqual(2, state.turn_usage.completion_tokens)
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)

    def test_final_synthesis_emits_terminal_chunk_with_done_event(self):
        chat = FakeChat([[answer("Final synthesized answer.")]])
        events = []

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
            [Message(role="user", content="Question")], on_event=events.append
        )

        final_events = [event for event in events if event.kind == "answer"]
        self.assertEqual(1, len(final_events))
        self.assertEqual("Final synthesized answer.", final_events[0].content)
        self.assertTrue(final_events[0].done)

    def test_before_complete_runs_before_terminal_answer_event(self):
        chat = FakeChat([[answer("Persist me first.")]])
        sequence = []

        result = AgentLoop(AgentRoundRunner(chat, {}), max_iterations=0).run_turn(
            [Message(role="user", content="Question")],
            on_event=lambda event: sequence.append("terminal" if event.done else "chunk"),
            before_complete=lambda turn: sequence.append("persisted"),
        )

        self.assertTrue(result.state.is_complete)
        self.assertEqual("Persist me first.", result.state.final_answer)
        self.assertEqual("persisted", sequence[-2])
        self.assertEqual("terminal", sequence[-1])

    def test_llm_failure_after_tool_results_synthesizes_from_live_transcript(self):
        chat = FakeChat(
            [
                [answer("Searching", calls=[llm_call()])],
                RuntimeError("provider disconnected"),
                [answer("Summary from retrieved evidence")],
            ]
        )
        tool_calls = []
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _: tool_calls.append("search") or ToolResult(success=True, output="evidence")},
        )
        state = AgentState()

        result = AgentLoop(runner, max_iterations=5).run_turn(
            [Message(role="user", content="Question")], state=state
        )

        self.assertEqual("Summary from retrieved evidence", state.final_answer)
        self.assertTrue(state.is_complete)
        self.assertEqual(["search"], tool_calls)
        self.assertEqual(3, len(chat.calls))
        self.assertEqual(FINAL_SYNTHESIS_NOTICE, chat.calls[-1][1].runtime_notice)
        self.assertEqual(RoundAction.CONTINUE, result.last_round.action)

    def test_final_synthesis_has_independent_context_overflow_retry(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="user", content="x")]
        compactor = StubCompactor(
            settings,
            [CompactionResult(
                messages=compacted,
                summary="x",
                reason=CompactionReason.OVERFLOW,
                tokens_before=12_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=1,
            )],
        )
        controller = ContextWindowController(
            compactor, Estimator(), settings=settings, completion_budget=2_000
        )
        controller.overflow_recovered = True
        first = StreamResponse(
            response_type=ResponseType.ANSWER,
            content="partial",
            usage=TokenUsage(prompt_tokens=19_900, completion_tokens=1_000, total_tokens=20_900),
            done=True,
            finish_reason="length",
        )
        chat = FakeChat([[first], [answer("complete summary")]])
        state = AgentState()
        AgentLoop(AgentRoundRunner(chat, {}, context_controller=controller), max_iterations=0).run_turn(
            [Message(role="user", content="question " * 200)], state=state
        )

        self.assertEqual("complete summary", state.final_answer)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(CompactionReason.OVERFLOW, compactor.calls[0][1])
        self.assertEqual("system", chat.calls[1][0][0].role)
        self.assertIn("Source handling protocol", chat.calls[1][0][0].content)
        self.assertEqual("x", chat.calls[1][0][1].content)
        self.assertEqual(2_000, chat.calls[0][1].max_completion_tokens)
        self.assertEqual(20_900, state.turn_usage.total_tokens)

    def test_final_synthesis_bounds_large_tool_result_and_keeps_call_pair(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=8_192,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        controller = ContextWindowController(
            None, Estimator(), settings=settings, completion_budget=2_048
        )
        call = ToolCall(
            id="call-large",
            type="function",
            function=FunctionCall(name="large_search", arguments="{}"),
        )
        chat = FakeChat([[answer("Bounded answer.")]])
        messages = [
            Message(role="system", content="Use only evidence."),
            Message(role="user", content="Summarize the evidence."),
            Message(role="assistant", tool_calls=[call]),
            Message(
                role="tool",
                name="large_search",
                tool_call_id="call-large",
                content="synthetic evidence " * 10_000,
            ),
        ]

        state = AgentState()
        AgentLoop(
            AgentRoundRunner(chat, {}, context_controller=controller), max_iterations=0
        ).run_turn(messages, state=state)

        sent = chat.calls[0][0]
        assistant_call = next(message for message in sent if message.role == "assistant")
        tool_result = next(message for message in sent if message.role == "tool")
        self.assertEqual("call-large", assistant_call.tool_calls[0].id)
        self.assertEqual("call-large", tool_result.tool_call_id)
        self.assertIn("Tool result compacted", tool_result.content)
        self.assertLessEqual(
            controller.final_answer_input_tokens(sent, FINAL_SYNTHESIS_NOTICE)
            + chat.calls[0][1].max_completion_tokens
            + 4_096,
            settings.max_context_tokens,
        )
        self.assertEqual("Bounded answer.", state.final_answer)

    def test_final_synthesis_overflow_retry_keeps_partial_usage_without_total(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compactor = StubCompactor(
            settings,
            [CompactionResult(
                messages=[Message(role="user", content="short")],
                summary="short",
                reason=CompactionReason.OVERFLOW,
                tokens_before=12_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=1,
            )],
        )
        controller = ContextWindowController(
            compactor, Estimator(), settings=settings, completion_budget=2_000
        )
        first = StreamResponse(
            response_type=ResponseType.ANSWER,
            content="partial",
            usage=TokenUsage(prompt_tokens=19_900),
            done=True,
            finish_reason="length",
        )
        final = StreamResponse(
            response_type=ResponseType.ANSWER,
            content="complete summary",
            usage=TokenUsage(prompt_tokens=5, total_tokens=5),
            done=True,
            finish_reason="stop",
        )
        chat = FakeChat([[first], [final]])
        state = AgentState()

        AgentLoop(
            AgentRoundRunner(chat, {}, context_controller=controller),
            max_iterations=0,
        ).run_turn([Message(role="user", content="question " * 200)], state=state)

        self.assertEqual("complete summary", state.final_answer)
        self.assertEqual(19_905, state.turn_usage.prompt_tokens)
        self.assertEqual(5, state.turn_usage.total_tokens)

    def test_final_synthesis_stops_after_one_unsuccessful_overflow_retry(self):
        settings = CompactionSettings(
            enabled=True,
            max_context_tokens=20_000,
            reserve_tokens=1_000,
            keep_recent_tokens=1_000,
        ).normalize()
        compacted = [Message(role="user", content="x")]
        compactor = StubCompactor(
            settings,
            [CompactionResult(
                messages=compacted,
                summary="x",
                reason=CompactionReason.OVERFLOW,
                tokens_before=12_000,
                tokens_after=5_000,
                messages_before=3,
                messages_after=1,
            )],
        )
        controller = ContextWindowController(
            compactor, Estimator(), settings=settings, completion_budget=2_000
        )
        controller.overflow_recovered = True
        truncated = StreamResponse(
            response_type=ResponseType.ANSWER,
            content="partial",
            usage=TokenUsage(prompt_tokens=19_900, completion_tokens=1_000, total_tokens=20_900),
            done=True,
            finish_reason="length",
        )
        chat = FakeChat([[truncated], [truncated]])
        state = AgentState()
        with self.assertRaisesRegex(RuntimeError, "failed to synthesize"):
            AgentLoop(AgentRoundRunner(chat, {}, context_controller=controller), max_iterations=0).run_turn(
                [Message(role="user", content="question " * 200)], state=state
            )
        self.assertEqual(MAX_ITERATIONS_FALLBACK, state.final_answer)
        self.assertEqual(2, len(chat.calls))
        self.assertEqual(1, len(compactor.calls))

    def test_round_start_background_notice_is_replayed_with_ack_ids(self):
        notice = BackgroundDelivery(
            text="  build (sj_1) succeeded.  ",
            ack_ids=["sj_1"],
        )
        chat = FakeChat([[answer("Done")]])
        state = AgentState()

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            background_run=FakeBackgroundRun(round_start=[notice]),
        )

        injected = next(
            message
            for message in chat.calls[0][0]
            if "<background_notices>" in message.content
        )
        self.assertIn(
            "<background_notices>\nbuild (sj_1) succeeded.\n</background_notices>",
            injected.content,
        )
        self.assertEqual(
            [{
                "content": "<background_notices>\nbuild (sj_1) succeeded.\n</background_notices>",
                "ack_ids": ["sj_1"],
            }],
            state.round_steps[0].to_wire()["background_injections"],
        )
        self.assertEqual([], state.pending_background)

    def test_before_final_background_reminder_continues_the_turn(self):
        notice = BackgroundDelivery(
            text="Background work is still running: build (sj_2).",
            ack_ids=["sj_2"],
        )
        chat = FakeChat([[answer("First")], [answer("Second")]])
        state = AgentState()
        events = []

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=1).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            background_run=FakeBackgroundRun(before_final=[notice]),
            on_event=events.append,
        )

        self.assertEqual(2, len(chat.calls))
        self.assertIn("First", chat.calls[1][0][-2].content)
        self.assertIn("Background work is still running", chat.calls[1][0][-1].content)
        self.assertTrue(state.round_steps[0].intermediate_answer)
        self.assertEqual(
            [{"content": chat.calls[1][0][-1].content, "ack_ids": ["sj_2"]}],
            state.round_steps[1].to_wire()["background_injections"],
        )
        self.assertEqual("Second", state.final_answer)
        answer_events = [event for event in events if event.kind == "answer"]
        self.assertEqual(1, sum(event.done for event in answer_events))
        self.assertTrue(answer_events[-1].done)
        self.assertTrue(all(not event.done for event in answer_events[:-1]))

    def test_background_seen_ids_are_attached_to_the_tool_step(self):
        chat = FakeChat(
            [
                [answer("", calls=[llm_call()])],
                [answer("Done")],
            ]
        )
        state = AgentState()
        background = FakeBackgroundRun(seen_batches=[["sj_9"]])
        runner = AgentRoundRunner(
            chat,
            {"search": lambda _: ToolResult(success=True, output="found")},
        )

        AgentLoop(runner, max_iterations=3).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            background_run=background,
        )

        self.assertEqual(["sj_9"], state.round_steps[0].background_seen_ids)
        self.assertEqual([], state.round_steps[1].background_seen_ids)

    def test_empty_answer_retry_preserves_pending_background_acknowledgements(self):
        chat = FakeChat([[answer()], [answer("Recovered")]])
        background = FakeBackgroundRun(
            round_start=[BackgroundDelivery(text="build complete", ack_ids=["sj_3"])],
        )
        state = AgentState()

        AgentLoop(AgentRoundRunner(chat, {}), max_iterations=2).run_turn(
            [Message(role="user", content="Question")],
            state=state,
            background_run=background,
        )

        self.assertEqual("Recovered", state.final_answer)
        self.assertEqual(1, len(state.round_steps))
        self.assertEqual(["sj_3"], state.round_steps[0].background_injections[0].ack_ids)


if __name__ == "__main__":
    unittest.main()
