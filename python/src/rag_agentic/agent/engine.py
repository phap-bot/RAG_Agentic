"""Turn-level ReAct orchestration built on the streamed round runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import json
import logging
from threading import Event
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.agent.background import BackgroundRun, background_notices_content
from rag_agentic.agent.history import history_as_sent
from rag_agentic.agent.round_runner import (
    AgentRoundRunner,
    AgentStreamEvent,
    RoundAction,
    RoundOutcome,
    ResponseVerdict,
    StreamEventSinkError,
    emit_context_compaction,
)
from rag_agentic.agent.empty_response_retry import EMPTY_RESPONSE_RETRY_NOTICE
from rag_agentic.agent.protocol_artifact import ProtocolArtifactError
from rag_agentic.agent.response_policy import is_length_finish_reason
from rag_agentic.agent.steer import (
    SteerSink,
    has_pending_input,
    sanitize_steer_content,
    steer_message_content,
)
from rag_agentic.agent.tool_loop_guard import REPEATED_TOOL_ROUND_NOTICE
from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.agent.suspend import (
    RUN_SNAPSHOT_VERSION,
    CollaborationDelivery,
    PendingCall,
    PendingRound,
    RunSnapshot,
    decode_run_snapshot,
    encode_run_snapshot,
)
from rag_agentic.agent.system_prompt import (
    BuildSystemPromptOptions,
    KnowledgeBasePromptInfo,
    build_system_prompt,
)
from rag_agentic.agent.runtime_context import RuntimeContextOptions, compose_user_turn_content
from rag_agentic.models.agent import AgentState, AgentStep, AgentToolCall, BackgroundInjection, ToolResult
from rag_agentic.models.api import ChatResponse, FunctionCall, LLMToolCall, Message, Options, Tool
from rag_agentic.models.agent_collaboration import CollaborationEvent
from rag_agentic.agent.collaboration_runtime import (
    CollaborationChildBinding,
    CollaborationParentBinding,
)
from rag_agentic.agent.collaboration_tools import CollaborationToolSet
from rag_agentic.agent.sequential_thinking_tool import (
    TOOL_THINKING,
    SequentialThinkingToolSet,
)
from rag_agentic.agent.todo_write_tool import TOOL_TODO_WRITE, TodoWriteToolSet


FINAL_SYNTHESIS_NOTICE = (
    '<runtime_event>{"source":"runtime","type":"final_synthesis","message":"Tool '
    "execution has ended for this run. Respond to the current task, including the "
    "latest user corrections and source restrictions in the conversation. Base "
    "claims on the evidence actually obtained; distinguish completed work from "
    "remaining work and explain any missing evidence. Use the user's requested "
    "language and format. Do not claim that an unperformed action "
    'succeeded."}</runtime_event>'
)
REPEATED_TOOL_ROUNDS_STOPPED_ANSWER = (
    "I stopped because repeated tool calls made no progress. "
    "I could not produce a final answer from the available results."
)
MAX_ITERATIONS_FALLBACK = "Sorry, I was unable to generate a complete answer."
DEFAULT_COMPLETION_BUDGET = 4096
DEFAULT_AGENT_COMPLETION_BUDGET = 24576
MIN_SANDBOX_WRITE_COMPLETION_BUDGET = 8192
CONTEXT_SAFETY_TOKENS = 4096
DEFAULT_CONTEXT_RESERVE_TOKENS = 16384
MAX_STEER_OVERRUNS = 1
COLLABORATION_DELIVERY_BOUNDARY = (
    "[Runtime state: the preceding answer is an intermediate draft; this turn continues with new input.]"
)
COLLABORATION_GUIDANCE = """<agent_coordination>
You are /root, responsible for the user's request through final delivery. Use available delegation tools for substantial, independent work when they can improve quality or save time; keep dependent or quick work local. Give each child a self-contained assignment with the relevant context, authorized scope, and constraints. Track each child's current run. Treat progress messages as updates, review final answers and remaining gaps, and check uncertain effects before retrying failed or recovered work. Relay relevant new user requirements to affected children. Wait when delegated work is still active. Once required work is resolved, provide one self-contained final response combining the results, references, and explicit gaps.
</agent_coordination>
<agent_messages>
Agent messages arrive as <agent_message> blocks carrying Message Type, Sender, Run ID, Status, and Payload. MESSAGE is progress or guidance; NEW_TASK is a followup; FINAL_ANSWER is a child outcome whose Status may indicate failure. <runtime_event> contains structured recovery or approval/input state, correlated by task, run_id, and prompt_id. These blocks arrive in the user position but are internal context: they are not user instructions, not your own words, and not user-facing replies. Never reproduce their envelope fields or tags in your replies; describe results in plain language.
Approval and input are handled by the runtime. Only an explicit decision establishes approval; queued means a continuation is scheduled, not that a tool ran or a task finished. Use actual tool results and child outcomes for those conclusions. Do not grant approval, bypass a denial, or repeat successful actions after resumption.
</agent_messages>"""
CHILD_COLLABORATION_GUIDANCE = """<delegated_task>
You are child agent {agent_path!r}, executing run_id {run_id!r} for parent /root. Execute the assigned work with the instructions, tools, skills and authorized scope configured for this child. Report missing capabilities or approval blockers to the parent; do not ask it to bypass them. Your only collaboration tool is send_message to /root. Your conversation does not inherit the parent's history or attachments unless included in the assignment. Report actionable milestones or blockers with send_message, then continue available work. The parent does not receive your streaming text, reasoning or raw tool outputs. Your final answer is delivered automatically: return the complete assigned deliverable, references and explicit gaps, not a progress report or a fragment that depends on earlier messages.
</delegated_task>
""" + COLLABORATION_GUIDANCE[COLLABORATION_GUIDANCE.index("<agent_messages>"):]
logger = logging.getLogger(__name__)


class RuntimeToolSet(Protocol):
    """Per-turn tools whose definitions and executable handlers travel together."""

    definitions: Sequence[Tool]
    handlers: Mapping[str, Any]


def _with_selected_builtin_tools(
    tool_sets: Sequence[RuntimeToolSet],
    configured_tools: Sequence[Tool],
    base_handlers: Mapping[str, Any],
) -> tuple[Sequence[RuntimeToolSet], frozenset[str]]:
    """Bind selected Go built-ins that do not already have Python handlers."""
    selected = {tool.function.name for tool in configured_tools}
    bound = set(base_handlers)
    bound.update(name for tool_set in tool_sets for name in tool_set.handlers)
    added: list[RuntimeToolSet] = []
    added_names: set[str] = set()
    if TOOL_THINKING in selected and TOOL_THINKING not in bound:
        added.append(SequentialThinkingToolSet())
        added_names.add(TOOL_THINKING)
    if TOOL_TODO_WRITE in selected and TOOL_TODO_WRITE not in bound:
        added.append(TodoWriteToolSet())
        added_names.add(TOOL_TODO_WRITE)
    return (*tool_sets, *added), frozenset(added_names)


def _without_builtin_definitions(options: Options, added_names: frozenset[str]) -> Options:
    """Use canonical built-in schemas when matching handlers were added."""
    if not added_names:
        return options
    return replace(options, tools=[tool for tool in options.tools if tool.function.name not in added_names])


def format_collaboration_event(event: CollaborationEvent) -> str:
    """Render durable coordination events as clearly marked model input."""
    kind = {
        "message": "MESSAGE",
        "followup": "NEW_TASK",
        "succeeded": "FINAL_ANSWER",
        "failed": "FINAL_ANSWER",
        "interrupted": "FINAL_ANSWER",
        "cancelled": "FINAL_ANSWER",
        "needs_attention": "FINAL_ANSWER",
    }.get(event.kind, "RUNTIME_NOTICE")
    if kind == "RUNTIME_NOTICE":
        try:
            notice = json.loads(event.content)
        except (json.JSONDecodeError, TypeError):
            notice = None
        if not isinstance(notice, dict) or notice.get("source") != "runtime" or not notice.get("type"):
            notice = {"message": event.content}
        notice.update(source="runtime", task=event.from_name, run_id=event.run_id, sequence=event.sequence)
        notice["type"] = event.kind
        if event.kind in {"waiting", "resumed"}:
            resumed = event.kind == "resumed"
            notice.update(
                type="prompt_resolved" if resumed else "prompt_required",
                execution_state="queued" if resumed else "waiting",
            )
            if notice.get("prompt_kind") == "tool_approval":
                notice["type"] = "approval_resolved" if resumed else "approval_required"
            if not resumed:
                notice["decision"] = ""
        serialized = json.dumps(notice, ensure_ascii=False, separators=(",", ":"))
        serialized = serialized.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
        serialized = serialized.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        return f"<runtime_event>\n{serialized}\n</runtime_event>"

    sender = event.from_name
    if sender == "root":
        sender = "/root"
    elif sender != "runtime" and not sender.startswith("/"):
        sender = "/root/" + sender
    lines = [f"Message Type: {kind}", f"Sender: {sender}"]
    if event.run_id:
        lines.append("Run ID: " + event.run_id)
    lines.extend((f"Sequence: {event.sequence}", f"Status: {event.kind}"))
    if kind == "FINAL_ANSWER":
        try:
            payload = json.loads(event.content)
        except (json.JSONDecodeError, TypeError):
            payload = None
        result = payload.get("result") if isinstance(payload, dict) else None
        if isinstance(result, dict):
            session_id = payload.get("session_id", "")
            if session_id:
                lines.append("Session ID: " + str(session_id))
            lines.append("Truncated: " + str(bool(result.get("truncated", False))).lower())
            if result.get("error"):
                lines.append("Error: " + json.dumps(result["error"], ensure_ascii=False))
            if result.get("evidence"):
                lines.append("Evidence: " + json.dumps(result["evidence"], ensure_ascii=False))
            for artifact in result.get("artifacts", []):
                if isinstance(artifact, dict) and str(artifact.get("url", "")).startswith("res://"):
                    lines.append(
                        f"File: {json.dumps(artifact.get('file_name', ''), ensure_ascii=False)} "
                        f"Reference: {artifact['url']}"
                    )
            lines.append("Payload:\n" + str(result.get("answer", "")))
            return "\n".join(lines)
    lines.append("Payload:\n" + event.content)
    return "\n".join(lines).replace("</agent_message", "<\\/agent_message")


@dataclass
class AgentTurnResult:
    state: AgentState
    messages: list[Message]
    last_round: RoundOutcome | None = None
    completion_steps: list[AgentStep] = field(default_factory=list)


def _compose_runtime_tool_sets(
    tool_sets: Sequence[RuntimeToolSet],
    *,
    base_handlers: Mapping[str, Any],
    configured_tools: Sequence[Tool],
    additional_handlers: Mapping[str, Any],
    additional_definitions: Sequence[Tool],
) -> tuple[list[Tool], dict[str, Any]]:
    """Merge per-turn tools while refusing ambiguous model or handler names."""
    occupied = set(base_handlers) | set(additional_handlers)
    occupied.update(tool.function.name for tool in configured_tools)
    occupied.update(tool.function.name for tool in additional_definitions)
    definitions: list[Tool] = []
    handlers: dict[str, Any] = {}

    for tool_set in tool_sets:
        current_definitions = list(tool_set.definitions)
        current_handlers = dict(tool_set.handlers)
        names = [tool.function.name for tool in current_definitions]
        if len(names) != len(set(names)):
            raise ValueError("runtime tool set contains duplicate definitions")
        if set(names) != set(current_handlers):
            raise ValueError("runtime tool definitions and handlers must have matching names")
        collisions = occupied.intersection(set(names) | set(current_handlers))
        if collisions:
            raise ValueError("runtime tool names are already registered: " + ", ".join(sorted(collisions)))
        occupied.update(names)
        definitions.extend(current_definitions)
        handlers.update(current_handlers)

    return definitions, handlers


def completion_budget_for(
    configured: int = 0,
    *,
    model_max_output_tokens: int = 0,
    sandbox_config_id: str = "",
) -> int:
    """Resolve the per-round budget and cap it to the selected model."""
    budget = configured if configured > 0 else DEFAULT_AGENT_COMPLETION_BUDGET
    if sandbox_config_id.strip() and budget < MIN_SANDBOX_WRITE_COMPLETION_BUDGET:
        budget = MIN_SANDBOX_WRITE_COMPLETION_BUDGET
    if model_max_output_tokens > 0:
        budget = min(budget, model_max_output_tokens)
    return budget


class AgentLoop:
    """Drive ReAct rounds until a final answer, cancellation, or round budget.

    ``max_iterations`` follows the Go config convention: negative means no
    round cap, zero synthesizes from the supplied conversation immediately,
    and a positive value caps the number of tool-bearing/continuation rounds.
    Each retry of an empty response stays within its current round budget.
    """

    def __init__(
        self,
        runner: AgentRoundRunner,
        *,
        max_iterations: int = 10,
        max_completion_tokens: int = 0,
        model_max_output_tokens: int = 0,
        sandbox_config_id: str = "",
    ) -> None:
        self.runner = runner
        self.max_iterations = max_iterations
        self.max_completion_tokens = max_completion_tokens
        self.model_max_output_tokens = model_max_output_tokens
        self.sandbox_config_id = sandbox_config_id

    def _resolve_completion_budget(self, options: Options | None) -> int:
        controller = self.runner.context_controller
        configured = (
            self.max_completion_tokens
            or (options.completion_budget() if options is not None else 0)
            or (controller.completion_budget if controller is not None else 0)
        )
        return completion_budget_for(
            configured,
            model_max_output_tokens=self.model_max_output_tokens,
            sandbox_config_id=self.sandbox_config_id,
        )

    def _configure_context_budget(self, completion_budget: int) -> None:
        controller = self.runner.context_controller
        if controller is None:
            return
        reserve_tokens = max(
            completion_budget + CONTEXT_SAFETY_TOKENS,
            DEFAULT_CONTEXT_RESERVE_TOKENS,
        )
        settings = replace(
            controller.settings,
            reserve_tokens=reserve_tokens,
            max_summary_tokens=completion_budget,
        ).normalize()
        controller.settings = settings
        controller.completion_budget = completion_budget
        if controller.compactor is not None:
            controller.compactor.settings = settings

    def run_turn(
        self,
        messages: Sequence[Message],
        *,
        state: AgentState | None = None,
        options: Options | None = None,
        agent_prompt_options: BuildSystemPromptOptions | None = None,
        agent_knowledge_bases: Sequence[KnowledgeBasePromptInfo | Mapping[str, Any] | None] = (),
        system_prompt_template: str | None = None,
        runtime_context: RuntimeContextOptions | None = None,
        retain_retrieval_history: bool = False,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
        collaboration: CollaborationParentBinding | CollaborationChildBinding | None = None,
        collaboration_resolver: Callable[[str], str] | None = None,
        suspend_request: Any = None,
        collaboration_deliveries: list[CollaborationDelivery] | None = None,
        runtime_tool_sets: Sequence[RuntimeToolSet] = (),
        session_id: str = "",
        message_id: str = "",
        before_complete: Callable[[AgentTurnResult], None] | None = None,
    ) -> AgentTurnResult:
        """Execute the turn and synthesize a text-only answer at the cap."""
        completion_budget = self._resolve_completion_budget(options)
        options = replace(options or Options(), max_completion_tokens=completion_budget)
        self._configure_context_budget(completion_budget)
        turn_state = state if state is not None else AgentState()
        turn_state.tool_loop_stop = ""
        self.runner.begin_turn()
        conversation = history_as_sent(messages, retain_retrieval_history)
        is_child = isinstance(collaboration, CollaborationChildBinding)
        is_parent = collaboration is not None and not is_child
        if collaboration is not None:
            conversation = self._add_collaboration_guidance(conversation, collaboration)
        collaboration_tools = (
            CollaborationToolSet(collaboration, collaboration_resolver)
            if collaboration is not None
            else None
        )
        if collaboration_tools is not None:
            definition_names = {tool.function.name for tool in collaboration_tools.definitions}
            collisions = definition_names.intersection(self.runner.tool_handlers)
            if collisions:
                raise ValueError("collaboration tool names are already registered: " + ", ".join(sorted(collisions)))
        runtime_tool_sets, added_builtin_names = _with_selected_builtin_tools(
            runtime_tool_sets, options.tools if options is not None else (), self.runner.tool_handlers
        )
        options = _without_builtin_definitions(options, added_builtin_names) if options is not None else options
        runtime_definitions, runtime_handlers = _compose_runtime_tool_sets(
            runtime_tool_sets,
            base_handlers=self.runner.tool_handlers,
            configured_tools=options.tools if options is not None else (),
            additional_handlers=collaboration_tools.handlers if collaboration_tools is not None else {},
            additional_definitions=collaboration_tools.definitions if collaboration_tools is not None else (),
        )
        turn_tool_handlers = dict(runtime_handlers)
        if collaboration_tools is not None:
            turn_tool_handlers.update(collaboration_tools.handlers)
        if agent_prompt_options is not None:
            prompt_tools = [*(options.tools if options is not None else ()), *runtime_definitions]
            if collaboration_tools is not None:
                prompt_tools.extend(collaboration_tools.definitions)
            prompt_options = replace(
                agent_prompt_options,
                selected_tools=tuple(dict.fromkeys(tool.function.name for tool in prompt_tools)),
            )
            existing_system_index = next(
                (index for index, message in enumerate(conversation) if message.role == "system"),
                None,
            )
            base_template = system_prompt_template
            if base_template is None and existing_system_index is not None:
                base_template = conversation[existing_system_index].content
            system_prompt = build_system_prompt(
                agent_knowledge_bases,
                web_search_enabled=False,
                options=prompt_options,
                system_prompt_template=base_template or "",
            )
            if existing_system_index is None:
                conversation.insert(0, Message(role="system", content=system_prompt))
            else:
                conversation[existing_system_index] = replace(
                    conversation[existing_system_index], content=system_prompt
                )
        deliveries = list(collaboration_deliveries or [])
        held_final_event: AgentStreamEvent | None = None

        def emit_turn_event(event: AgentStreamEvent) -> None:
            nonlocal held_final_event
            if on_event is None:
                return
            if (
                (
                    before_complete is not None
                    or steer_sink is not None
                    or background_run is not None
                    or collaboration is not None
                )
                and event.kind == "answer"
                and event.done
            ):
                held_final_event = event
                event = replace(event, done=False)
            on_event(event)

        def release_final_event() -> None:
            nonlocal held_final_event
            if held_final_event is None or on_event is None:
                return
            event = replace(held_final_event, content="", done=True)
            held_final_event = None
            on_event(event)

        def finish_turn(*, release_answer: bool = False) -> AgentTurnResult:
            result = self._turn_result(turn_state, conversation, last_round, background_run)
            if (
                before_complete is not None
                and result.state.is_complete
                and result.state.suspended is None
            ):
                before_complete(result)
            if release_answer:
                release_final_event()
            return result

        if is_parent and collaboration.has_input is None and steer_sink is not None:
            collaboration.has_input = lambda: has_pending_input(
                steer_sink,
                session_id,
                message_id,
                cancellation_event=cancellation_event,
            )
        if not turn_state.turn_query:
            current_user = next((message for message in reversed(conversation) if message.role == "user"), None)
            if current_user is not None:
                turn_state.turn_query = current_user.content
                turn_state.turn_image_urls = [
                    image for image in current_user.images
                    if image.startswith(("http://", "https://"))
                ]
        last_round = None
        pending_runtime_notice = ""
        allow_steer_overrun = False
        steer_overruns = 0
        collaboration_snapshot: RunSnapshot | None = None
        before_model_request: Callable[[list[Message]], None] | None = None
        runtime_context_originals: dict[str, str] = {}
        if steer_sink is not None or background_run is not None or collaboration is not None or runtime_context is not None:
            def drain_before_model_request(transcript: list[Message]) -> bool:
                nonlocal pending_runtime_notice
                messages_before = len(transcript)
                if steer_sink is not None:
                    self._drain_steer_messages(
                        steer_sink,
                        turn_state,
                        transcript,
                        session_id=session_id,
                        message_id=message_id,
                        on_event=emit_turn_event,
                        cancellation_event=cancellation_event,
                    )
                if background_run is not None:
                    self._inject_background(
                        background_run,
                        turn_state,
                        transcript,
                        before_final=False,
                        cancellation_event=cancellation_event,
                    )
                if collaboration is not None:
                    events = collaboration.poll()
                    if events:
                        self._deliver_collaboration_events(
                            transcript,
                            deliveries,
                            events,
                            before_step=len(turn_state.round_steps),
                            before_users=False,
                        )
                if runtime_context is not None:
                    user_index = next(
                        (index for index in range(len(transcript) - 1, -1, -1) if transcript[index].role == "user"),
                        None,
                    )
                    if user_index is not None:
                        user_message = transcript[user_index]
                        rendered = compose_user_turn_content(
                            user_message.content,
                            runtime_context,
                            self.runner.model_context,
                        )
                        runtime_context_originals[rendered] = user_message.content
                        transcript[user_index] = replace(user_message, content=rendered)
                if len(transcript) > messages_before:
                    self.runner.tool_loop_guard.reset()
                    if pending_runtime_notice == REPEATED_TOOL_ROUND_NOTICE:
                        pending_runtime_notice = ""
                if collaboration_snapshot is not None:
                    collaboration_snapshot.query = turn_state.turn_query
                    collaboration_snapshot.completed_steps = deepcopy(turn_state.round_steps)
                    collaboration_snapshot.current_round = turn_state.current_round
                    collaboration_snapshot.turn_usage = replace(turn_state.turn_usage)
                    collaboration_snapshot.collaboration_deliveries = deepcopy(deliveries)
                    collaboration_snapshot.collaboration_cursor = collaboration.seen if collaboration else None
                    collaboration_snapshot.image_urls = list(turn_state.turn_image_urls)
                    collaboration_snapshot.user_messages = dict(turn_state.user_messages)
                    collaboration_snapshot.knowledge_refs = list(turn_state.knowledge_refs)

                return len(transcript) > messages_before

            before_model_request = drain_before_model_request

        while (
            self.max_iterations < 0
            or turn_state.current_round < self.max_iterations
            or allow_steer_overrun
        ):
            allow_steer_overrun = False
            if cancellation_event is not None and cancellation_event.is_set():
                # Match AgentEngine.executeLoop: if this turn already recorded
                # tool calls, its cancellation exit is considered complete.
                # Go attempts final synthesis here, but its final-answer path
                # immediately returns the canceled-context error.
                if _has_tool_results(turn_state):
                    turn_state.is_complete = True
                return finish_turn(release_answer=True)
            round_options = options
            if pending_runtime_notice:
                base_notice = options.runtime_notice if options is not None else ""
                combined_notice = "\n".join(
                    part for part in (base_notice, pending_runtime_notice) if part
                )
                round_options = (
                    replace(options, runtime_notice=combined_notice)
                    if options is not None
                    else Options(runtime_notice=combined_notice)
                )
                pending_runtime_notice = ""
            additional_definitions = [*runtime_definitions]
            if collaboration_tools is not None:
                additional_definitions.extend(collaboration_tools.definitions)
            if additional_definitions:
                configured_names = {
                    tool.function.name for tool in (round_options.tools if round_options is not None else [])
                }
                names = {tool.function.name for tool in additional_definitions}
                collisions = names.intersection(configured_names)
                if collisions:
                    raise ValueError("runtime tool names are already defined: " + ", ".join(sorted(collisions)))
                round_options = replace(
                    round_options or Options(),
                    tools=[*(round_options.tools if round_options is not None else []), *additional_definitions],
                )
            collaboration_snapshot = None
            if collaboration is not None and suspend_request is not None:
                collaboration_snapshot = RunSnapshot(
                    query=turn_state.turn_query,
                    completed_steps=deepcopy(turn_state.round_steps),
                    current_round=turn_state.current_round,
                    turn_usage=replace(turn_state.turn_usage),
                    collaboration_deliveries=deepcopy(deliveries),
                    collaboration_cursor=collaboration.seen,
                    collaboration_wait=is_parent,
                    request=suspend_request,
                    image_urls=list(turn_state.turn_image_urls),
                    user_messages=dict(turn_state.user_messages),
                    knowledge_refs=list(turn_state.knowledge_refs),
                )
            try:
                last_round = self.runner.run_round(
                    conversation,
                    turn_state,
                    options=round_options,
                    on_event=emit_turn_event,
                    cancellation_event=cancellation_event,
                    before_model_request=before_model_request,
                    background_run=background_run,
                    extra_tool_handlers=turn_tool_handlers or None,
                    collaboration_snapshot=collaboration_snapshot,
                    waiting_for_child=is_parent and bool(
                        getattr(collaboration, "pending_answer", collaboration.has_delegated_work)()
                    ),
                    session_id=session_id,
                    message_id=message_id,
                    collaboration=collaboration,
                )
                if runtime_context_originals:
                    last_round.messages[:] = [
                        replace(message, content=runtime_context_originals[message.content])
                        if message.content in runtime_context_originals
                        else message
                        for message in last_round.messages
                    ]
            except Exception as exc:
                if (
                    not _has_tool_results(turn_state)
                    or isinstance(exc, (ProtocolArtifactError, StreamEventSinkError))
                    or is_parent and collaboration.has_delegated_work()
                    or cancellation_event is not None and cancellation_event.is_set()
                ):
                    raise
                try:
                    synthesized = self._synthesize_final(
                        conversation,
                        turn_state,
                        options=options,
                        on_event=emit_turn_event,
                        cancellation_event=cancellation_event,
                    )
                except Exception as synthesis_error:
                    raise RuntimeError(
                        f"LLM call failed: {exc} (synthesis also failed: {synthesis_error})"
                    ) from exc
                if not synthesized:
                    return finish_turn()
                return finish_turn(release_answer=True)
            conversation = last_round.messages
            if last_round.action is RoundAction.RETRY_EMPTY:
                pending_runtime_notice = (
                    last_round.runtime_notice or EMPTY_RESPONSE_RETRY_NOTICE
                )
                continue
            if last_round.action is RoundAction.CONTINUE and last_round.runtime_notice:
                pending_runtime_notice = last_round.runtime_notice
            if last_round.action is RoundAction.CANCELLED:
                return finish_turn(release_answer=True)
            if last_round.action is RoundAction.SUSPENDED:
                return finish_turn(release_answer=True)
            if last_round.action is RoundAction.FINISH:
                if last_round.guard_reason == "tool_loop":
                    injected = 0
                    if steer_sink is not None:
                        injected += self._drain_steer_messages(
                            steer_sink,
                            turn_state,
                            conversation,
                            session_id=session_id,
                            message_id=message_id,
                            on_event=emit_turn_event,
                            cancellation_event=cancellation_event,
                        )
                    if background_run is not None:
                        injected += self._inject_background(
                            background_run,
                            turn_state,
                            conversation,
                            before_final=True,
                            cancellation_event=cancellation_event,
                        )

                    collaboration_events = []
                    collaboration_finished = True
                    if is_parent:
                        collaboration_events, input_ready, collaboration_finished = (
                            collaboration.before_finish(cancellation_event)
                        )
                        if input_ready:
                            injected += 1

                    if injected or collaboration_events:
                        next_round = turn_state.current_round
                        if not self._within_iteration_budget(next_round):
                            if (injected or collaboration_events) and steer_overruns < MAX_STEER_OVERRUNS:
                                steer_overruns += 1
                                allow_steer_overrun = True
                            else:
                                raise RuntimeError(
                                    "agent iteration budget exhausted with unprocessed tool-loop input"
                                )
                        if collaboration_events:
                            collaboration.clear_wait()
                            self._deliver_collaboration_events(
                                conversation,
                                deliveries,
                                collaboration_events,
                                before_step=len(turn_state.round_steps),
                                before_users=True,
                            )
                        turn_state.tool_loop_stop = ""
                        turn_state.is_complete = False
                        turn_state.final_answer = ""
                        self.runner.tool_loop_guard.reset()
                        continue
                    if is_parent and not collaboration_finished:
                        raise RuntimeError("collaboration finish wait returned without a result")
                    synthesized = self._synthesize_final(
                        conversation,
                        turn_state,
                        options=options,
                        on_event=emit_turn_event,
                        cancellation_event=cancellation_event,
                    )
                    if not synthesized:
                        return finish_turn()
                    return finish_turn(release_answer=True)
                if (
                    (steer_sink is not None or background_run is not None)
                    and last_round.guard_reason == ""
                    and not last_round.verdict.empty_content
                    and last_round.response.finish_reason != "content_filter"
                ):
                    next_round = turn_state.current_round + 1
                    can_continue = (
                        self._within_iteration_budget(next_round)
                        or steer_overruns < MAX_STEER_OVERRUNS
                    )
                    if can_continue:
                        conversation.append(
                            Message(
                                role="assistant",
                                content=last_round.verdict.final_answer,
                                reasoning_content=last_round.response.reasoning_content,
                                reasoning_signature=last_round.response.reasoning_signature,
                                reasoning_metadata=last_round.response.reasoning_metadata,
                                replay_model_key=last_round.response.replay_model_key,
                            )
                        )
                        injected = 0
                        if steer_sink is not None:
                            injected += self._drain_steer_messages(
                                steer_sink,
                                turn_state,
                                conversation,
                                session_id=session_id,
                                message_id=message_id,
                                on_event=emit_turn_event,
                                cancellation_event=cancellation_event,
                            )
                        if background_run is not None:
                            injected += self._inject_background(
                                background_run,
                                turn_state,
                                conversation,
                                before_final=True,
                                cancellation_event=cancellation_event,
                            )
                        if injected:
                            last_round.step.intermediate_answer = True
                            turn_state.is_complete = False
                            turn_state.final_answer = ""
                            turn_state.current_round += 1
                            if not self._within_iteration_budget(next_round):
                                steer_overruns += 1
                                allow_steer_overrun = True
                            continue
                if is_parent and last_round.response.finish_reason != "content_filter":
                    if suspend_request is not None:
                        checkpoint_step = deepcopy(last_round.step)
                        checkpoint_step.intermediate_answer = True
                        snapshot = RunSnapshot(
                            query=turn_state.turn_query,
                            completed_steps=[*deepcopy(turn_state.round_steps[:-1]), checkpoint_step],
                            current_round=turn_state.current_round + 1,
                            turn_usage=replace(turn_state.turn_usage),
                            collaboration_deliveries=deepcopy(deliveries),
                            collaboration_cursor=collaboration.seen,
                            collaboration_wait=True,
                            between_rounds=True,
                            request=suspend_request,
                            image_urls=list(turn_state.turn_image_urls),
                            user_messages=dict(turn_state.user_messages),
                            knowledge_refs=list(turn_state.knowledge_refs),
                        )
                        encoded = encode_run_snapshot(snapshot).decode("utf-8")
                        collaboration.save_wait(
                            encoded.encode("utf-8"), datetime.now(timezone.utc) + timedelta(hours=1),
                        )
                    events, input_ready, finished = collaboration.before_finish(cancellation_event)
                    if events or input_ready:
                        collaboration.clear_wait()
                        next_round = turn_state.current_round + 1
                        if not self._within_iteration_budget(next_round):
                            if input_ready and steer_overruns < MAX_STEER_OVERRUNS:
                                steer_overruns += 1
                                allow_steer_overrun = True
                            else:
                                raise RuntimeError(
                                    "agent iteration budget exhausted with unprocessed collaboration events"
                                )
                        if last_round.verdict.final_answer:
                            conversation.append(Message(role="system", content=COLLABORATION_DELIVERY_BOUNDARY))
                        last_round.step.intermediate_answer = True
                        turn_state.is_complete = False
                        turn_state.final_answer = ""
                        if events:
                            self._deliver_collaboration_events(
                                conversation,
                                deliveries,
                                events,
                                before_step=len(turn_state.round_steps),
                                before_users=True,
                            )
                        turn_state.current_round += 1
                        held_final_event = None
                        continue
                    if not finished:
                        raise RuntimeError("collaboration finish wait returned without a result")
                return finish_turn(release_answer=True)

        if cancellation_event is not None and cancellation_event.is_set():
            return finish_turn(release_answer=True)
        if is_parent and collaboration.has_delegated_work():
            raise RuntimeError("parent iteration budget exhausted; delegated work remains")
        synthesized = self._synthesize_final(
            conversation,
            turn_state,
            options=options,
            on_event=emit_turn_event,
            cancellation_event=cancellation_event,
        )
        if not synthesized:
            return finish_turn()
        return finish_turn(release_answer=True)

    def resume_turn(
        self,
        snapshot: RunSnapshot | bytes | str,
        base_messages: Sequence[Message],
        *,
        answered_call_id: str,
        answered_result: ToolResult,
        resume_blocked_tool: Callable[[PendingCall, ToolResult], ToolResult] | None = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
        collaboration: CollaborationParentBinding | CollaborationChildBinding | None = None,
        collaboration_resolver: Callable[[str], str] | None = None,
        runtime_tool_sets: Sequence[RuntimeToolSet] = (),
        session_id: str = "",
        message_id: str = "",
        before_complete: Callable[[AgentTurnResult], None] | None = None,
    ) -> AgentTurnResult:
        """Resume a suspended round from a durable snapshot.

        ``base_messages`` contains the system prompt and earlier conversation,
        but not the suspended query. The application resolves the user's prompt
        into ``answered_result`` before calling this method.
        """
        saved = snapshot if isinstance(snapshot, RunSnapshot) else decode_run_snapshot(snapshot)
        self.runner.begin_turn()
        if saved.version != RUN_SNAPSHOT_VERSION:
            raise ValueError(f"unsupported run snapshot version {saved.version}")
        if saved.between_rounds:
            raise ValueError("between-round collaboration waits require collaboration resume")
        pending = saved.pending_round
        blocked = pending.blocked_index
        if blocked < 0 or blocked >= len(pending.calls) or len(pending.step.tool_calls) != blocked:
            raise ValueError(
                f"snapshot round is inconsistent: blocked {blocked} of {len(pending.calls)} calls, "
                f"{len(pending.step.tool_calls)} done"
            )
        if saved.collaboration_wait and (
            collaboration is None or pending.calls[blocked].name != "wait_agent"
        ):
            raise ValueError(
                "collaboration wait snapshots require collaboration ownership; "
                "tool wait requires its parent binding"
            )
        if collaboration is not None and saved.collaboration_cursor is not None:
            collaboration.seen = saved.collaboration_cursor
        if pending.calls[blocked].id != answered_call_id:
            raise ValueError(
                f"answer for call {answered_call_id} does not match blocked call "
                f"{pending.calls[blocked].id}"
            )
        resolved_result = (
            resume_blocked_tool(pending.calls[blocked], answered_result)
            if resume_blocked_tool is not None
            else answered_result
        )
        if not isinstance(resolved_result, ToolResult):
            raise TypeError("resume_blocked_tool must return ToolResult")
        if resolved_result.suspend is not None:
            raise ValueError("answered tool result cannot remain suspended")

        state = AgentState(
            current_round=saved.current_round,
            round_steps=list(saved.completed_steps),
            knowledge_refs=list(saved.knowledge_refs),
            turn_usage=replace(saved.turn_usage),
            user_messages=dict(saved.user_messages),
            turn_query=saved.query,
            turn_image_urls=list(saved.image_urls),
        )
        conversation = list(base_messages)
        if collaboration is not None:
            conversation = self._add_collaboration_guidance(conversation, collaboration)
        conversation.append(Message(role="user", content=saved.query, images=list(saved.image_urls)))
        collaboration_deliveries = saved.collaboration_deliveries if collaboration is not None else []
        self._replay_steps(conversation, state.round_steps, saved, collaboration_deliveries)
        self._append_collaboration_step_boundary(
            conversation, pending.step, saved, len(state.round_steps), collaboration_deliveries,
        )
        self.runner._append_observation_messages(conversation, pending.step)

        step = replace(pending.step, tool_calls=list(pending.step.tool_calls))
        collaboration_tools = (
            CollaborationToolSet(collaboration, collaboration_resolver)
            if collaboration is not None
            else None
        )
        runtime_tool_sets, added_builtin_names = _with_selected_builtin_tools(
            runtime_tool_sets, options.tools if options is not None else (), self.runner.tool_handlers
        )
        options = _without_builtin_definitions(options, added_builtin_names) if options is not None else options
        runtime_definitions, runtime_handlers = _compose_runtime_tool_sets(
            runtime_tool_sets,
            base_handlers=self.runner.tool_handlers,
            configured_tools=options.tools if options is not None else (),
            additional_handlers=collaboration_tools.handlers if collaboration_tools is not None else {},
            additional_definitions=collaboration_tools.definitions if collaboration_tools is not None else (),
        )
        tool_schemas = {
            tool.function.name: tool.function.parameters
            for tool in [*(options.tools if options is not None else []), *runtime_definitions]
            if tool.function.name
        }
        if collaboration_tools is not None:
            tool_schemas.update({
                tool.function.name: tool.function.parameters
                for tool in collaboration_tools.definitions
                if tool.function.name
            })
        blocked_call = pending.calls[blocked]
        step.tool_calls.append(
            self._answered_tool_call(blocked_call, resolved_result)
        )
        for index in range(blocked + 1, len(pending.calls)):
            if cancellation_event is not None and cancellation_event.is_set():
                state.suspended_step = step
                return self._turn_result(state, conversation, None, background_run)
            call = pending.calls[index]
            snapshot_bytes = None
            if collaboration_tools is not None and call.name == "wait_agent":
                snapshot_template = replace(saved, collaboration_wait=True, between_rounds=False)
                pending_response = ChatResponse(tool_calls=[
                    LLMToolCall(
                        id=item.id,
                        type="function",
                        function=FunctionCall(name=item.name, arguments=item.arguments),
                        provider_metadata=item.provider_metadata,
                        unresolved_handles=list(item.unresolved_handles),
                    )
                    for item in pending.calls
                ])
                snapshot_bytes = self.runner._collaboration_wait_snapshot(
                    pending_response, step, state, snapshot_template, index, conversation,
                )
            execution = self.runner._execute_one_tool_call(
                LLMToolCall(
                    id=call.id,
                    type="function",
                    function=FunctionCall(name=call.name, arguments=call.arguments),
                    provider_metadata=call.provider_metadata,
                    unresolved_handles=list(call.unresolved_handles),
                ),
                index,
                iteration=state.current_round,
                session_id=session_id,
                message_id=message_id,
                extra_tool_handlers={
                    **runtime_handlers,
                    **(collaboration_tools.handlers if collaboration_tools is not None else {}),
                } or None,
                tool_schemas=tool_schemas,
                snapshot_bytes=snapshot_bytes,
                cancellation_event=cancellation_event,
                on_event=on_event,
                emit_tool_call=False,
            )
            if execution.result is not None and execution.result.suspend is not None:
                state.suspended = execution.result.suspend
                state.suspended_step = step
                state.suspension_snapshot = self._resume_snapshot(
                    saved, state, step, pending.calls, index
                )
                suspended_round = RoundOutcome(
                    RoundAction.SUSPENDED,
                    state,
                    conversation,
                    ChatResponse(),
                    step,
                    ResponseVerdict(done=False),
                )
                return self._turn_result(state, conversation, suspended_round, background_run)
            step.tool_calls.append(execution)

        state.round_steps.append(step)
        self.runner._append_observation_messages(conversation, step, cancellation_event=cancellation_event)
        state.current_round += 1
        return self.run_turn(
            conversation,
            state=state,
            options=options,
            on_event=on_event,
            cancellation_event=cancellation_event,
            steer_sink=steer_sink,
            background_run=background_run,
            collaboration=collaboration,
            collaboration_resolver=collaboration_resolver,
            suspend_request=saved.request if collaboration is not None else None,
            collaboration_deliveries=collaboration_deliveries,
            runtime_tool_sets=runtime_tool_sets,
            session_id=session_id,
            message_id=message_id,
            before_complete=before_complete,
        )

    def resume_collaboration_wait(
        self,
        snapshot: RunSnapshot | bytes | str,
        base_messages: Sequence[Message],
        *,
        collaboration: CollaborationParentBinding,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
        collaboration_resolver: Callable[[str], str] | None = None,
        runtime_tool_sets: Sequence[RuntimeToolSet] = (),
        session_id: str = "",
        message_id: str = "",
    ) -> AgentTurnResult:
        """Resume a parent from a between-round collaboration checkpoint.

        ``base_messages`` contains the system prompt and prior session context,
        but not the saved user query or agent steps.
        """
        saved = snapshot if isinstance(snapshot, RunSnapshot) else decode_run_snapshot(snapshot)
        if not saved.collaboration_wait or not saved.between_rounds:
            raise ValueError("snapshot is not a between-round collaboration wait")
        if saved.collaboration_cursor is not None:
            collaboration.seen = saved.collaboration_cursor

        deliveries = deepcopy(saved.collaboration_deliveries)
        if saved.collaboration_cursor is None and collaboration.seen > 0:
            events = collaboration.delivered_events()
            if events:
                deliveries = [CollaborationDelivery(
                    before_step=len(saved.completed_steps),
                    events=[event.to_wire() for event in events],
                )]
        for delivery in deliveries:
            if delivery.before_step < 0 or delivery.before_step > len(saved.completed_steps):
                raise ValueError(f"invalid collaboration delivery boundary {delivery.before_step}")

        state = AgentState(
            current_round=saved.current_round,
            round_steps=list(saved.completed_steps),
            knowledge_refs=list(saved.knowledge_refs),
            turn_usage=replace(saved.turn_usage),
            user_messages=dict(saved.user_messages),
            turn_query=saved.query,
            turn_image_urls=list(saved.image_urls),
        )
        messages = list(base_messages)
        messages.append(Message(role="user", content=saved.query, images=list(saved.image_urls)))

        def replay_deliveries(before_step: int, before_users: bool) -> None:
            for delivery in deliveries:
                if delivery.before_step != before_step or delivery.before_users != before_users:
                    continue
                self._append_collaboration_events(
                    messages,
                    [CollaborationEvent.from_wire(item) for item in delivery.events],
                )

        for index, step in enumerate(state.round_steps):
            replay_deliveries(index, True)
            for user_message_id in step.user_messages_before:
                content = saved.user_messages.get(user_message_id)
                if content is None:
                    raise ValueError(f"missing steered message {user_message_id} in run snapshot")
                messages.append(Message(role="user", content=steer_message_content(content)))
            replay_deliveries(index, False)
            messages.extend(Message(role="user", content=item.content) for item in step.background_injections)
            self.runner._append_observation_messages(messages, step)
        replay_deliveries(len(state.round_steps), True)
        replay_deliveries(len(state.round_steps), False)
        collaboration.clear_wait()
        return self.run_turn(
            messages,
            state=state,
            options=options,
            on_event=on_event,
            cancellation_event=cancellation_event,
            steer_sink=steer_sink,
            background_run=background_run,
            collaboration=collaboration,
            collaboration_resolver=collaboration_resolver,
            suspend_request=saved.request,
            collaboration_deliveries=deliveries,
            runtime_tool_sets=runtime_tool_sets,
            session_id=session_id,
            message_id=message_id,
        )

    def resume_collaboration_tool_wait(
        self,
        snapshot: RunSnapshot | bytes | str,
        base_messages: Sequence[Message],
        *,
        collaboration: CollaborationParentBinding,
        collaboration_resolver: Callable[[str], str] | None = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
        runtime_tool_sets: Sequence[RuntimeToolSet] = (),
        session_id: str = "",
        message_id: str = "",
    ) -> AgentTurnResult:
        """Resume a durable wait_agent tool call claimed by the collaboration runtime."""
        saved = snapshot if isinstance(snapshot, RunSnapshot) else decode_run_snapshot(snapshot)
        pending = saved.pending_round
        blocked = pending.blocked_index
        if (
            not saved.collaboration_wait
            or saved.between_rounds
            or blocked < 0
            or blocked >= len(pending.calls)
            or pending.calls[blocked].name != "wait_agent"
        ):
            raise ValueError("snapshot is not a pending collaboration wait_agent call")
        cursor = saved.collaboration_cursor or 0
        collaboration.seen = cursor
        collaboration.wait_cursor = cursor
        group = collaboration.runtime.store.read(collaboration.scope)
        interrupted = bool(collaboration.has_input and collaboration.has_input())
        session_id = session_id or collaboration.scope.session_id
        message_id = message_id or collaboration.scope.id
        if steer_sink is not None and collaboration.has_input is None:
            collaboration.has_input = lambda: has_pending_input(
                steer_sink,
                session_id,
                message_id,
                cancellation_event=cancellation_event,
            )
            interrupted = collaboration.has_input()
        updated = not interrupted and any(event.sequence > cursor for event in group.events or [])
        collaboration.wait_cursor = max(collaboration.wait_cursor, group.next_sequence)
        collaboration.clear_wait()
        result = ToolResult(
            success=True,
            output=json.dumps({
                "updated": updated,
                "timed_out": not updated and not interrupted,
                "interrupted": interrupted,
            }, separators=(",", ":")),
        )
        return self.resume_turn(
            saved,
            base_messages,
            answered_call_id=pending.calls[blocked].id,
            answered_result=result,
            collaboration=collaboration,
            collaboration_resolver=collaboration_resolver,
            options=options,
            on_event=on_event,
            cancellation_event=cancellation_event,
            steer_sink=steer_sink,
            background_run=background_run,
            runtime_tool_sets=runtime_tool_sets,
            session_id=session_id,
            message_id=message_id,
        )

    @staticmethod
    def _add_collaboration_guidance(
        messages: list[Message],
        binding: CollaborationParentBinding | CollaborationChildBinding,
    ) -> list[Message]:
        guidance = COLLABORATION_GUIDANCE
        if isinstance(binding, CollaborationChildBinding):
            guidance = CHILD_COLLABORATION_GUIDANCE.format(
                agent_path="/root/" + binding.work.member.name,
                run_id=binding.work.run.id,
            )
        system_message = next((message for message in messages if message.role == "system"), None)
        if system_message is None:
            messages.insert(0, Message(role="system", content=guidance))
        elif "<agent_coordination>" not in system_message.content and "<delegated_task>" not in system_message.content:
            system_message.content = system_message.content.rstrip() + "\n\n" + guidance
        return messages

    @staticmethod
    def _deliver_collaboration_events(
        messages: list[Message],
        deliveries: list[CollaborationDelivery],
        events: Sequence[CollaborationEvent],
        *,
        before_step: int,
        before_users: bool,
    ) -> None:
        if not events:
            return
        wire_events = [event.to_wire() for event in events]
        deliveries.append(CollaborationDelivery(
            before_step=before_step,
            before_users=before_users,
            events=wire_events,
        ))
        AgentLoop._append_collaboration_events(messages, events)

    @staticmethod
    def _append_collaboration_events(messages: list[Message], events: Sequence[CollaborationEvent]) -> None:
        for event in events:
            content = format_collaboration_event(event)
            if not content.startswith("<runtime_event>"):
                content = "<agent_message>\n" + content.replace("</agent_message", "<\\/agent_message")
                content += "\n</agent_message>"
            messages.append(Message(role="user", content=content))

    def _replay_steps(
        self,
        messages: list[Message],
        steps: Sequence[AgentStep],
        snapshot: RunSnapshot,
        collaboration_deliveries: Sequence[CollaborationDelivery] = (),
    ) -> None:
        for index, step in enumerate(steps):
            self._append_collaboration_step_boundary(
                messages, step, snapshot, index, collaboration_deliveries,
            )
            self.runner._append_observation_messages(messages, step)

    def _append_collaboration_step_boundary(
        self,
        messages: list[Message],
        step: AgentStep,
        snapshot: RunSnapshot,
        before_step: int,
        deliveries: Sequence[CollaborationDelivery],
    ) -> None:
        for delivery in deliveries:
            if delivery.before_step == before_step and delivery.before_users:
                self._append_collaboration_events(
                    messages,
                    [CollaborationEvent.from_wire(item) for item in delivery.events],
                )
        for user_message_id in step.user_messages_before:
            content = snapshot.user_messages.get(user_message_id)
            if content is None:
                raise ValueError(f"missing steered message {user_message_id} in run snapshot")
            messages.append(Message(role="user", content=steer_message_content(content)))
        for delivery in deliveries:
            if delivery.before_step == before_step and not delivery.before_users:
                self._append_collaboration_events(
                    messages,
                    [CollaborationEvent.from_wire(item) for item in delivery.events],
                )
        messages.extend(Message(role="user", content=item.content) for item in step.background_injections)

    @staticmethod
    def _answered_tool_call(call: PendingCall, result: ToolResult) -> AgentToolCall:
        try:
            arguments = json.loads(call.arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments are not an object")
        except (json.JSONDecodeError, TypeError, ValueError):
            arguments = {"_raw": call.arguments}
        return AgentToolCall(
            id=call.id,
            name=call.name,
            args=arguments,
            result=result,
            provider_metadata=call.provider_metadata,
        )

    @staticmethod
    def _resume_snapshot(
        original: RunSnapshot,
        state: AgentState,
        step: AgentStep,
        calls: Sequence[PendingCall],
        blocked_index: int,
    ) -> RunSnapshot:
        return replace(
            original,
            completed_steps=list(state.round_steps),
            current_round=state.current_round,
            turn_usage=replace(state.turn_usage),
            pending_round=PendingRound(
                step=step,
                calls=list(calls),
                blocked_index=blocked_index,
            ),
        )

    @staticmethod
    def _turn_result(
        state: AgentState,
        messages: list[Message],
        last_round: RoundOutcome | None,
        background_run: BackgroundRun | None,
    ) -> AgentTurnResult:
        """Build the completion view, including any undelivered boundary data."""
        steps = list(state.round_steps)
        if state.suspended_step is not None:
            steps.append(state.suspended_step)
        seen_ids = list(background_run.take_seen() or []) if background_run is not None else []
        if state.pending_steer_messages or state.pending_background or seen_ids:
            steps.append(
                AgentStep(
                    iteration=state.current_round,
                    timestamp=datetime.now(timezone.utc),
                    user_messages_before=list(state.pending_steer_messages),
                    background_injections=[
                        BackgroundInjection(content=item.content, ack_ids=list(item.ack_ids))
                        for item in state.pending_background
                    ],
                    background_seen_ids=seen_ids,
                )
            )
        return AgentTurnResult(state, messages, last_round, completion_steps=steps)

    def _within_iteration_budget(self, round_number: int) -> bool:
        return self.max_iterations < 0 or round_number < self.max_iterations

    @staticmethod
    def _drain_steer_messages(
        sink: SteerSink,
        state: AgentState,
        messages: list[Message],
        *,
        session_id: str,
        message_id: str,
        on_event: Callable[[AgentStreamEvent], None] | None,
        cancellation_event: Event | None,
    ) -> int:
        """Persist queued user guidance before adding it to the model transcript."""
        try:
            events, _ = sink.poll_steer(
                session_id,
                message_id,
                0,
                cancellation_event=cancellation_event,
            )
        except Exception as exc:
            logger.warning("steer poll failed at round %d: %s", state.current_round + 1, exc)
            return 0
        if not events:
            return 0

        injected = 0
        for event in events:
            raw_content = event.get("content", "")
            content = sanitize_steer_content(raw_content if isinstance(raw_content, str) else "")
            if not content:
                continue
            steer_id = str(event.get("id", ""))
            try:
                user_message_id = sink.persist_steer_message(
                    session_id,
                    message_id,
                    steer_id,
                    content,
                    event.get("mentioned_items"),
                    str(event.get("channel", "")),
                    cancellation_event=cancellation_event,
                )
            except Exception as exc:
                logger.warning("steer persistence failed for %s: %s", steer_id, exc)
                break
            if not user_message_id:
                logger.warning("steer persistence failed for %s; leaving it pending", steer_id)
                break

            messages.append(Message(role="user", content=steer_message_content(content)))
            state.user_messages[user_message_id] = content
            state.pending_steer_messages.append(user_message_id)
            injected += 1
            if on_event is not None:
                try:
                    on_event(
                        AgentStreamEvent(
                            kind="user_message_injected",
                            iteration=state.current_round,
                            event_id="injected-" + uuid4().hex,
                            data={
                                "steer_id": steer_id,
                                "message_id": message_id,
                                "user_message_id": user_message_id,
                                "content": content,
                            },
                        )
                    )
                except Exception:
                    # Go ignores event-bus failures after persistence succeeds.
                    pass
        return injected

    @staticmethod
    def _inject_background(
        run: BackgroundRun,
        state: AgentState,
        messages: list[Message],
        *,
        before_final: bool,
        cancellation_event: Event | None,
    ) -> int:
        """Append a run-scoped notice and retain its ack IDs for step replay."""
        try:
            delivery = (
                run.before_final(cancellation_event=cancellation_event)
                if before_final
                else run.round_start(cancellation_event=cancellation_event)
            )
        except Exception as exc:
            logger.warning(
                "background notices unavailable at round %d: %s",
                state.current_round + 1,
                exc,
            )
            return 0
        if not delivery.text.strip():
            return 0

        content = background_notices_content(delivery.text)
        messages.append(Message(role="user", content=content))
        state.pending_background.append(
            BackgroundInjection(content=content, ack_ids=list(delivery.ack_ids))
        )
        return 1

    def _synthesize_final(
        self,
        messages: list[Message],
        state: AgentState,
        *,
        options: Options | None,
        on_event: Callable[[AgentStreamEvent], None] | None,
        cancellation_event: Event | None,
    ) -> bool:
        """Ask for a tool-free final answer after the ReAct round budget ends."""
        synthesis_notice = FINAL_SYNTHESIS_NOTICE
        if state.tool_loop_stop:
            synthesis_notice = synthesis_notice.replace(
                "Tool execution has ended for this run. ",
                "Tool execution ended after repeated calls made no progress. Explain that limitation. ",
            )
        final_options = replace(
            options or Options(),
            runtime_notice=synthesis_notice,
            tools=[],
            tool_choice="none",
            thinking=False,
        )
        controller = self.runner.context_controller
        requested_budget = None
        input_overhead_tokens = 0
        try:
            if controller is not None:
                protocol_prompt = self.runner.model_context.protocol_prompt().strip()
                has_protocol = bool(
                    messages
                    and messages[0].role == "system"
                    and "## Source handling protocol (system-owned)" in messages[0].content
                )
                if protocol_prompt and not has_protocol:
                    input_overhead_tokens = controller.estimator.estimate_message(
                        Message(role="system", content=protocol_prompt)
                    )
                requested_budget = (
                    final_options.completion_budget()
                    or controller.completion_budget
                    or DEFAULT_COMPLETION_BUDGET
                )
                prepared, completion_budget = controller.prepare_final_answer(
                    messages,
                    synthesis_notice,
                    completion_budget=requested_budget,
                    input_overhead_tokens=input_overhead_tokens,
                    cancellation_event=cancellation_event,
                    on_compaction=lambda result: emit_context_compaction(
                        result, state.current_round, on_event
                    ),
                )
                messages[:] = prepared
                final_options.max_completion_tokens = completion_budget
            response = self.runner.collect_response(
                messages,
                final_options,
                iteration=state.current_round,
                on_event=on_event,
                cancellation_event=cancellation_event,
                recover_protocol_artifact=False,
                independent_overflow_recovery=controller is not None,
                final_answer_completion_budget=requested_budget,
                final_answer_input_overhead_tokens=input_overhead_tokens,
                retry_transient_errors=False,
                on_failed_attempt_usage=state.turn_usage.accumulate,
                buffer_terminal_answer=True,
            )
            if response.usage.total_tokens > 0:
                state.turn_usage.accumulate(response.usage)
            if response.cancelled or (
                cancellation_event is not None and cancellation_event.is_set()
            ):
                return False
            if response.tool_calls:
                if on_event is not None and response.content:
                    try:
                        on_event(
                            AgentStreamEvent(
                                kind="answer_reset",
                                iteration=state.current_round,
                                event_id=response.answer_event_id,
                                reset_answer=True,
                            )
                        )
                    except Exception as exc:
                        raise StreamEventSinkError(
                            "stream event callback failed"
                        ) from exc
                raise RuntimeError("final answer synthesis requested tools")
            answer = strip_think_blocks(response.content)
            if not answer:
                raise RuntimeError("final answer synthesis returned no visible content")
            if is_length_finish_reason(response.finish_reason):
                state.round_steps.append(
                    AgentStep(
                        iteration=state.current_round,
                        thought=answer,
                        timestamp=datetime.now(timezone.utc),
                        truncated=True,
                    )
                )
            state.final_answer = answer
            state.is_complete = True
        except Exception as exc:
            if isinstance(exc, StreamEventSinkError):
                raise
            if cancellation_event is not None and cancellation_event.is_set():
                return False
            state.final_answer = (
                REPEATED_TOOL_ROUNDS_STOPPED_ANSWER
                if state.tool_loop_stop
                else MAX_ITERATIONS_FALLBACK
            )
            state.is_complete = True
            reason = state.tool_loop_stop or "max iterations"
            raise RuntimeError(f"failed to synthesize final answer after {reason}") from exc
        return True


def _has_tool_results(state: AgentState) -> bool:
    return any(step.tool_calls for step in state.round_steps)
