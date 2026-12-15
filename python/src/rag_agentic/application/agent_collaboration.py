"""Bind one agent turn to its durable parent collaboration lifecycle."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from threading import Event, Thread
from typing import Any, Protocol

from rag_agentic.agent.background import BackgroundRun
from rag_agentic.agent.collaboration_runtime import CollaborationTaskRuntime
from rag_agentic.agent.engine import AgentLoop, AgentTurnResult
from rag_agentic.agent.round_runner import AgentStreamEvent, RoundAction
from rag_agentic.agent.steer import SteerSink
from rag_agentic.models.agent import AgentState
from rag_agentic.models.agent_collaboration import CollaborationScope
from rag_agentic.models.api import Message, Options


class _AgentTurnRunner(Protocol):
    def run_turn(self, messages: Sequence[Message], **kwargs: Any) -> AgentTurnResult: ...


class AgentCollaborationExecutor:
    """Own parent lease, cancellation propagation, and cleanup for one turn.

    The caller supplies the already configured agent loop and a JSON-safe
    request snapshot. User/session authorization and HTTP event delivery stay
    with the hosting application; no request credentials are persisted here.
    """

    def __init__(
        self,
        runtime: CollaborationTaskRuntime,
        *,
        resolve_agent: Callable[[str], str] | None = None,
    ) -> None:
        self.runtime = runtime
        self.resolve_agent = resolve_agent

    def run_parent_turn(
        self,
        engine: _AgentTurnRunner | AgentLoop,
        scope: CollaborationScope,
        messages: Sequence[Message],
        *,
        request_snapshot: Any,
        state: AgentState | None = None,
        options: Options | None = None,
        on_event: Callable[[AgentStreamEvent], None] | None = None,
        cancellation_event: Event | None = None,
        steer_sink: SteerSink | None = None,
        background_run: BackgroundRun | None = None,
    ) -> AgentTurnResult:
        """Run a parent turn while renewing and then settling its ownership lease."""
        # Snapshot serialization must fail before we claim durable execution.
        if not isinstance(request_snapshot, Mapping):
            raise TypeError("request_snapshot must be a JSON object")
        json.dumps(dict(request_snapshot), ensure_ascii=False, separators=(",", ":"))
        binding = self.runtime.acquire_parent(scope)
        lease_cancelled, stop_heartbeat = binding.start()
        turn_cancelled = Event()
        if cancellation_event is not None and cancellation_event.is_set():
            turn_cancelled.set()
        monitor_stop = Event()

        def monitor_cancellation() -> None:
            while not monitor_stop.wait(0.05):
                if lease_cancelled.is_set() or (
                    cancellation_event is not None and cancellation_event.is_set()
                ):
                    turn_cancelled.set()
                    return

        monitor = Thread(
            target=monitor_cancellation,
            name=f"agent-parent-cancel-{scope.id[:8]}",
            daemon=True,
        )
        monitor.start()
        try:
            result = engine.run_turn(
                messages,
                state=state,
                options=options,
                on_event=on_event,
                cancellation_event=turn_cancelled,
                steer_sink=steer_sink,
                background_run=background_run,
                collaboration=binding,
                collaboration_resolver=self.resolve_agent,
                suspend_request=request_snapshot,
                session_id=scope.session_id,
                message_id=scope.id,
            )
        except BaseException:
            binding.end()
            raise
        else:
            suspended = result.last_round is not None and result.last_round.action is RoundAction.SUSPENDED
            binding.end(suspended=suspended)
            return result
        finally:
            monitor_stop.set()
            monitor.join()
            stop_heartbeat()
