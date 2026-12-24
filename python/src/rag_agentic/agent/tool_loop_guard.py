"""Detect repeated agent tool batches that make no observable progress.

This is the Python port of ``internal/agent/tool_loop.go``. It retains only
digests from the latest 64 observations so long runs do not keep tool inputs,
outputs, or screenshots in detector state.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

from rag_agentic.models.agent import AgentToolCall

RECENT_TOOL_CALLS = 64
REPEATED_TOOL_ROUND_NOTICE_AT = 3
MAX_REPEATED_TOOL_ROUNDS = 6
CYCLIC_TOOL_ROUND_NOTICE_AT = 4
MAX_CYCLIC_TOOL_ROUNDS = 8
PENDING_POLL_NOTICE_AT = 12
MAX_PENDING_POLL_ROUNDS = 24
TOOL_LOOP_REPEATED_FAILURES = "repeated tool failures"
TOOL_LOOP_NO_PROGRESS = "repeated tool calls without progress"

REPEATED_TOOL_ROUND_NOTICE = (
    "<runtime_event>\n"
    '{"source":"runtime","type":"repeated_tool_calls","message":"Recent tool calls keep failing or returning '
    "the same result. Change the arguments or approach instead of repeating the same calls. "
    'If the available evidence is sufficient, provide a final answer."}'
    "\n</runtime_event>"
)


@dataclass(frozen=True, slots=True)
class ToolLoopDecision:
    notify: bool = False
    stop: str = ""


@dataclass(frozen=True, slots=True)
class _Observation:
    call: bytes
    result: bytes


class ToolLoopGuard:
    """Track changed results per tool call and repeated ordered batches."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._recent: list[_Observation] = []
        self._last_round: bytes | None = None
        self._identical = 0
        self._repeated = 0
        self._notified = False

    def observe(
        self,
        calls: Sequence[AgentToolCall],
        tool_outputs: Sequence[str],
        *,
        waiting_for_child: bool = False,
    ) -> ToolLoopDecision:
        """Observe a complete tool batch and return a one-shot warning/stop."""
        if not calls or len(tool_outputs) != len(calls):
            self.reset()
            return ToolLoopDecision()

        observations: list[_Observation] = []
        all_repeated = True
        all_failed = True
        all_polling = True
        for call, output in zip(calls, tool_outputs, strict=True):
            result = call.result
            if result is not None and (
                result.wait_pending or (waiting_for_child and call.name == "wait_agent" and result.success)
            ):
                self.reset()
                return ToolLoopDecision()
            observation = _observe_call(call, output)
            all_repeated = all_repeated and self._unchanged(observation)
            all_failed = all_failed and (result is None or not result.success)
            all_polling = all_polling and result is not None and result.success and result.poll_pending
            observations.append(observation)

        retained = observations[-RECENT_TOOL_CALLS:]
        self._recent.extend(retained)
        self._recent = self._recent[-RECENT_TOOL_CALLS:]

        signature = _digest(b"".join(item.call + item.result for item in observations))
        if signature == self._last_round:
            self._identical += 1
            # A batch larger than the history window can still repeat verbatim.
            all_repeated = True
        else:
            self._last_round = signature
            self._identical = 1

        if all_repeated:
            self._repeated += 1
        else:
            self._repeated = 0
            self._notified = False

        if all_polling:
            warn = self._repeated >= PENDING_POLL_NOTICE_AT
            exhausted = self._repeated >= MAX_PENDING_POLL_ROUNDS
        else:
            warn = (
                self._identical >= REPEATED_TOOL_ROUND_NOTICE_AT
                or self._repeated >= CYCLIC_TOOL_ROUND_NOTICE_AT
            )
            exhausted = (
                self._identical >= MAX_REPEATED_TOOL_ROUNDS
                or self._repeated >= MAX_CYCLIC_TOOL_ROUNDS
            )

        if exhausted:
            return ToolLoopDecision(stop=TOOL_LOOP_REPEATED_FAILURES if all_failed else TOOL_LOOP_NO_PROGRESS)
        if warn and not self._notified:
            self._notified = True
            return ToolLoopDecision(notify=True)
        return ToolLoopDecision()

    def _unchanged(self, observation: _Observation) -> bool:
        for previous in reversed(self._recent):
            if previous.call == observation.call:
                return previous.result == observation.result
        return False


def _observe_call(call: AgentToolCall, output: str) -> _Observation:
    result = call.result
    if result is None or not result.success:
        identity = _digest(b"failure\x00" + call.name.encode() + b"\x00" + _arguments(call))
        return _Observation(identity, bytes(32))

    identity = _digest(b"success\x00" + call.name.encode() + b"\x00" + _arguments(call))
    shell_digest = result.shell_output_digest
    if shell_digest is not None and len(shell_digest) != 32:
        shell_digest = None
    result_digest = bytes(shell_digest) if shell_digest is not None else _digest(output.encode())
    if not result.images and result.output_files is None:
        return _Observation(identity, result_digest)

    digest = hashlib.sha256()
    digest.update(result_digest)
    for image in result.images:
        digest.update(_digest(image.encode()))
    detail = {
        "Detail": result.image_detail,
        "Focus": result.image_focus,
        "Descriptions": result.image_descriptions,
        "OutputFiles": result.output_files,
    }
    encoded_detail = json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
    for character, escaped in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e")):
        encoded_detail = encoded_detail.replace(character, escaped)
    digest.update(encoded_detail.encode())
    return _Observation(identity, digest.digest())


def _arguments(call: AgentToolCall) -> bytes:
    if call.raw_arguments is not None:
        return call.raw_arguments.encode("utf-8")
    try:
        return json.dumps(
            call.args or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    except (TypeError, ValueError):
        # Match Go's already-rendered assistant call: malformed/unencodable
        # decoded arguments cannot become detector state or abort the turn.
        return b"{}"


def _digest(value: bytes) -> bytes:
    return hashlib.sha256(value).digest()


__all__ = [
    "MAX_CYCLIC_TOOL_ROUNDS",
    "MAX_PENDING_POLL_ROUNDS",
    "MAX_REPEATED_TOOL_ROUNDS",
    "PENDING_POLL_NOTICE_AT",
    "REPEATED_TOOL_ROUND_NOTICE",
    "TOOL_LOOP_NO_PROGRESS",
    "TOOL_LOOP_REPEATED_FAILURES",
    "ToolLoopDecision",
    "ToolLoopGuard",
]
