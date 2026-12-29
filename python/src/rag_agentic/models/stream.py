"""Protocol-neutral streamed model response contracts and assembly.

Ported from Tencent/WeKnora's ``internal/models/api/stream_assembler.go`` and
``thinking_emitter.go`` (see the repository LICENSE). Provider adapters emit
``Delta`` values; this module handles their shared answer event lifecycle.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import logging
import time
from typing import Any, Callable, Iterator, Mapping

from rag_agentic.models.api import LLMToolCall, TokenUsage
from rag_agentic.models.json_field_extractor import JSONFieldExtractor
from rag_agentic.models.sandbox_file_progress import SandboxFileProgress, is_sandbox_mutation_tool


class ResponseType(str, Enum):
    ANSWER = "answer"
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    ERROR = "error"


FinishReasonIncomplete = "incomplete"
logger = logging.getLogger("rag_agentic.models.api")


@dataclass
class StreamResponse:
    id: str = ""
    response_type: ResponseType | str = ""
    content: str = ""
    done: bool = False
    tool_calls: list[LLMToolCall] | None = None
    data: dict[str, Any] | None = None
    usage: TokenUsage | None = None
    finish_reason: str = ""
    # Runtime-only failure cause, matching Go's json-ignored StreamCause.
    stream_cause: BaseException | None = field(default=None, repr=False, compare=False)
    # Routing guards for higher-level turn replay, matching Go's NoReplay.
    no_replay: bool = field(default=False, repr=False, compare=False)
    # Runtime-only identity for provider-issued reasoning/tool state.
    replay_model_key: str = field(default="", repr=False, compare=False)


@dataclass
class ToolCallDelta:
    index: int = 0
    id: str = ""
    type: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class Delta:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCallDelta] = field(default_factory=list)
    finish_reason: str = ""


class StreamAssembler:
    """Assemble deltas into thinking, answer, tool-call and terminal events.

    ``process`` and terminal methods are generators. They provide natural
    backpressure, and closing a generator marks the assembler aborted like a
    Go producer whose consumer has abandoned its channel.
    """

    def __init__(self, model: str = "", *, is_cancelled: Callable[[], bool] | None = None):
        self.model = model
        self._is_cancelled = is_cancelled or (lambda: False)
        self._aborted = False
        self._active_thinking = False
        self._tool_call_map: dict[int, LLMToolCall] = {}
        self._tool_arguments: dict[int, list[str]] = {}
        self._last_function_name: dict[int, str] = {}
        self._name_notified: dict[int, bool] = {}
        self._field_extractors: dict[int, JSONFieldExtractor] = {}
        self._file_progress: dict[int, SandboxFileProgress] = {}
        self._usage: TokenUsage | None = None
        self.last_finish_reason = ""
        self.reasoning_signature = ""
        self.reasoning_metadata: dict[str, Any] = {}
        self._first_tool_call_seen = False
        self._no_tool_call_stop_logged = False
        self._first_content_seen = False
        self._first_reasoning_seen = False
        self._started_at = time.monotonic()

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def usage(self) -> TokenUsage | None:
        return deepcopy(self._usage)

    def _emit(self, response: StreamResponse) -> Iterator[StreamResponse]:
        if self._aborted:
            return
        if self._is_cancelled():
            self._aborted = True
            return
        try:
            yield response
        except GeneratorExit:
            self._aborted = True
            raise
        if self._is_cancelled():
            self._aborted = True

    def _thinking_emit(self, content: str) -> Iterator[StreamResponse]:
        self._active_thinking = True
        yield from self._emit(StreamResponse(response_type=ResponseType.THINKING, content=content))

    def _thinking_finish(self) -> Iterator[StreamResponse]:
        if not self._active_thinking:
            return
        self._active_thinking = False
        yield from self._emit(StreamResponse(response_type=ResponseType.THINKING, done=True))

    def ordered_tool_calls(self) -> list[LLMToolCall] | None:
        if not self._tool_call_map:
            return None
        calls = []
        for index in sorted(self._tool_call_map):
            call = deepcopy(self._tool_call_map[index])
            fragments = self._tool_arguments.get(index)
            if fragments is not None:
                call.function.arguments = "".join(fragments)
            calls.append(call)
        return calls

    def tool_call_count(self) -> int:
        return len(self._tool_call_map)

    def set_tool_call_metadata(self, index: int, metadata: Mapping[str, Any]) -> None:
        if not metadata:
            return
        entry = self._tool_call_map.get(index)
        if entry is None:
            entry = LLMToolCall(type="function")
            self._tool_call_map[index] = entry
        entry.provider_metadata = deepcopy(dict(metadata))

    def set_usage(self, usage: TokenUsage) -> None:
        self._usage = deepcopy(usage)

    def _done_data(self) -> dict[str, Any] | None:
        if not self.reasoning_signature and not self.reasoning_metadata:
            return None
        data: dict[str, Any] = {}
        if self.reasoning_signature:
            data["reasoning_signature"] = self.reasoning_signature
        if self.reasoning_metadata:
            data["reasoning_metadata"] = deepcopy(self.reasoning_metadata)
        return data

    def _elapsed_ms(self) -> int:
        return max(0, int((time.monotonic() - self._started_at) * 1000))

    def process(self, delta: Delta) -> Iterator[StreamResponse]:
        if self._aborted:
            return
        is_done = delta.finish_reason != ""
        if is_done:
            self.last_finish_reason = delta.finish_reason

        if delta.tool_calls:
            yield from self._process_tool_calls(delta.tool_calls)
            if self._aborted:
                return

        if (
            is_done
            and delta.finish_reason == "stop"
            and not self._first_tool_call_seen
            and not self._no_tool_call_stop_logged
        ):
            logger.info(
                "[LLM Stream] Natural-stop at protocol layer "
                "(finish=stop, tool_calls never observed, thinking_seen=%s, "
                "first_content_seen=%s, elapsed_ms=%d)",
                self._first_reasoning_seen,
                self._first_content_seen,
                self._elapsed_ms(),
            )
            self._no_tool_call_stop_logged = True

        if delta.reasoning:
            if not self._first_reasoning_seen:
                self._first_reasoning_seen = True
                logger.info(
                    "[LLM Stream] First reasoning chunk at protocol layer "
                    "(len=%d, preview=%r, elapsed_ms=%d)",
                    len(delta.reasoning.encode("utf-8", errors="surrogatepass")),
                    self.truncate_for_debug(delta.reasoning, 80),
                    self._elapsed_ms(),
                )
            yield from self._thinking_emit(delta.reasoning)
            if self._aborted:
                return

        if delta.content:
            if not self._first_content_seen:
                self._first_content_seen = True
                logger.info(
                    "[LLM Stream] First content chunk at protocol layer "
                    "(len=%d, preview=%r, tool_call_seen=%s, thinking_seen=%s, elapsed_ms=%d)",
                    len(delta.content.encode("utf-8", errors="surrogatepass")),
                    self.truncate_for_debug(delta.content, 80),
                    self._first_tool_call_seen,
                    self._first_reasoning_seen,
                    self._elapsed_ms(),
                )
            yield from self._thinking_finish()
            if self._aborted:
                return
            yield from self._emit(
                StreamResponse(
                    response_type=ResponseType.ANSWER,
                    content=delta.content,
                    done=is_done,
                    tool_calls=self.ordered_tool_calls(),
                    finish_reason=delta.finish_reason,
                )
            )
            if self._aborted:
                return

        if is_done and self._tool_call_map:
            yield from self._emit(
                StreamResponse(
                    response_type=ResponseType.ANSWER,
                    done=True,
                    tool_calls=self.ordered_tool_calls(),
                    finish_reason=delta.finish_reason,
                )
            )
            if self._aborted:
                return

        if is_done:
            yield from self._thinking_finish()
            if self._aborted:
                return

        if is_done and not delta.content and not self._tool_call_map:
            yield from self._emit(
                StreamResponse(
                    response_type=ResponseType.ANSWER,
                    done=True,
                    finish_reason=delta.finish_reason,
                )
            )

    def _process_tool_calls(self, deltas: list[ToolCallDelta]) -> Iterator[StreamResponse]:
        if not self._first_tool_call_seen and deltas:
            self._first_tool_call_seen = True
            first_id = ""
            first_name = ""
            for delta in deltas:
                if delta.id:
                    first_id = delta.id
                if delta.name:
                    first_name = delta.name
                if first_id or first_name:
                    break
            logger.info(
                "[LLM Stream] First tool_calls delta at protocol layer "
                "(count=%d, first_id=%r, first_name=%r, first_content_seen=%s, "
                "thinking_seen=%s, elapsed_ms=%d)",
                len(deltas),
                first_id,
                first_name,
                self._first_content_seen,
                self._first_reasoning_seen,
                self._elapsed_ms(),
            )
        for delta in deltas:
            if self._aborted:
                return
            entry = self._tool_call_map.get(delta.index)
            if entry is None:
                entry = LLMToolCall(type=delta.type)
                self._tool_call_map[delta.index] = entry
            if delta.id:
                entry.id = delta.id
            if delta.type:
                entry.type = delta.type
            if not entry.type:
                entry.type = "function"
            if delta.name and entry.function.name != delta.name:
                entry.function.name += delta.name

            args_updated = bool(delta.arguments)
            if args_updated:
                fragments = self._tool_arguments.get(delta.index)
                if fragments is None:
                    fragments = [entry.function.arguments]
                    self._tool_arguments[delta.index] = fragments
                fragments.append(delta.arguments)

            current_name = entry.function.name
            progress_arguments = None
            if is_sandbox_mutation_tool(current_name) and args_updated:
                progress = self._file_progress.get(delta.index)
                if progress is None:
                    progress = SandboxFileProgress(current_name)
                    self._file_progress[delta.index] = progress
                progress_arguments = progress.feed(delta.arguments)

            if (
                current_name
                and current_name == self._last_function_name.get(delta.index, "")
                and args_updated
                and not self._name_notified.get(delta.index, False)
                and entry.id
            ):
                data = {"tool_name": current_name, "tool_call_id": entry.id}
                if progress_arguments is not None:
                    data["arguments"] = progress_arguments
                    progress_arguments = None
                yield from self._emit(StreamResponse(response_type=ResponseType.TOOL_CALL, data=data))
                self._name_notified[delta.index] = True
            elif progress_arguments is not None and entry.id and current_name:
                yield from self._emit(
                    StreamResponse(
                        response_type=ResponseType.TOOL_CALL,
                        data={
                            "tool_name": current_name,
                            "tool_call_id": entry.id,
                            "arguments": progress_arguments,
                        },
                    )
                )
            self._last_function_name[delta.index] = current_name
            if entry.function.name == "thinking" and args_updated:
                extractor = self._field_extractors.get(delta.index)
                if extractor is None:
                    extractor = JSONFieldExtractor("thought")
                    self._field_extractors[delta.index] = extractor
                thought = extractor.feed(delta.arguments)
                if thought:
                    yield from self._emit(
                        StreamResponse(
                            response_type=ResponseType.THINKING,
                            content=thought,
                            data={"source": "thinking_tool", "tool_call_id": entry.id},
                        )
                    )

    def finish(self) -> Iterator[StreamResponse]:
        yield from self._thinking_finish()

    def end(self) -> Iterator[StreamResponse]:
        yield from self._thinking_finish()
        if self._aborted:
            return
        yield from self._emit(
            StreamResponse(
                response_type=ResponseType.ANSWER,
                done=True,
                tool_calls=self.ordered_tool_calls(),
                usage=self.usage,
                finish_reason=self.last_finish_reason,
                data=self._done_data(),
            )
        )

    def end_at_eof(self) -> Iterator[StreamResponse]:
        if not self.last_finish_reason:
            self.last_finish_reason = FinishReasonIncomplete
        yield from self.end()

    def fail(self, error: BaseException) -> Iterator[StreamResponse]:
        yield from self._thinking_finish()
        if self._aborted:
            return
        yield from self._emit(
            StreamResponse(
                response_type=ResponseType.ERROR,
                content=str(error),
                done=True,
                tool_calls=self.ordered_tool_calls(),
                usage=self.usage,
                finish_reason=FinishReasonIncomplete,
                stream_cause=error,
            )
        )

    def replace_tool_calls(self, calls: list[LLMToolCall]) -> None:
        self._tool_arguments.clear()
        self._tool_call_map = {index: deepcopy(call) for index, call in enumerate(calls)}

    @staticmethod
    def truncate_for_debug(value: str, max_runes: int) -> str:
        if len(value) <= max_runes:
            return value
        return f"{value[:max_runes]}...({len(value)} chars)"
