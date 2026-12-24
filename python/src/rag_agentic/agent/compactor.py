"""LLM-backed context compaction with bounded retries and safe fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import queue
import threading
import time
from typing import Callable

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compaction_prepare import (
    Checkpoint,
    Preparation,
    apply_compaction,
    prepare_compaction,
)
from rag_agentic.agent.compaction_prompts import (
    INITIAL_SUMMARIZATION_INSTRUCTIONS,
    SPLIT_TURN_SEPARATOR,
    SUMMARIZATION_SYSTEM_PROMPT,
    TURN_PREFIX_INSTRUCTIONS,
    UPDATE_SUMMARIZATION_INSTRUCTIONS,
)
from rag_agentic.agent.compaction_transcript import (
    join_non_empty,
    raw_archive,
    serialize_conversation,
)
from rag_agentic.agent.token import Estimator
from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import CACHE_RETENTION_NONE, Message, Options
from rag_agentic.models.stream import FinishReasonIncomplete, ResponseType


MAX_SUMMARIZATION_ATTEMPTS = 2
FALLBACK_OMISSION = (
    "[Earlier context omitted to keep the fallback summary within its token budget.]"
)
STREAM_ENDED_EARLY_ERROR = (
    "the model's response ended before it finished (connection interrupted)"
)
_LENGTH_FINISH_REASONS = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "model_context_window_exceeded",
}


class CompactionReason(str, Enum):
    THRESHOLD = "threshold"
    OVERFLOW = "overflow"


class ErrNothingToCompact(RuntimeError):
    """No messages can be removed while respecting the keep-recent budget."""


class CompactionCancelled(InterruptedError):
    """The parent agent turn was cancelled during compaction."""


class SummarizationStalled(TimeoutError):
    """The summarizer produced no stream output within the stall timeout."""


@dataclass
class CompactionResult:
    messages: list[Message]
    summary: str
    reason: CompactionReason | str
    tokens_before: int
    tokens_after: int
    messages_before: int
    messages_after: int
    degraded: bool = False
    split_turn: bool = False
    checkpoint: Checkpoint | None = None
    omitted: int = 0

    @property
    def freed(self) -> int:
        return self.tokens_before - self.tokens_after


class Compactor:
    """Summarize older turns and retain a provider-valid recent message suffix."""

    def __init__(self, chat_client, estimator: Estimator, settings: CompactionSettings):
        if chat_client is None or estimator is None:
            raise ValueError("chat_client and estimator are required")
        if settings.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        self.chat_client = chat_client
        self.estimator = estimator
        self.settings = settings.normalize()

    def compact(
        self,
        messages: list[Message],
        reason: CompactionReason | str = CompactionReason.THRESHOLD,
        *,
        cancellation_event: threading.Event | None = None,
    ) -> CompactionResult:
        _raise_if_cancelled(cancellation_event)
        preparation = prepare_compaction(messages, self.settings, self.estimator)
        if preparation is None:
            raise ErrNothingToCompact(
                "compaction: nothing outside the keep-recent budget"
            )

        history, history_degraded = self._summarize_history(
            preparation, cancellation_event
        )
        _raise_if_cancelled(cancellation_event)
        summary, prefix_degraded = self._append_turn_prefix(
            preparation, history, cancellation_event
        )
        _raise_if_cancelled(cancellation_event)
        summary += preparation.file_ops.format()
        compacted = apply_compaction(messages, preparation, summary)
        return CompactionResult(
            messages=compacted,
            summary=summary,
            reason=reason,
            tokens_before=preparation.tokens_before,
            tokens_after=self.estimator.estimate_messages(compacted),
            messages_before=len(messages),
            messages_after=len(compacted),
            degraded=history_degraded or prefix_degraded,
            split_turn=preparation.is_split_turn,
            checkpoint=preparation.checkpoint(history, history_degraded),
            omitted=preparation.omitted_history + preparation.omitted_turn_prefix,
        )

    def _summarize_history(
        self, preparation: Preparation, cancellation_event: threading.Event | None
    ) -> tuple[str, bool]:
        if not preparation.messages_to_summarize:
            return preparation.previous_summary, False
        instructions = (
            UPDATE_SUMMARIZATION_INSTRUCTIONS
            if preparation.previous_summary
            else INITIAL_SUMMARIZATION_INSTRUCTIONS
        )
        budget = self.settings.summary_budget()
        try:
            summary = self._summarize(
                preparation.messages_to_summarize,
                preparation.omitted_history,
                preparation.previous_summary,
                instructions,
                budget,
                cancellation_event,
            )
            return summary, False
        except CompactionCancelled:
            raise
        except Exception:
            _raise_if_cancelled(cancellation_event)
            return (
                self.fallback_summary(
                    preparation.previous_summary,
                    preparation.messages_to_summarize,
                    budget,
                ),
                True,
            )

    def _append_turn_prefix(
        self,
        preparation: Preparation,
        history: str,
        cancellation_event: threading.Event | None,
    ) -> tuple[str, bool]:
        if not preparation.is_split_turn or not preparation.turn_prefix_messages:
            return history, False
        budget = self.settings.turn_prefix_budget()
        try:
            prefix = self._summarize(
                preparation.turn_prefix_messages,
                preparation.omitted_turn_prefix,
                "",
                TURN_PREFIX_INSTRUCTIONS,
                budget,
                cancellation_event,
            )
            degraded = False
        except CompactionCancelled:
            raise
        except Exception:
            _raise_if_cancelled(cancellation_event)
            prefix = self.fallback_summary("", preparation.turn_prefix_messages, budget)
            degraded = True
        if not history:
            history = "No prior history."
        return history + SPLIT_TURN_SEPARATOR + prefix, degraded

    def _summarize(
        self,
        messages: list[Message],
        omitted: int,
        previous_summary: str,
        instructions: str,
        max_tokens: int,
        cancellation_event: threading.Event | None,
    ) -> str:
        request = [
            Message(role="system", content=SUMMARIZATION_SYSTEM_PROMPT),
            Message(
                role="user",
                content=build_summarization_prompt(
                    messages, omitted, previous_summary, instructions
                ),
            ),
        ]
        options = Options(
            temperature=0.3,
            max_tokens=max_tokens,
            cache_retention=CACHE_RETENTION_NONE,
        )
        last_error: Exception | None = None
        for _ in range(MAX_SUMMARIZATION_ATTEMPTS):
            _raise_if_cancelled(cancellation_event)
            try:
                content, finish_reason = self._stream_summary(
                    request, options, cancellation_event
                )
                validate_summary(content, finish_reason)
                return _trim_go_space(content)
            except CompactionCancelled:
                raise
            except Exception as exc:
                last_error = exc
                _raise_if_cancelled(cancellation_event)
        raise RuntimeError(
            f"summarization failed after {MAX_SUMMARIZATION_ATTEMPTS} attempts: {last_error}"
        ) from last_error

    def _stream_summary(
        self,
        messages: list[Message],
        options: Options,
        parent_cancellation: threading.Event | None,
    ) -> tuple[str, str]:
        """Read stream events on a worker so opening and stalled streams are bounded."""
        call_cancellation = threading.Event()
        events: queue.Queue[tuple[str, object]] = queue.Queue()

        def produce() -> None:
            try:
                stream = self.chat_client.chat_stream(
                    messages, options, cancellation_event=call_cancellation
                )
                if stream is None:
                    events.put(
                        ("failure", RuntimeError("summarization stream was not opened"))
                    )
                    return
                for response in stream:
                    events.put(("chunk", response))
                events.put(("done", None))
            except Exception as exc:
                events.put(("failure", exc))

        threading.Thread(
            target=produce, name="agent-compaction-stream", daemon=True
        ).start()
        timeout = self.settings.summarization_stall_timeout()
        deadline = time.monotonic() + timeout
        output: list[str] = []
        finish_reason = ""
        stream_error = ""
        try:
            while True:
                _raise_if_cancelled(parent_cancellation)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SummarizationStalled(
                        f"summarization stalled: no output for {timeout:g} seconds"
                    )
                try:
                    kind, value = events.get(timeout=min(remaining, 0.05))
                except queue.Empty:
                    continue
                if kind == "failure":
                    raise value  # type: ignore[misc]
                if kind == "done":
                    _raise_if_cancelled(parent_cancellation)
                    if stream_error:
                        raise RuntimeError(
                            f"summarization stream error: {stream_error}"
                        )
                    return "".join(output), finish_reason

                deadline = time.monotonic() + timeout
                response = value
                if response.finish_reason:
                    finish_reason = response.finish_reason
                if response.response_type == ResponseType.ERROR:
                    stream_error = response.content
                elif response.response_type != ResponseType.THINKING:
                    output.append(response.content)
        finally:
            call_cancellation.set()

    def fallback_summary(
        self, previous_summary: str, messages: list[Message], budget: int
    ) -> str:
        previous = without_file_ops(previous_summary)
        archive = raw_archive(messages, budget, self.estimator)
        combined = join_non_empty(previous, archive)
        if self.estimator.estimate_string(combined) <= budget:
            return combined

        previous = fit_fallback_text(
            previous,
            lambda text: self.estimator.estimate_string(text) <= budget // 2,
            keep_end=False,
        )
        prefix = join_non_empty(previous, FALLBACK_OMISSION)
        archive = fit_fallback_text(
            archive,
            lambda text: (
                self.estimator.estimate_string(join_non_empty(prefix, text)) <= budget
            ),
            keep_end=True,
        )
        return join_non_empty(prefix, archive)


def _raise_if_cancelled(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise CompactionCancelled("agent turn cancelled during context compaction")


def validate_summary(content: str, finish_reason: str) -> None:
    if not _trim_go_space(content):
        raise ValueError("empty response from LLM")
    reason = _trim_go_space(finish_reason).lower()
    if reason == FinishReasonIncomplete:
        raise ValueError(STREAM_ENDED_EARLY_ERROR)
    if reason in _LENGTH_FINISH_REASONS:
        raise ValueError("generation hit the token cap and the summary is incomplete")


def build_summarization_prompt(
    messages: list[Message],
    omitted: int,
    previous_summary: str,
    instructions: str,
) -> str:
    prompt = "<conversation>\n"
    if omitted > 0:
        prompt += (
            f"[{omitted} earlier messages are not shown: they did not fit in one summarization "
            "request, and no previous summary covers them. Do not guess at what they said.]\n\n"
        )
    prompt += serialize_conversation(messages) + "\n</conversation>\n\n"
    if previous_summary:
        prompt += f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
    return prompt + instructions


def fit_fallback_text(text: str, fits: Callable[[str], bool], *, keep_end: bool) -> str:
    if fits(text):
        return text
    if not text:
        return ""

    def part(size: int) -> str:
        if keep_end and size:
            return text[-size:]
        return text[:size]

    low, high = 0, len(text)
    while low < high:
        middle = low + (high - low + 1) // 2
        if fits(part(middle)):
            low = middle
        else:
            high = middle - 1
    return part(low)


def without_file_ops(summary: str) -> str:
    for tag in ("read-files", "modified-files"):
        opening, closing = f"<{tag}>", f"</{tag}>"
        while True:
            start = summary.find(opening)
            if start < 0:
                break
            closing_start = summary.find(closing, start + len(opening))
            if closing_start < 0:
                break
            end = closing_start + len(closing)
            summary = summary[:start] + summary[end:]
    return _trim_go_space(summary)
