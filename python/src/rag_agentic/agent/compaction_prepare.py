"""Select, budget, and rebuild message ranges for agent context compaction."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_agentic.agent.compaction import (
    CompactionSettings,
    find_cut_point,
    history_start,
)
from rag_agentic.agent.compaction_fileops import FileOps, extract_file_ops
from rag_agentic.agent.compaction_transcript import message_text, serialize_conversation
from rag_agentic.agent.token import Estimator
from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import MESSAGE_KIND_COMPACTION_SUMMARY, Message


SUMMARY_PREFIX = (
    "The conversation history before this point was compacted "
    "into the following summary:\n\n<summary>\n"
)
SUMMARY_SUFFIX = "\n</summary>"


@dataclass(frozen=True)
class Checkpoint:
    turn_id: str
    summary: str
    degraded: bool = False


@dataclass
class Preparation:
    first_kept_idx: int = 0
    messages_to_summarize: list[Message] = field(default_factory=list)
    turn_prefix_messages: list[Message] = field(default_factory=list)
    is_split_turn: bool = False
    previous_summary: str = ""
    tokens_before: int = 0
    omitted_history: int = 0
    omitted_turn_prefix: int = 0
    file_ops: FileOps = field(default_factory=FileOps)
    history_file_ops: FileOps = field(default_factory=FileOps)
    stored_turn_id: str = ""

    def checkpoint(self, history: str, degraded: bool = False) -> Checkpoint | None:
        if not self.stored_turn_id or not self.messages_to_summarize:
            return None
        return Checkpoint(
            turn_id=self.stored_turn_id,
            summary=history + self.history_file_ops.format(),
            degraded=degraded,
        )


def prepare_compaction(
    messages: list[Message], settings: CompactionSettings, estimator: Estimator | None
) -> Preparation | None:
    """Prepare summary and retained-tail ranges without calling an LLM."""
    if estimator is None or not messages:
        return None
    settings = settings.normalize()

    boundary_start = history_start(messages)
    previous_summary = ""
    for index in range(len(messages) - 1, boundary_start - 1, -1):
        if messages[index].kind != MESSAGE_KIND_COMPACTION_SUMMARY:
            continue
        previous_summary = unwrap_summary(message_text(messages[index]))
        boundary_start = index + 1
        break
    if boundary_start >= len(messages):
        return None

    cut = find_cut_point(
        messages, boundary_start, settings.keep_recent_tokens, estimator
    )
    history_end = cut.turn_start_idx if cut.is_split_turn else cut.first_kept_idx
    to_summarize = clone_range(messages, boundary_start, history_end)
    turn_prefix = (
        clone_range(messages, cut.turn_start_idx, cut.first_kept_idx)
        if cut.is_split_turn
        else []
    )
    if not to_summarize and not turn_prefix:
        return None

    preparation = Preparation(
        first_kept_idx=cut.first_kept_idx,
        is_split_turn=cut.is_split_turn,
        previous_summary=previous_summary,
        tokens_before=estimator.estimate_messages(messages),
        file_ops=extract_file_ops(previous_summary, to_summarize, turn_prefix),
        history_file_ops=extract_file_ops(previous_summary, to_summarize),
        stored_turn_id=stored_turn_ending_at(messages, history_end),
    )
    preparation.messages_to_summarize, preparation.omitted_history = (
        fit_summarizer_input(
            to_summarize,
            settings.summarizer_input_budget(
                estimator, previous_summary, settings.summary_budget()
            ),
            estimator,
        )
    )
    (
        preparation.turn_prefix_messages,
        preparation.omitted_turn_prefix,
    ) = fit_summarizer_input(
        turn_prefix,
        settings.summarizer_input_budget(estimator, "", settings.turn_prefix_budget()),
        estimator,
    )
    return preparation


def fit_summarizer_input(
    messages: list[Message], budget: int, estimator: Estimator
) -> tuple[list[Message], int]:
    """Keep newest transcript messages that fit; always retain the newest one."""
    if budget <= 0:
        return messages, 0
    used = 0
    for index in range(len(messages) - 1, -1, -1):
        used += estimator.estimate_string(serialize_conversation([messages[index]]))
        if used > budget and index < len(messages) - 1:
            return messages[index + 1 :], index + 1
    return messages, 0


def stored_turn_ending_at(messages: list[Message], end: int) -> str:
    """Return the stored turn ID only when the summarized range ends at its boundary."""
    if end <= 0 or end > len(messages):
        return ""
    turn_id = messages[end - 1].turn_id
    if not turn_id:
        return ""
    if end < len(messages) and messages[end].turn_id == turn_id:
        return ""
    return turn_id


def apply_compaction(
    messages: list[Message], preparation: Preparation, summary: str
) -> list[Message]:
    """Rebuild context as the system prompt, summary checkpoint, and verbatim tail."""
    tail_start = min(max(preparation.first_kept_idx, 0), len(messages))
    output = []
    if history_start(messages) == 1:
        output.append(messages[0])
    output.append(summary_message(summary))
    output.extend(messages[tail_start:])
    return output


def summary_message(summary: str) -> Message:
    return Message(
        role="user",
        kind=MESSAGE_KIND_COMPACTION_SUMMARY,
        content=SUMMARY_PREFIX + summary + SUMMARY_SUFFIX,
    )


def unwrap_summary(content: str) -> str:
    start = content.find("<summary>")
    if start < 0:
        return _trim_go_space(content)
    start += len("<summary>")
    end = content.rfind("</summary>")
    if end < start:
        return _trim_go_space(content[start:])
    return _trim_go_space(content[start:end])


def clone_range(messages: list[Message], start: int, end: int) -> list[Message]:
    start = max(start, 0)
    end = min(end, len(messages))
    if start >= end:
        return []
    return list(messages[start:end])
