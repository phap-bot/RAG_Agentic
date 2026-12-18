"""Structured query-understanding output and intent helpers.

Ports the parsing and prompt-selection behavior from
``internal/application/service/chat_pipeline/query_understand.go``. Model
selection, history loading, and the plugin lifecycle are handled by the
query-understanding stage unit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import re


QUERY_INTENTS = frozenset(
    {
        "kb_search",
        "web_search",
        "greeting",
        "chitchat",
        "follow_up",
        "image_only",
        "doc_only",
        "summarize",
        "clarification",
    }
)

_SALVAGE_FIELD = re.compile(r'"([a-z_]+)"\s*:\s*"((?:[^"\\]|\\.)*)("?)')
_IMAGE_DESCRIPTION_KEYS = (
    "image_description",
    "image_desc",
    "image_text",
    "image_ocr_text",
    "description",
)
_OCR_KEYS = ("ocr_text", "ocr", "full_ocr", "image_ocr", "ocr_content")
_REWRITE_KEYS = ("rewrite_query", "rewritten_query", "query", "question")


@dataclass(frozen=True, slots=True)
class QueryUnderstandingOutput:
    rewrite_query: str = ""
    intent: str = ""
    image_description: str = ""


@dataclass(slots=True)
class QueryUnderstandingState:
    """The mutable fields populated by the query-understanding stage."""

    rewrite_query: str = ""
    intent: str = ""
    image_description: str = ""
    system_prompt_override: str = ""
    intent_prompt_overrides: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    query: str = ""
    answer: str = ""


def normalize_query_intent(raw: str) -> str:
    """Map common casing/separators to a known intent; unknown labels retrieve."""
    label = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return label if label in QUERY_INTENTS else ""


def parse_query_understanding_output(raw: str) -> QueryUnderstandingOutput | None:
    """Parse JSON or salvage safe fields from a truncated model response."""
    content = raw.strip()
    if not content:
        return None

    output = _parse_structured_output(content)
    if output is not None:
        return output
    return _salvage_structured_output(content)


def apply_query_understanding_output(
    state: QueryUnderstandingState, raw: str
) -> bool:
    """Apply a parsed result; malformed output leaves original state intact."""
    output = parse_query_understanding_output(raw)
    if output is None:
        return False
    if output.rewrite_query:
        state.rewrite_query = output.rewrite_query
    state.intent = output.intent
    state.image_description = output.image_description
    return True


def apply_intent_prompt_override(
    state: QueryUnderstandingState,
    global_prompts: Mapping[str, str] | None = None,
) -> bool:
    """Use a nonblank agent override first, then the global intent prompt."""
    agent_prompt = state.intent_prompt_overrides.get(state.intent)
    if agent_prompt is not None and agent_prompt.strip():
        state.system_prompt_override = agent_prompt
    if not state.system_prompt_override:
        state.system_prompt_override = (global_prompts or {}).get(state.intent, "")
    return bool(state.system_prompt_override)


def format_conversation_history(history: Sequence[ConversationTurn] | None) -> str:
    """Render turns in the exact delimited form supplied to the Go rewriter."""
    if not history:
        return ""
    return "".join(
        "------BEGIN------\n"
        f"User question: {turn.query}\n"
        f"Assistant answer: {turn.answer}\n"
        "------END------\n"
        for turn in history
    )


def _parse_structured_output(content: str) -> QueryUnderstandingOutput | None:
    parsed = _parse_json_object(content)
    if parsed is not None:
        return parsed
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None
    return _parse_json_object(content[start : end + 1])


def _parse_json_object(content: str) -> QueryUnderstandingOutput | None:
    try:
        value = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return None
    if not isinstance(value, dict):
        return None
    rewrite = _first_string(value, _REWRITE_KEYS).strip()
    intent = normalize_query_intent(_first_string(value, ("intent",)))
    description = _first_string(value, _IMAGE_DESCRIPTION_KEYS).strip()
    ocr = _first_string(value, _OCR_KEYS).strip()
    description = _merge_image_description_and_ocr(description, ocr)
    return QueryUnderstandingOutput(rewrite, intent, description)


def _salvage_structured_output(content: str) -> QueryUnderstandingOutput | None:
    fields: dict[str, str] = {}
    for match in _SALVAGE_FIELD.finditer(content):
        key, encoded_value, closing_quote = match.groups()
        if not closing_quote and not _is_image_description_field(key):
            continue
        try:
            decoded = json.loads('"' + encoded_value + '"')
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(decoded, str):
            fields[key] = decoded
    if not fields:
        return None
    return _parse_json_object(json.dumps(fields, ensure_ascii=False))


def _first_string(value: Mapping[str, object], keys: Sequence[str]) -> str:
    for key in keys:
        item = value.get(key)
        if isinstance(item, str):
            return item
    return ""


def _is_image_description_field(key: str) -> bool:
    return key.startswith("image_") or key == "description"


def _merge_image_description_and_ocr(description: str, ocr: str) -> str:
    if not description:
        return ocr
    if not ocr or ocr in description:
        return description
    return description + "\n\n[OCR]\n" + ocr


__all__ = [
    "QUERY_INTENTS",
    "ConversationTurn",
    "QueryUnderstandingOutput",
    "QueryUnderstandingState",
    "apply_intent_prompt_override",
    "apply_query_understanding_output",
    "format_conversation_history",
    "normalize_query_intent",
    "parse_query_understanding_output",
]
