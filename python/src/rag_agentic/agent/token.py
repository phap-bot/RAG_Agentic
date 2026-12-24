"""Token estimation for LLM context management.

Ports the Go backend token estimator. Provider usage remains the source of
truth; this estimates message deltas and first-turn context with cl100k, then
calibrates text counts from reported usage.
"""

from __future__ import annotations

import json
import math
from threading import Lock
from typing import Any, Mapping

import tiktoken

from rag_agentic.models.api import Message, Tool


PER_MESSAGE_OVERHEAD = 3
PER_CONVERSATION_TAIL = 3
PER_TOOL_CALL_OVERHEAD = 4
PER_TOOL_DEF_OVERHEAD = 8
ESTIMATED_IMAGE_TOKENS = 1200
MIN_SCALE = 0.5
MAX_SCALE = 1.5


class Estimator:
    """Estimate prompt tokens, including replayed model state and images."""

    def __init__(self, *, encoding=None) -> None:
        self._encoding = encoding or tiktoken.get_encoding("cl100k_base")
        self._scale_lock = Lock()
        self._scale = 1.0

    @property
    def scale(self) -> float:
        with self._scale_lock:
            return self._scale

    def set_scale(self, scale: float) -> None:
        if scale <= 0 or math.isnan(scale):
            scale = 1.0
        scale = min(max(scale, MIN_SCALE), MAX_SCALE)
        with self._scale_lock:
            self._scale = scale

    def unscaled(self) -> Estimator:
        return Estimator(encoding=self._encoding)

    def estimate_string(self, text: str) -> int:
        if not text:
            return 0
        try:
            count = len(self._encoding.encode(text))
        except (ValueError, TypeError):
            # Go len(s) counts UTF-8 bytes, not Unicode code points.
            # surrogatepass keeps malformed model text measurable instead of
            # letting the fallback encoder raise while deciding compaction.
            count = (len(text.encode("utf-8", errors="surrogatepass")) + 3) // 4
        scale = self.scale
        if scale != 1.0:
            # math.Round semantics; token counts are non-negative.
            return math.floor(count * scale + 0.5)
        return count

    def estimate_messages(self, messages: list[Message]) -> int:
        return sum(self.estimate_message(message) for message in messages) + (
            PER_CONVERSATION_TAIL
        )

    def estimate_message(self, message: Message) -> int:
        total = PER_MESSAGE_OVERHEAD
        total += self.estimate_string(message.role)
        total += self.estimate_string(message.content)
        total += self.estimate_string(message.name)
        total += self.estimate_string(message.tool_call_id)
        total += self.estimate_reasoning(message)
        total += self._estimate_image_parts(message)

        for call in message.tool_calls:
            total += self.estimate_string(call.function.name)
            total += self.estimate_string(call.function.arguments)
            total += self._estimate_provider_metadata(call.provider_metadata)
            total += PER_TOOL_CALL_OVERHEAD
        return total

    def estimate_reasoning(self, message: Message) -> int:
        text, artifacts = self._estimate_reasoning(message)
        return text + artifacts

    def estimate_reasoning_artifacts(self, message: Message) -> int:
        _, artifacts = self._estimate_reasoning(message)
        return artifacts

    def _estimate_reasoning(self, message: Message) -> tuple[int, int]:
        # Anthropic replays canonical blocks instead of the display fields
        # when the metadata decodes to the expected block-list shape.
        if "anthropic_thinking_blocks" in message.reasoning_metadata:
            blocks = _decode_anthropic_blocks(
                message.reasoning_metadata["anthropic_thinking_blocks"]
            )
            if blocks is not _INVALID:
                artifacts = self._estimate_provider_metadata(
                    {
                        key: value
                        for key, value in message.reasoning_metadata.items()
                        if key != "anthropic_redacted_thinking"
                    }
                )
                return 0, artifacts

        signature = message.reasoning_signature
        if ":" in signature:
            _, signature = signature.split(":", 1)
        artifacts = self.estimate_string(signature)
        artifacts += self._estimate_provider_metadata(message.reasoning_metadata)
        return self.estimate_string(message.reasoning_content), artifacts

    def _estimate_provider_metadata(self, metadata: Mapping[str, Any]) -> int:
        total = 0
        for key, value in metadata.items():
            total += self.estimate_string(str(key))
            total += self.estimate_string(_metadata_value_json(value))
        return total

    def _estimate_image_parts(self, message: Message) -> int:
        if not message.multi_content:
            return len(message.images) * ESTIMATED_IMAGE_TOKENS
        total = 0
        for part in message.multi_content:
            if part.image_url is not None or part.type == "image_url":
                total += ESTIMATED_IMAGE_TOKENS
            else:
                total += self.estimate_string(part.text)
        return total

    def estimate_tools(self, tools: list[Tool]) -> int:
        total = 0
        for tool in tools:
            total += self.estimate_string(tool.function.name)
            total += self.estimate_string(tool.function.description)
            parameters = tool.function.parameters
            total += self.estimate_string(
                "" if parameters is None else _metadata_value_json(parameters)
            )
            total += PER_TOOL_DEF_OVERHEAD
        return total


class _Invalid:
    pass


_INVALID = _Invalid()


def _decode_anthropic_blocks(value: Any):
    """Match Go JSON decoding into a slice of string-valued block fields."""
    if isinstance(value, (bytes, bytearray)):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return _INVALID
    elif isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return _INVALID

    if value is None:
        return []
    if not isinstance(value, list):
        return _INVALID
    fields = ("type", "Type", "thinking", "Thinking", "signature", "Signature", "data", "Data")
    for block in value:
        if not isinstance(block, Mapping):
            return _INVALID
        for field in fields:
            item = block.get(field)
            if item is not None and not isinstance(item, str):
                return _INVALID
    return value


def _metadata_value_json(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, bytearray):
        return bytes(value).decode("utf-8", errors="replace")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
