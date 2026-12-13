"""Request-local aliases for durable resource references.

The codec follows ``internal/modelcontext/resources.go``. The Go implementation
remains the compatibility reference while Python runtime wiring is transferred.
"""

from __future__ import annotations

from copy import deepcopy
import re
from collections.abc import Sequence

from rag_agentic.models.api import LLMToolCall, Message
from rag_agentic.models.model_context import BidirectionalHandleTable


_STORED_REFERENCE = re.compile(
    r"resource://[0-9A-Za-z_-]{22}|"
    r"(?:storage://[0-9A-Za-z_-]+/)?"
    r"(?:local|minio|cos|tos|s3|oss|ks3|obs)://[^\s)\]>\"']+|"
    r"summary/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_RESOURCE_HANDLE = re.compile(r"res://\d+")
_RESOURCE_PREFIX = "res://"


class ResourceRegistry:
    """Map durable URLs and wiki summary slugs to request-scoped ``res://`` handles."""

    def __init__(self) -> None:
        self._table: BidirectionalHandleTable[None] = BidirectionalHandleTable(
            _RESOURCE_PREFIX, width=4, start=1
        )

    def encode_text(self, text: str) -> str:
        """Replace recognized durable references with stable request-local handles."""
        if not text:
            return text
        return _STORED_REFERENCE.sub(
            lambda match: self._table.register(match.group(0), match.group(0), None),
            text,
        )

    def decode_text(self, text: str) -> str:
        """Restore known handles using longest-first substring replacement."""
        if not text:
            return text
        pairs = sorted(self._table.pairs(), key=lambda pair: len(pair.handle), reverse=True)
        for pair in pairs:
            text = text.replace(pair.handle, pair.value)
        return text

    def encode_messages(self, messages: Sequence[Message]) -> list[Message]:
        """Encode text-bearing message fields on a copy, preserving binary fields."""
        if not messages:
            return messages if isinstance(messages, list) else []
        encoded = deepcopy(list(messages))
        for message in encoded:
            message.content = self.encode_text(message.content)
            reasoning_before = message.reasoning_content
            message.reasoning_content = self.encode_text(reasoning_before)
            if (
                message.reasoning_content != reasoning_before
                and message.reasoning_signature.startswith("anthropic-messages:")
                and message.reasoning_signature.removeprefix("anthropic-messages:")
            ):
                message.reasoning_signature = ""
            for part in message.multi_content:
                part.text = self.encode_text(part.text)
            for call in message.tool_calls:
                call.function.arguments = self.encode_text(call.function.arguments)
        return encoded

    def decode_tool_calls(self, tool_calls: Sequence[LLMToolCall]) -> None:
        """Restore resource aliases in model-generated tool-call JSON arguments."""
        for call in tool_calls:
            call.function.arguments = self.decode_text(call.function.arguments)

    def strip_orphan_handles(self, text: str) -> str:
        """Remove resource-shaped handles that have no durable backing."""
        return _RESOURCE_HANDLE.sub("", text) if text else text

    def orphan_handles(self, decoded_text: str) -> list[str]:
        """Return distinct unresolved handle-shaped tokens in encounter order."""
        if not decoded_text:
            return []
        orphans: list[str] = []
        seen: set[str] = set()
        for match in _RESOURCE_HANDLE.finditer(decoded_text):
            handle = match.group(0)
            if handle not in seen and not self._table.has(handle):
                seen.add(handle)
                orphans.append(handle)
        return orphans

    def _handles(self) -> list[str]:
        return [pair.handle for pair in self._table.pairs()]


class ResourceStreamDecoder:
    """Restore registered aliases without exposing a partial alias between chunks."""

    def __init__(self, registry: ResourceRegistry) -> None:
        self._registry = registry
        self._pending = ""

    def feed(self, chunk: str) -> str:
        combined = self._pending + chunk
        self._pending = ""
        hold = self._hold_length(combined)
        if 0 < hold <= len(combined):
            self._pending = combined[-hold:]
            combined = combined[:-hold]
        return self._registry.decode_text(combined)

    def flush(self) -> str:
        pending, self._pending = self._pending, ""
        return self._registry.decode_text(pending)

    def _hold_length(self, combined: str) -> int:
        hold = 0
        for handle in self._registry._handles():
            for size in range(1, len(handle)):
                if size > hold and combined.endswith(handle[:size]):
                    hold = size
        return hold


class OrphanResourceStreamFilter:
    """Drop unresolved resource aliases only after the known alias stage has run."""

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, chunk: str) -> str:
        combined = self._pending + chunk
        self._pending = ""
        hold = _orphan_resource_hold_length(combined)
        if 0 < hold <= len(combined):
            self._pending = combined[-hold:]
            combined = combined[:-hold]
        return _RESOURCE_HANDLE.sub("", combined)

    def flush(self) -> str:
        pending, self._pending = self._pending, ""
        return _flush_orphan_resource_text(pending)


def _orphan_resource_hold_length(combined: str) -> int:
    hold_at = -1
    for size in range(1, len(_RESOURCE_PREFIX)):
        if combined.endswith(_RESOURCE_PREFIX[:size]):
            hold_at = len(combined) - size
    index = combined.rfind(_RESOURCE_PREFIX)
    if index >= 0:
        suffix = combined[index + len(_RESOURCE_PREFIX) :]
        if not suffix or suffix.isascii() and suffix.isdigit():
            hold_at = index
    return len(combined) - hold_at if hold_at >= 0 else 0


def _flush_orphan_resource_text(pending: str) -> str:
    if _RESOURCE_PREFIX.startswith(pending) and len(pending) >= len("res:"):
        return ""
    if pending.startswith(_RESOURCE_PREFIX):
        digits = pending[len(_RESOURCE_PREFIX) :]
        if not digits or digits.isascii() and digits.isdigit():
            return ""
    return _RESOURCE_HANDLE.sub("", pending)
