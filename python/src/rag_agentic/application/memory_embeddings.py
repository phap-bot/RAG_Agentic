"""Memory text shaping and float32 vector utilities used by semantic recall.

Ports the pure helpers from Go's ``internal/application/service/memory/vector.go``
and the memory sanitizers/embedding codecs in ``internal/types/memory.go``.
Network calls and persistence remain application/repository responsibilities.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Sequence

from rag_agentic.application.memory_prompt import sanitize_memory_content

MEMORY_TOPIC_MAX_RUNES = 80


def sanitize_memory_topic(topic: str) -> str:
    """Normalize a readable topic and cap it at 80 Unicode code points."""
    return sanitize_memory_content(topic)[:MEMORY_TOPIC_MAX_RUNES].strip()


def usable_embedding(vector: Sequence[float]) -> bool:
    """Reject empty, non-finite, and zero-norm vectors before storage/search."""
    if not vector:
        return False
    norm = 0.0
    for value in vector:
        value = float(value)
        if not math.isfinite(value):
            return False
        norm += value * value
    return norm > 0.0


def encode_embedding(vector: Sequence[float]) -> bytes:
    """Pack float32 values in the Go backend's little-endian binary format."""
    if not vector:
        return b""
    return struct.pack(f"<{len(vector)}f", *vector)


def decode_embedding(raw: bytes | bytearray | memoryview) -> tuple[float, ...]:
    """Decode complete little-endian float32 values, ignoring trailing bytes."""
    dimensions = len(raw) // 4
    if dimensions == 0:
        return ()
    return struct.unpack_from(f"<{dimensions}f", raw)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity, or zero for incompatible/zero vectors."""
    if not left or len(left) != len(right):
        return 0.0
    dot = norm_left = norm_right = 0.0
    for x, y in zip(left, right):
        x, y = float(x), float(y)
        dot += x * y
        norm_left += x * x
        norm_right += y * y
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_left) * math.sqrt(norm_right))


def embeddable_text(
    content: str,
    topic: str = "",
    aliases: Iterable[str] = (),
) -> str:
    """Build the sanitized topic/content text and deduplicated alias suffix."""
    clean_content = sanitize_memory_content(content)
    clean_topic = sanitize_memory_topic(topic)
    text = clean_content
    if clean_topic and clean_topic != clean_content:
        text = f"{clean_topic}：{clean_content}"
    if not text:
        return ""

    seen = {text, clean_content, clean_topic}
    suffix: list[str] = []
    for alias in aliases:
        alias = sanitize_memory_topic(alias)
        if alias and alias not in seen:
            seen.add(alias)
            suffix.append(alias)
    return text + "".join(f"；{alias}" for alias in suffix)


__all__ = [
    "MEMORY_TOPIC_MAX_RUNES",
    "cosine_similarity",
    "decode_embedding",
    "embeddable_text",
    "encode_embedding",
    "sanitize_memory_topic",
    "usable_embedding",
]
