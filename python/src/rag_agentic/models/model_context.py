"""Request-local handle primitives ported from Tencent/WeKnora's modelcontext package.

See the repository LICENSE for the upstream MIT attribution and terms.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from threading import RLock
from typing import Callable, Generic, TypeVar


Metadata = TypeVar("Metadata")
MergeMetadata = Callable[[Metadata, Metadata], Metadata | None]


@dataclass(frozen=True)
class HandlePair:
    """Snapshot row used by text encoders and decoders."""

    value: str
    handle: str


@dataclass
class _HandleEntry(Generic[Metadata]):
    value: str
    metadata: Metadata
    word_bounded: re.Pattern[str]


class BidirectionalHandleTable(Generic[Metadata]):
    """Thread-safe deduplicating handle allocator used by registry codecs."""

    def __init__(self, prefix: str, width: int = 0, start: int = 1) -> None:
        self.prefix = prefix
        self.width = width
        self._next = start
        self._lock = RLock()
        self._handle_by_key: dict[str, str] = {}
        self._entry_by_handle: dict[str, _HandleEntry[Metadata]] = {}

    def register(
        self,
        key: str,
        value: str,
        metadata: Metadata,
        merge: MergeMetadata[Metadata] | None = None,
    ) -> str:
        if not key:
            return ""
        with self._lock:
            handle = self._handle_by_key.get(key)
            if handle is not None:
                if merge is not None:
                    entry = self._entry_by_handle[handle]
                    merged = merge(entry.metadata, metadata)
                    if merged is not None:
                        entry.metadata = merged
                return handle

            number = f"{self._next:0{self.width}d}" if self.width > 0 else str(self._next)
            self._next += 1
            handle = self.prefix + number
            self._handle_by_key[key] = handle
            self._entry_by_handle[handle] = _HandleEntry(
                value=value,
                metadata=metadata,
                word_bounded=re.compile(r"\b" + re.escape(handle) + r"\b", re.ASCII),
            )
            return handle

    def handle_for_key(self, key: str) -> tuple[str, bool]:
        with self._lock:
            handle = self._handle_by_key.get(key)
            return (handle, True) if handle is not None else ("", False)

    def resolve(self, handle: str) -> tuple[str, Metadata | None, bool]:
        with self._lock:
            entry = self._entry_by_handle.get(handle)
            if entry is None:
                return "", None, False
            return entry.value, entry.metadata, True

    def has(self, handle: str) -> bool:
        with self._lock:
            return handle in self._entry_by_handle

    def size(self) -> int:
        with self._lock:
            return len(self._entry_by_handle)

    def pairs(self) -> list[HandlePair]:
        with self._lock:
            return [
                HandlePair(value=entry.value, handle=handle)
                for handle, entry in self._entry_by_handle.items()
            ]

    def encode_known_text(self, text: str) -> str:
        if not text:
            return text
        pairs = sorted(self.pairs(), key=lambda item: len(item.value), reverse=True)
        for item in pairs:
            text = text.replace(item.value, item.handle)
        return text

    def decode_known_text(self, text: str) -> str:
        if not text:
            return text
        with self._lock:
            entries = list(self._entry_by_handle.items())
        entries.sort(key=lambda item: len(item[0]), reverse=True)
        for handle, entry in entries:
            text = entry.word_bounded.sub(lambda _match, value=entry.value: value, text)
        return text


class HandleTable:
    """Public invocation-local handle namespace such as ``i1`` or ``ref-1``."""

    def __init__(self, prefix: str, width: int, start: int) -> None:
        self._table: BidirectionalHandleTable[None] = BidirectionalHandleTable(
            prefix, width, start
        )

    def register(self, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        return self._table.register(value, value, None)

    def handle(self, value: str) -> tuple[str, bool]:
        return self._table.handle_for_key(value)

    def resolve(self, handle: str) -> tuple[str, bool]:
        value, _metadata, found = self._table.resolve(handle.strip())
        return value, found

    def empty(self) -> bool:
        return self._table.size() == 0

    def __len__(self) -> int:
        return self._table.size()

    def encode_known_text(self, text: str) -> str:
        return self._table.encode_known_text(text)

    def decode_known_text(self, text: str) -> str:
        return self._table.decode_known_text(text)
