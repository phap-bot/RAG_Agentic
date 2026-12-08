"""Bounded Server-Sent Events framing for streaming model providers.

Ported from Tencent/WeKnora's ``internal/models/api/sse.go`` (see LICENSE).
The reader tolerates provider-specific packet framing while bounding event
size and fragment count.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import BinaryIO

MAX_SSE_EVENT_SIZE = 1024 * 1024
MAX_SSE_DATA_LINES = 128
_PARTIAL_JSON_NUMBER = re.compile(
    r"(?:^|[\[:,\s])(-?(?:0|[1-9]\d*)(?:\.\d*)?[eE][+-]?|-?(?:0|[1-9]\d*)\.)$"
)
_PARTIAL_JSON_LITERAL = re.compile(r"(?:^|[\[:,\s])(t|tr|tru|f|fa|fal|fals|n|nu|nul)(?:\s|$)")


@dataclass(frozen=True)
class SSEEvent:
    data: bytes = b""
    done: bool = False


class SSEReader:
    """Read ``data:`` events, including multiline JSON and adjacent packets."""

    def __init__(self, reader: BinaryIO):
        self._reader = reader
        self._first_line = True
        self._skip_lf = False
        self._pending_byte: bytes | None = None
        self._pending_data: bytes | None = None

    def _read_byte(self) -> bytes:
        if self._pending_byte is not None:
            byte, self._pending_byte = self._pending_byte, None
            return byte
        value = self._reader.read(1)
        if isinstance(value, str):
            return value.encode("utf-8")
        return value

    def _read_line(self) -> bytes | None:
        line = bytearray()
        if self._skip_lf:
            self._skip_lf = False
            byte = self._read_byte()
            if byte == b"\n":
                byte = self._read_byte()
            if byte == b"":
                return None
            if byte == b"\r":
                self._skip_lf = True
                return b""
            if byte != b"\n":
                self._pending_byte = byte

        while True:
            byte = self._read_byte()
            if byte == b"":
                if not line:
                    return None
                return bytes(line)
            if byte == b"\n":
                return bytes(line)
            if byte == b"\r":
                self._skip_lf = True
                return bytes(line)
            line.extend(byte)
            if len(line) > MAX_SSE_EVENT_SIZE:
                raise ValueError("SSE line exceeds 1 MiB")

    @staticmethod
    def _event(payload: bytes) -> SSEEvent:
        try:
            is_done = payload.decode("utf-8").strip() == "[DONE]"
        except UnicodeDecodeError:
            is_done = False
        return SSEEvent(done=True) if is_done else SSEEvent(data=payload)

    @staticmethod
    def _is_complete_packet(payload: bytes) -> bool:
        if payload.decode("utf-8", errors="replace").strip() == "[DONE]":
            return True
        try:
            json.loads(payload)
            return True
        except (json.JSONDecodeError, UnicodeDecodeError):
            return False

    @staticmethod
    def _is_incomplete_json(payload: bytes) -> bool:
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            return False
        try:
            json.loads(text)
            return False
        except json.JSONDecodeError as exc:
            stripped = text.strip()
            error_tail = text[exc.pos :].strip()
            partial_literals = ("t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul")
            if exc.msg.startswith("Unterminated string"):
                return True
            if (
                error_tail in partial_literals
                or stripped == "-"
                or _PARTIAL_JSON_LITERAL.search(error_tail)
            ):
                return True
            if _PARTIAL_JSON_NUMBER.search(stripped):
                return True
            return exc.pos >= max(0, len(text) - 1) and exc.msg.startswith(
                ("Expecting value", "Expecting property name", "Expecting ':' delimiter", "Expecting ',' delimiter")
            )

    def read_event(self) -> SSEEvent:
        """Return the next event, raising EOFError after the final payload."""
        if self._pending_data is not None:
            payload, self._pending_data = self._pending_data, None
            return self._event(payload)

        data: list[bytes] = []
        while True:
            line = self._read_line()
            if line is None:
                if data:
                    return self._event(b"\n".join(data))
                raise EOFError
            if self._first_line:
                line = line.removeprefix(b"\xef\xbb\xbf")
                self._first_line = False
            if line == b"":
                if data:
                    return self._event(b"\n".join(data))
                continue
            if not line.startswith(b"data:"):
                continue
            if len(data) >= MAX_SSE_DATA_LINES:
                raise ValueError("SSE event exceeds 128 data lines")
            payload = line[len(b"data:") :]
            if payload.startswith(b" "):
                payload = payload[1:]
            if data:
                previous = b"\n".join(data)
                if len(previous) + 1 + len(payload) > MAX_SSE_EVENT_SIZE:
                    raise ValueError("SSE event exceeds 1 MiB")
                joined = previous + b"\n" + payload
                if self._is_complete_packet(payload) and not self._is_complete_packet(joined) and not self._is_incomplete_json(joined):
                    self._pending_data = payload
                    return self._event(previous)
            data.append(payload)
            combined = b"\n".join(data)
            if self._is_complete_packet(combined) or not self._is_incomplete_json(combined):
                return self._event(combined)
