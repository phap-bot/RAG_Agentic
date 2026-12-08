"""Incrementally decode one string field from model-emitted JSON fragments.

Ported from Tencent/WeKnora's
``internal/models/api/json_field_extractor.go`` (see the repository LICENSE).
"""

from __future__ import annotations


class JSONFieldExtractor:
    """Extract and JSON-unescape one named string while arguments stream in."""

    def __init__(self, field_name: str):
        self.field_name = field_name
        self._buffer = bytearray()
        self._value_start = -1
        self._last_emit = 0
        self.is_done = False

    def feed(self, args_delta: str) -> str:
        if self.is_done:
            return ""
        self._buffer.extend(args_delta.encode("utf-8"))
        if self._value_start < 0:
            value_start = self._find_field_value_start(self._buffer, self.field_name)
            if value_start < 0:
                return ""
            self._value_start = value_start
            self._last_emit = value_start

        safe_end, finished = self._find_safe_end(self._buffer, self._last_emit)
        if safe_end <= self._last_emit:
            if finished:
                self.is_done = True
            return ""
        chunk = self._unescape_json_string(bytes(self._buffer[self._last_emit : safe_end]))
        self._last_emit = safe_end
        if finished:
            self.is_done = True
        return chunk

    @staticmethod
    def _find_field_value_start(buffer: bytearray, field_name: str) -> int:
        key = f'"{field_name}"'.encode("utf-8")
        offset = 0
        while offset < len(buffer):
            index = buffer.find(key, offset)
            if index < 0:
                return -1
            pos = index + len(key)
            offset = pos
            while pos < len(buffer) and buffer[pos] in b" \t\n\r":
                pos += 1
            if pos >= len(buffer):
                return -1
            if buffer[pos] != ord(":"):
                continue
            pos += 1
            while pos < len(buffer) and buffer[pos] in b" \t\n\r":
                pos += 1
            if pos >= len(buffer):
                return -1
            if buffer[pos] == ord('"'):
                return pos + 1
        return -1

    @classmethod
    def _find_safe_end(cls, value: bytearray, start: int) -> tuple[int, bool]:
        index = start
        while index < len(value):
            char = value[index]
            if char == ord("\\"):
                if index + 1 >= len(value):
                    return index, False
                escaped = value[index + 1]
                if escaped == ord("u"):
                    if index + 5 >= len(value):
                        return index, False
                    codepoint = cls._unicode_escape(bytes(value[index + 2 : index + 6]).decode("ascii"))
                    if cls._is_high_surrogate(codepoint):
                        remaining = value[index + 6 :]
                        if remaining in (b"", b"\\") or (remaining.startswith(b"\\u") and len(remaining) < 6):
                            return index, False
                        if (
                            len(remaining) >= 6
                            and remaining.startswith(b"\\u")
                            and cls._is_low_surrogate(cls._unicode_escape(bytes(remaining[2:6]).decode("ascii")))
                        ):
                            index += 12
                            continue
                    index += 6
                else:
                    index += 2
            elif char == ord('"'):
                return index, True
            else:
                if char < 0x80:
                    index += 1
                elif char < 0xE0:
                    index += 2
                elif char < 0xF0:
                    index += 3
                else:
                    index += 4
        return index, False

    @classmethod
    def _unescape_json_string(cls, raw: bytes) -> str:
        value = raw.decode("utf-8")
        if "\\" not in value:
            return value
        result: list[str] = []
        index = 0
        simple_escapes = {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "b": "\b",
            "f": "\f",
        }
        while index < len(value):
            if value[index] == "\\" and index + 1 < len(value):
                escaped = value[index + 1]
                if escaped in simple_escapes:
                    result.append(simple_escapes[escaped])
                    index += 2
                    continue
                if escaped == "u" and index + 5 < len(value):
                    codepoint = cls._unicode_escape(value[index + 2 : index + 6])
                    if (
                        cls._is_high_surrogate(codepoint)
                        and index + 11 < len(value)
                        and value[index + 6 : index + 8] == "\\u"
                    ):
                        low = cls._unicode_escape(value[index + 8 : index + 12])
                        if cls._is_low_surrogate(low):
                            combined = 0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00)
                            result.append(chr(combined))
                            index += 12
                            continue
                    result.append("\ufffd" if cls._is_surrogate(codepoint) else chr(codepoint))
                    index += 6
                    continue
                # Match the Go decoder's conservative handling of invalid escapes.
                result.append("\\")
                index += 1
                continue
            result.append(value[index])
            index += 1
        return "".join(result)

    @staticmethod
    def _unicode_escape(value: str) -> int:
        codepoint = 0
        for char in value:
            codepoint <<= 4
            if "0" <= char <= "9":
                codepoint += ord(char) - ord("0")
            elif "a" <= char <= "f":
                codepoint += ord(char) - ord("a") + 10
            elif "A" <= char <= "F":
                codepoint += ord(char) - ord("A") + 10
        return codepoint

    @staticmethod
    def _is_high_surrogate(codepoint: int) -> bool:
        return 0xD800 <= codepoint <= 0xDBFF

    @staticmethod
    def _is_low_surrogate(codepoint: int) -> bool:
        return 0xDC00 <= codepoint <= 0xDFFF

    @classmethod
    def _is_surrogate(cls, codepoint: int) -> bool:
        return cls._is_high_surrogate(codepoint) or cls._is_low_surrogate(codepoint)
