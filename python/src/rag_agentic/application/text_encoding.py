"""Streaming text decoding policy shared by uploaded text and CSV readers.

Ported from ``internal/utils/textencoding/text.go``; see the repository
LICENSE for the source project's attribution and terms.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable
from threading import Event
from typing import BinaryIO


_CHUNK_SIZE = 32 * 1024
_LEGACY_ENCODINGS = ("gb18030", "cp1252")


class _ContextBinaryReader:
    def __init__(self, source: BinaryIO, cancellation_event: Event | None) -> None:
        self._source = source
        self._cancellation_event = cancellation_event

    def read(self, size: int = -1) -> bytes:
        if self._cancellation_event is not None and self._cancellation_event.is_set():
            raise InterruptedError("text read cancelled")
        return self._source.read(size)


class _TranscodingReader:
    """Expose incrementally decoded UTF-8 bytes without owning the source."""

    def __init__(
        self,
        source: BinaryIO,
        encoding: str,
        cancellation_event: Event | None,
    ) -> None:
        self._source = _ContextBinaryReader(source, cancellation_event)
        self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self._buffer = bytearray()
        self._finished = False

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size < 0:
            while not self._finished:
                self._fill()
            output = bytes(self._buffer)
            self._buffer.clear()
            return output

        while len(self._buffer) < size and not self._finished:
            self._fill()
        output = bytes(self._buffer[:size])
        del self._buffer[:size]
        return output

    def _fill(self) -> None:
        chunk = self._source.read(_CHUNK_SIZE)
        if chunk:
            self._buffer.extend(self._decoder.decode(chunk, final=False).encode("utf-8"))
            return
        self._buffer.extend(self._decoder.decode(b"", final=True).encode("utf-8"))
        self._finished = True


def _rewind(source: BinaryIO) -> None:
    source.seek(0)


def _candidate_is_valid(
    source: BinaryIO,
    encoding: str,
    read_chunk: Callable[[int], bytes],
) -> bool:
    decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
    _rewind(source)
    while chunk := read_chunk(_CHUNK_SIZE):
        if "\ufffd" in decoder.decode(chunk, final=False):
            return False
    return "\ufffd" not in decoder.decode(b"", final=True)


def new_reader(
    source: BinaryIO,
    cancellation_event: Event | None = None,
) -> tuple[BinaryIO, bool]:
    """Return a rewinded UTF-8 byte reader and whether transcoding is needed.

    The source must be seekable and remain open until the returned reader is
    consumed. Encoding candidates are validated with bounded memory by scanning
    the complete source, matching the Go reader's decision order.
    """
    if cancellation_event is not None and cancellation_event.is_set():
        raise InterruptedError("text read cancelled")
    _rewind(source)
    head = source.read(2)
    _rewind(source)
    read_chunk = _ContextBinaryReader(source, cancellation_event).read

    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return _TranscodingReader(source, "utf-16", cancellation_event), True

    if _candidate_is_valid(source, "utf-8", read_chunk):
        _rewind(source)
        return _ContextBinaryReader(source, cancellation_event), False

    for encoding in _LEGACY_ENCODINGS:
        if _candidate_is_valid(source, encoding, read_chunk):
            _rewind(source)
            return _TranscodingReader(source, encoding, cancellation_event), True

    _rewind(source)
    return _TranscodingReader(source, "latin-1", cancellation_event), True


__all__ = ["new_reader"]
