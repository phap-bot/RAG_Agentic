"""Bounded document-reader calls shared by future application callers."""

from __future__ import annotations

from typing import Optional

import grpc
import requests

from .domain_reader import (
    DocReader,
    DocReaderError,
    DocReaderRPCError,
    ReadRequest,
    ReadResult,
)


DEFAULT_DOCREADER_TIMEOUT_SECONDS = 30 * 60


class DocReaderCallTimeoutError(DocReaderError):
    """The reader did not finish within the caller's configured time budget."""

    def __init__(self, timeout: float, cause: BaseException) -> None:
        self.timeout = timeout
        self.cause = cause
        super().__init__(f"docreader call timeout after {timeout:g}s: {cause}")


def _is_deadline_error(error: BaseException) -> bool:
    if isinstance(error, (TimeoutError, requests.Timeout)):
        return True
    if isinstance(error, DocReaderRPCError):
        return error.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    code = getattr(error, "code", None)
    return callable(code) and code() == grpc.StatusCode.DEADLINE_EXCEEDED


def read_with_timeout(
    reader: DocReader,
    request: ReadRequest,
    *,
    timeout: Optional[float] = None,
) -> ReadResult:
    """Call a reader with the configured deadline and normalize timeout errors.

    The reader owns the actual RPC/HTTP timeout implementation.  This helper
    supplies the same default budget as Go's ``DocReaderCallTimeout`` and
    preserves non-timeout exceptions unchanged.
    """

    limit = DEFAULT_DOCREADER_TIMEOUT_SECONDS if timeout is None else timeout
    if limit <= 0:
        raise ValueError("timeout must be greater than zero")
    try:
        return reader.read(request, timeout=limit)
    except Exception as exc:
        if _is_deadline_error(exc):
            raise DocReaderCallTimeoutError(limit, exc) from exc
        raise
