"""Safe public classification of document-reader failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import grpc
import requests

from .domain_reader import DocReaderUnavailableError


DOCREADER_TIMEOUT = "DOCREADER_TIMEOUT"
DOCREADER_UNAVAILABLE = "DOCREADER_UNAVAILABLE"
DOCREADER_PARSE_FAILED = "DOCREADER_PARSE_FAILED"


@dataclass(frozen=True)
class DocReaderFailure:
    """Stable public code/message pair; raw transport details stay internal."""

    code: str
    message: str


_TIMEOUT_MESSAGE = (
    "Document parsing service timed out. "
    "Check service health and load before retrying."
)
_UNAVAILABLE_MESSAGE = (
    "Cannot connect to the document parsing service, or the connection was "
    "interrupted. Check that DocReader is running and healthy, then retry."
)
_PARSE_MESSAGE = (
    "Document parsing failed. Check the file format and the DocReader logs "
    "for this attempt."
)


def _grpc_code(error: BaseException) -> Optional[grpc.StatusCode]:
    code = getattr(error, "code", None)
    if not callable(code):
        return None
    try:
        value = code()
    except Exception:
        return None
    return value if isinstance(value, grpc.StatusCode) else None


def classify_docreader_failure(error: BaseException) -> DocReaderFailure:
    """Map transport/application exceptions to safe public failure details."""

    errors = [error]
    cause = getattr(error, "cause", None)
    if isinstance(cause, BaseException):
        errors.append(cause)

    if "docreader call timeout" in str(error).lower():
        return DocReaderFailure(DOCREADER_TIMEOUT, _TIMEOUT_MESSAGE)
    if any(
        isinstance(candidate, (TimeoutError, requests.Timeout))
        or _grpc_code(candidate) == grpc.StatusCode.DEADLINE_EXCEEDED
        for candidate in errors
    ):
        return DocReaderFailure(DOCREADER_TIMEOUT, _TIMEOUT_MESSAGE)

    if isinstance(error, DocReaderUnavailableError) or any(
        isinstance(candidate, (OSError, requests.ConnectionError))
        or _grpc_code(candidate) == grpc.StatusCode.UNAVAILABLE
        for candidate in errors
    ):
        return DocReaderFailure(DOCREADER_UNAVAILABLE, _UNAVAILABLE_MESSAGE)

    return DocReaderFailure(DOCREADER_PARSE_FAILED, _PARSE_MESSAGE)
