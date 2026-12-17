"""Operator-facing failure classification for document parser calls.

This mirrors Go's ``docReaderFailure`` and ``parseFailureMessageForEngine``
without taking a dependency on a particular gRPC implementation.
"""

from __future__ import annotations

from typing import Final

DOCREADER_TIMEOUT: Final = "DOCREADER_TIMEOUT"
DOCREADER_UNAVAILABLE: Final = "DOCREADER_UNAVAILABLE"
DOCREADER_PARSE_FAILED: Final = "DOCREADER_PARSE_FAILED"

_CONTAINER_ENGINES = frozenset({"", "builtin", "markitdown"})


def docreader_failure(error: BaseException) -> tuple[str, str]:
    """Map a timeout, connection failure, or parser error to stable UI text."""
    code_name = _grpc_code_name(error)
    message = str(error).lower()
    if (
        isinstance(error, TimeoutError)
        or code_name == "DEADLINE_EXCEEDED"
        or "docreader call timeout" in message
    ):
        return (
            DOCREADER_TIMEOUT,
            "Document parsing service timed out. Check service health and load before retrying.",
        )
    if isinstance(error, OSError) or code_name == "UNAVAILABLE":
        return (
            DOCREADER_UNAVAILABLE,
            "Cannot connect to the document parsing service, or the connection was interrupted. "
            "Check that DocReader is running and healthy, then retry.",
        )
    return (
        DOCREADER_PARSE_FAILED,
        "Document parsing failed. Check the file format and the DocReader logs for this attempt.",
    )


def parse_failure_message_for_engine(engine: str, error: BaseException) -> str:
    """Avoid directing Go-native parser failures to the DocReader container."""
    if engine in _CONTAINER_ENGINES:
        return ""
    return f"Document parsing failed in the {engine} engine: {error}"


def _grpc_code_name(error: BaseException) -> str:
    code = getattr(error, "code", None)
    if callable(code):
        try:
            code = code()
        except Exception:
            return ""
    if code is None:
        return ""
    name = getattr(code, "name", None)
    if isinstance(name, str):
        return name.upper()
    return str(code).rsplit(".", 1)[-1].upper()


__all__ = [
    "DOCREADER_PARSE_FAILED",
    "DOCREADER_TIMEOUT",
    "DOCREADER_UNAVAILABLE",
    "docreader_failure",
    "parse_failure_message_for_engine",
]
