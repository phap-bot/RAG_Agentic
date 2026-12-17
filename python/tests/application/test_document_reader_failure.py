from enum import Enum

import pytest

from rag_agentic.application.document_reader_failure import (
    DOCREADER_PARSE_FAILED,
    DOCREADER_TIMEOUT,
    DOCREADER_UNAVAILABLE,
    docreader_failure,
    parse_failure_message_for_engine,
)


class _Code(Enum):
    DEADLINE_EXCEEDED = 1
    UNAVAILABLE = 2
    INVALID_ARGUMENT = 3


class _RPCError(Exception):
    def __init__(self, code, message="rpc failed"):
        super().__init__(message)
        self._code = code

    def code(self):
        return self._code


@pytest.mark.parametrize(
    ("error", "expected_code", "message_fragment"),
    [
        (
            TimeoutError("slow"),
            DOCREADER_TIMEOUT,
            "timed out",
        ),
        (
            _RPCError(_Code.DEADLINE_EXCEEDED),
            DOCREADER_TIMEOUT,
            "timed out",
        ),
        (
            RuntimeError("docreader call timeout after 30m"),
            DOCREADER_TIMEOUT,
            "timed out",
        ),
        (
            ConnectionError("connection reset"),
            DOCREADER_UNAVAILABLE,
            "Check that DocReader is running",
        ),
        (
            _RPCError(_Code.UNAVAILABLE),
            DOCREADER_UNAVAILABLE,
            "Check that DocReader is running",
        ),
        (
            _RPCError(_Code.INVALID_ARGUMENT),
            DOCREADER_PARSE_FAILED,
            "Check the file format",
        ),
    ],
)
def test_docreader_failure_classifies_timeout_network_and_parse_errors(
    error, expected_code, message_fragment
):
    code, message = docreader_failure(error)

    assert code == expected_code
    assert message_fragment in message


@pytest.mark.parametrize("engine", ("", "builtin", "markitdown"))
def test_container_parser_errors_keep_docreader_guidance(engine):
    assert parse_failure_message_for_engine(engine, ValueError("bad file")) == ""


@pytest.mark.parametrize(
    "engine", ("mineru", "mineru_cloud", "weknoracloud", "anydoc", "simple", "paddleocr_vl")
)
def test_native_parser_errors_name_engine_and_surface_upstream_detail(engine):
    message = parse_failure_message_for_engine(
        engine, ValueError('Unsupported file type: ".pptx"')
    )

    assert f"in the {engine} engine" in message
    assert "Unsupported file type" in message
    assert "DocReader logs" not in message
