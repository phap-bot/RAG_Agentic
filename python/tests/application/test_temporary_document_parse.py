from io import BytesIO
from types import SimpleNamespace

import pytest

from rag_agentic.application.temporary_document_parse import (
    parse_temporary_document,
)


class FileService:
    def __init__(self, data=None, error=None):
        self.data = data
        self.error = error
        self.refs = []
        self.file = None

    def get_file(self, resource_ref):
        self.refs.append(resource_ref)
        if self.error:
            raise self.error
        self.file = BytesIO(self.data)
        return self.file


def request_factory(**fields):
    return SimpleNamespace(**fields)


def test_temporary_document_reads_capped_file_and_passes_through_plain_text():
    files = FileService(b"abcdef")

    parsed = parse_temporary_document(
        files,
        object(),
        None,
        tenant_id=8,
        resource_ref="workspace/files/note.txt",
        file_name="note.txt",
        file_type=".txt",
        max_file_bytes=3,
        request_factory=request_factory,
    )

    assert files.refs == ["workspace/files/note.txt"]
    assert files.file.closed
    assert parsed.content == "abcd"  # Go reads the limit plus one byte.
    assert parsed.image_refs is None
    assert parsed.metadata == {"parser": "plain_text"}


def test_temporary_document_resolves_engine_and_dispatches_docreader_request():
    files = FileService(b"%PDF-data")
    captured = {}
    image = object()

    class Reader:
        def read(self, request, *, timeout=None):
            captured["request"] = request
            captured["timeout"] = timeout
            return SimpleNamespace(
                markdown_content="# Parsed\r\ncontent",
                image_refs=[image],
                metadata={"page_count": "2"},
                source_blocks=None,
                error="",
            )

    parsed = parse_temporary_document(
        files,
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pdf-ref",
        file_name="scan.pdf",
        file_type=".pdf",
        processing_options={"parser_engine": "auto"},
        parser_engine_config={
            "chat_parser_engine_rules": [
                {"file_types": ["PDF"], "engine": " mineru "}
            ]
        },
        parser_engine_overrides={"mineru_endpoint": "http://mineru"},
        request_factory=request_factory,
    )

    request = captured["request"]
    assert request.file_content == b"%PDF-data"
    assert request.file_name == "scan.pdf"
    assert request.file_type == "pdf"
    assert request.parser_engine == "mineru"
    assert request.parser_engine_overrides == {"mineru_endpoint": "http://mineru"}
    assert parsed.content == "# Parsed\ncontent"
    assert parsed.image_refs == [image]
    assert parsed.metadata == {"page_count": "2", "parser": "mineru"}


def test_temporary_document_uses_markitdown_default_for_presentation_files():
    captured = {}

    class Reader:
        def read(self, request, *, timeout=None):
            captured["engine"] = request.parser_engine
            return SimpleNamespace(
                markdown_content="slides",
                image_refs=None,
                metadata={},
                source_blocks=None,
                error="",
            )

    parsed = parse_temporary_document(
        FileService(b"pptx"),
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pptx-ref",
        file_name="deck.pptx",
        file_type=".pptx",
        request_factory=request_factory,
    )

    assert captured["engine"] == "markitdown"
    assert parsed.metadata == {"parser": "markitdown"}


def test_temporary_document_wraps_file_and_reader_errors():
    with pytest.raises(RuntimeError, match="open source file: missing"):
        parse_temporary_document(
            FileService(error=OSError("missing")),
            object(),
            None,
            tenant_id=8,
            resource_ref="gone",
            file_name="doc.pdf",
            file_type=".pdf",
            request_factory=request_factory,
        )

    class Reader:
        def read(self, _request, *, timeout=None):
            return SimpleNamespace(error="unsupported archive")

    with pytest.raises(RuntimeError, match="parse document: unsupported archive"):
        parse_temporary_document(
            FileService(b"pdf"),
            Reader(),
            None,
            tenant_id=8,
            resource_ref="ref",
            file_name="doc.pdf",
            file_type=".pdf",
            request_factory=request_factory,
        )
