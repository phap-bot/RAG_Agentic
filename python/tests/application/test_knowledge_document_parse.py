from io import BytesIO
from types import SimpleNamespace

import pytest

from rag_agentic.application import knowledge_document_parse as parse_module
from rag_agentic.application.knowledge_document_parse import (
    parse_knowledge_document,
    prepare_knowledge_process_source,
)
from rag_agentic.application.knowledge_process_source import (
    DocumentSourceKind,
    DownloadedSource,
)
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.models.parser_engine import ChunkingConfig, ParserEngineRule


class FileStore:
    def __init__(self, data=b"document"):
        self.data = data
        self.refs = []
        self.source = None
        self.saved = []

    def get_file(self, resource_ref):
        self.refs.append(resource_ref)
        self.source = BytesIO(self.data)
        return self.source

    def save_bytes(self, data, tenant_id, file_name, temp=False):
        self.saved.append((data, tenant_id, file_name, temp))
        self.data = data
        return f"tenant/{tenant_id}/{file_name}"


class Reader:
    def __init__(self, result=None):
        self.result = result or SimpleNamespace(
            markdown_content="parsed", image_refs=[], metadata={}, error=""
        )
        self.requests = []

    def read(self, request, *, timeout=None):
        self.requests.append((request, timeout))
        return self.result


def test_file_parse_resolves_engine_merges_overrides_and_closes_file(monkeypatch):
    monkeypatch.setattr(parse_module, "validate_parser_engine_override_urls", lambda _: None)
    files = FileStore(b"pdf bytes")
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/file.pdf",
        file_name="file.pdf",
        file_type="pdf",
        title="Report",
        request_id="request-1",
        chunking_config=ChunkingConfig(
            parser_engine_rules=[ParserEngineRule(file_types=(".PDF",), engine="mineru")]
        ),
        tenant_parser_overrides={"mineru_endpoint": "https://parser.example"},
        document_parser_overrides={"mineru_enable_ocr": "false"},
        timeout=17,
    )

    request, timeout = reader.requests[0]
    assert result is reader.result
    assert files.refs == ["tenant/file.pdf"]
    assert files.source.closed
    assert request.file_content == b"pdf bytes"
    assert request.file_name == "file.pdf"
    assert request.file_type == "pdf"
    assert request.title == "Report"
    assert request.request_id == "request-1"
    assert request.parser_engine == "mineru"
    assert request.parser_engine_overrides == {
        "mineru_endpoint": "https://parser.example",
        "mineru_enable_ocr": "false",
    }
    assert timeout == 17


def test_url_parse_uses_url_engine_rule_without_loading_a_file(monkeypatch):
    monkeypatch.setattr(parse_module, "validate_url_for_ssrf", lambda _: None)
    monkeypatch.setattr(parse_module, "validate_parser_engine_override_urls", lambda _: None)
    files = FileStore()
    reader = Reader()

    parse_knowledge_document(
        files,
        reader,
        url="https://example.com/article",
        file_name="article.html",
        file_type="html",
        chunking_config=ChunkingConfig(
            parser_engine_rules=[ParserEngineRule(file_types=("url",), engine="builtin")]
        ),
    )

    request, _timeout = reader.requests[0]
    assert files.refs == []
    assert request.url == "https://example.com/article"
    assert request.file_content == b""
    assert request.parser_engine == "builtin"


def test_url_is_validated_before_reader_dispatch(monkeypatch):
    calls = []

    def reject(url):
        calls.append(url)
        raise ValueError("URL is not allowed")

    monkeypatch.setattr(parse_module, "validate_url_for_ssrf", reject)
    reader = Reader()

    with pytest.raises(ValueError, match="URL is not allowed"):
        parse_knowledge_document(
            FileStore(), reader, url="http://127.0.0.1/private", chunking_config=ChunkingConfig()
        )

    assert calls == ["http://127.0.0.1/private"]
    assert reader.requests == []


def test_prepare_file_url_downloads_persists_and_parses(monkeypatch):
    monkeypatch.setattr(
        parse_module,
        "download_file_url",
        lambda *_args, **_kwargs: DownloadedSource(b"remote pdf", "report.pdf", "pdf"),
    )
    files = FileStore()
    reader = Reader()
    payload = DocumentProcessPayload(
        request_id="request-1",
        tenant_id=42,
        file_url="https://files.example/report",
        url="https://ignored.example",
        passages=["also ignored"],
    )

    prepared = prepare_knowledge_process_source(
        files, reader, payload, chunking_config=ChunkingConfig(), title="Annual report"
    )

    assert prepared.kind == DocumentSourceKind.FILE_URL
    assert prepared.payload.file_path == "tenant/42/report.pdf"
    assert prepared.payload.file_name == "report.pdf"
    assert prepared.payload.file_type == "pdf"
    assert files.saved == [(b"remote pdf", 42, "report.pdf", True)]
    assert reader.requests[0][0].file_content == b"remote pdf"
    assert reader.requests[0][0].title == "Annual report"


def test_prepare_file_url_rejects_unsupported_type_before_storage(monkeypatch):
    monkeypatch.setattr(
        parse_module,
        "download_file_url",
        lambda *_args, **_kwargs: DownloadedSource(b"bad", "drop.exe", "exe"),
    )
    files = FileStore()
    reader = Reader()
    with pytest.raises(ValueError, match="unsupported file type: exe"):
        prepare_knowledge_process_source(
            files,
            reader,
            DocumentProcessPayload(tenant_id=42, file_url="https://files.example/drop"),
            chunking_config=ChunkingConfig(),
        )
    assert files.saved == []
    assert reader.requests == []


def test_prepare_url_dispatches_parser_without_storage():
    files = FileStore()
    reader = Reader()
    prepared = prepare_knowledge_process_source(
        files,
        reader,
        DocumentProcessPayload(url="https://example.com/page"),
        chunking_config=ChunkingConfig(),
    )
    assert prepared.kind == DocumentSourceKind.URL
    assert reader.requests[0][0].url == "https://example.com/page"
    assert files.saved == []
    assert files.refs == []


def test_prepare_passages_returns_direct_chunks_without_parser():
    reader = Reader()
    prepared = prepare_knowledge_process_source(
        FileStore(),
        reader,
        DocumentProcessPayload(passages=["猫😀", "", "text"]),
        chunking_config=ChunkingConfig(),
    )
    assert prepared.kind == DocumentSourceKind.PASSAGES
    assert [(chunk.seq, chunk.start, chunk.end) for chunk in prepared.passage_chunks] == [
        (0, 0, 2),
        (2, 2, 6),
    ]
    assert reader.requests == []


def test_file_is_closed_when_reading_fails():
    files = FileStore()
    reader = Reader()
    source = _BrokenReader()
    files.get_file = lambda _ref: source

    with pytest.raises(OSError, match="read failed"):
        parse_knowledge_document(
            files,
            reader,
            resource_ref="tenant/file.pdf",
            chunking_config=ChunkingConfig(),
        )

    assert source.closed
    assert reader.requests == []


class _BrokenReader(BytesIO):
    def read(self, *_args):
        raise OSError("read failed")


def test_unsupported_document_override_is_rejected_before_file_access():
    files = FileStore()
    reader = Reader()

    with pytest.raises(ValueError, match="Unsupported per-document parser option"):
        parse_knowledge_document(
            files,
            reader,
            resource_ref="tenant/file.pdf",
            chunking_config=ChunkingConfig(),
            document_parser_overrides={"mineru_endpoint": "https://attacker.example"},
        )

    assert files.refs == []
    assert reader.requests == []


def test_xlsx_header_rule_is_forwarded_only_for_builtin_parser():
    files = FileStore()
    reader = Reader()

    parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/report.xlsx",
        file_name="report.xlsx",
        file_type="xlsx",
        chunking_config=ChunkingConfig(
            parser_engine_rules=[
                ParserEngineRule(
                    file_types=("xlsx",),
                    engine="builtin",
                    xlsx_first_row_as_header=False,
                )
            ]
        ),
    )

    request, _timeout = reader.requests[0]
    assert request.parser_engine_overrides["xlsx_first_row_as_header"] == "false"
