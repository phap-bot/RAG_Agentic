from io import BytesIO
import base64
from itertools import count
from types import SimpleNamespace

from PIL import Image
import pytest

from rag_agentic.application import knowledge_document_parse as parse_module
from rag_agentic.application.knowledge_document_parse import (
    bind_knowledge_image_resources,
    parse_knowledge_document,
    prepare_knowledge_process_source,
    resolve_knowledge_document_images,
)
from rag_agentic.application.knowledge_process_source import (
    DocumentSourceKind,
    DownloadedSource,
)
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.models.parser_engine import ChunkingConfig, ParserEngineRule
from rag_agentic.application.knowledge_image_resolver import (
    KnowledgeImageResolver,
    StoredImage,
)


class FileStore:
    def __init__(self, data=b"document"):
        self.data = data
        self.refs = []
        self.source = None
        self.saved = []
        self.deleted = []

    def get_file(self, resource_ref):
        self.refs.append(resource_ref)
        self.source = BytesIO(self.data)
        return self.source

    def save_bytes(self, data, tenant_id, file_name, temp=False):
        self.saved.append((data, tenant_id, file_name, temp))
        self.data = data
        return f"tenant/{tenant_id}/{file_name}"

    def delete_file(self, storage_ref, *, timeout):
        self.deleted.append((storage_ref, timeout))


class RemoteResponse:
    def __init__(self, data):
        self.data = BytesIO(data)
        self.headers = {"Content-Type": "image/png"}
        self.closed = False

    def read(self, size=-1):
        return self.data.read(size)

    def close(self):
        self.closed = True


class RemoteImageClient:
    def __init__(self, data):
        self.data = data
        self.urls = []

    def request(self, method, url, **kwargs):
        self.urls.append((method, url, kwargs))
        return RemoteResponse(self.data)


def _png():
    output = BytesIO()
    Image.new("RGB", (128, 96), "blue").save(output, format="PNG")
    return output.getvalue()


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


def test_json_uses_native_semantic_parser_when_simple_engine_is_selected():
    files = FileStore(b'{"records":[{"id":1},{"id":2}]}')
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/export.json",
        file_name="export.json",
        file_type=".JSON",
        chunking_config=ChunkingConfig(),
    )

    assert result.markdown_content.startswith("```json\n")
    assert '"records"' in result.markdown_content
    assert result.metadata == {}
    assert files.source.closed
    assert reader.requests == []


def test_csv_uses_native_table_converter_for_default_simple_engine():
    files = FileStore(b"name,qty\npen,2\n")
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/export.csv",
        file_name="export.csv",
        file_type=".CSV",
        chunking_config=ChunkingConfig(),
    )

    assert result.markdown_content == "| name | qty |\n| --- | --- |\n| pen | 2 |\n"
    assert files.source.closed
    assert reader.requests == []


def test_csv_explicit_builtin_engine_keeps_document_reader_route():
    files = FileStore(b"name,qty\npen,2\n")
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/export.csv",
        file_name="export.csv",
        file_type="csv",
        chunking_config=ChunkingConfig(
            parser_engine_rules=[ParserEngineRule(file_types=("csv",), engine="builtin")]
        ),
    )

    assert result is reader.result
    assert reader.requests[0][0].parser_engine == "builtin"


@pytest.mark.parametrize("file_type", ["md", "markdown", "txt", "text"])
def test_simple_text_formats_use_native_text_decoder(file_type):
    files = FileStore(b"\xef\xbb\xbf# Title\n")
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref=f"tenant/document.{file_type}",
        file_name=f"document.{file_type}",
        file_type=file_type,
        chunking_config=ChunkingConfig(),
    )

    assert result.markdown_content == "\ufeff# Title\n"
    assert files.source.closed
    assert reader.requests == []


def test_simple_text_explicit_builtin_engine_keeps_document_reader_route():
    files = FileStore(b"plain text")
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/document.txt",
        file_name="document.txt",
        file_type="txt",
        chunking_config=ChunkingConfig(
            parser_engine_rules=[ParserEngineRule(file_types=("txt",), engine="builtin")]
        ),
    )

    assert result is reader.result
    assert reader.requests[0][0].parser_engine == "builtin"


def test_explicit_simple_engine_rejects_unsupported_format_without_remote_fallback():
    files = FileStore(b"pdf bytes")
    reader = Reader()

    with pytest.raises(ValueError, match="unsupported simple format: pdf"):
        parse_knowledge_document(
            files,
            reader,
            resource_ref="tenant/document.pdf",
            file_name="document.pdf",
            file_type="pdf",
            chunking_config=ChunkingConfig(
                parser_engine_rules=[
                    ParserEngineRule(file_types=("pdf",), engine="simple")
                ]
            ),
        )

    assert reader.requests == []


def test_standalone_image_uses_native_image_reference():
    files = FileStore(_png())
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/chart.png",
        file_name="chart.png",
        file_type="png",
        chunking_config=ChunkingConfig(),
    )

    assert result.markdown_content == "![chart.png](images/chart.png)"
    assert result.image_refs[0].image_data == files.data
    assert result.image_refs[0].is_original is True
    assert reader.requests == []

    stored = resolve_knowledge_document_images(
        result, files, 42, KnowledgeImageResolver()
    )
    assert len(stored) == 1
    assert stored[0].original_ref == "images/chart.png"
    assert result.markdown_content.startswith("![chart.png](tenant/42/")
    assert files.saved[0][0] == files.data


def test_standalone_audio_uses_native_asr_result():
    files = FileStore(b"audio payload")
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/speech.m4a",
        file_name="speech.m4a",
        file_type="m4a",
        chunking_config=ChunkingConfig(),
    )

    assert result.markdown_content == "[Audio file: speech.m4a]"
    assert result.audio_data == files.data
    assert result.is_audio is True
    assert reader.requests == []


def test_explicit_builtin_engine_keeps_json_on_document_reader():
    files = FileStore(b'{"value":1}')
    reader = Reader()

    result = parse_knowledge_document(
        files,
        reader,
        resource_ref="tenant/export.json",
        file_name="export.json",
        file_type="json",
        chunking_config=ChunkingConfig(
            parser_engine_rules=[ParserEngineRule(file_types=("json",), engine="builtin")]
        ),
    )

    assert result is reader.result
    assert reader.requests[0][0].parser_engine == "builtin"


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


def test_prepare_source_resolves_inline_and_remote_images_before_ingestion():
    inline = "data:image/png;base64," + base64.b64encode(_png()).decode("ascii")
    result = SimpleNamespace(
        markdown_content=f"![inline]({inline})\n![remote](https://cdn.example/chart.png)",
        image_refs=[],
        metadata={},
        error="",
    )
    files = FileStore()
    remote_client = RemoteImageClient(_png())
    ids = count(1)
    image_resolver = KnowledgeImageResolver(
        id_factory=lambda: f"image-{next(ids)}",
        http_client=remote_client,
    )

    class ResourceCatalog:
        def __init__(self):
            self.binds = []

        def resolve(self, reference):
            assert reference.startswith("tenant/42/")
            return SimpleNamespace(tenant_id=42)

        def bind(self, *args):
            self.binds.append(args)

    catalog = ResourceCatalog()

    prepared = prepare_knowledge_process_source(
        files,
        Reader(result),
        DocumentProcessPayload(
            tenant_id=42, knowledge_id="knowledge-42", file_path="source/file.pdf"
        ),
        chunking_config=ChunkingConfig(),
        image_resolver=image_resolver,
        image_file_service=files,
        resource_catalog=catalog,
    )

    assert len(prepared.stored_images) == 2
    assert [image.inline for image in prepared.stored_images] == [True, False]
    assert [image.original_ref for image in prepared.stored_images] == [
        inline,
        "https://cdn.example/chart.png",
    ]
    assert prepared.parse_result.markdown_content == (
        "![inline](tenant/42/image-1.png)\n"
        "![remote](tenant/42/image-2.png)"
    )
    assert len(remote_client.urls) == 1
    assert [entry[2] for entry in files.saved] == ["image-1.png", "image-2.png"]
    assert catalog.binds == [
        ("tenant/42/image-1.png", "knowledge", "knowledge-42", "extracted_image"),
        ("tenant/42/image-2.png", "knowledge", "knowledge-42", "extracted_image"),
    ]


def test_prepare_source_requires_image_dependencies_as_a_pair():
    with pytest.raises(ValueError, match="configured together"):
        prepare_knowledge_process_source(
            FileStore(),
            Reader(),
            DocumentProcessPayload(tenant_id=1),
            chunking_config=ChunkingConfig(),
            image_resolver=KnowledgeImageResolver(),
        )


def test_extracted_image_binding_is_best_effort_and_tenant_scoped():
    class Catalog:
        resources = {
            "tenant/image.png": SimpleNamespace(tenant_id=7),
            "foreign/image.png": SimpleNamespace(tenant_id=8),
            "bind-error/image.png": SimpleNamespace(tenant_id=7),
        }

        def __init__(self):
            self.binds = []

        def resolve(self, reference):
            if reference == "broken/image.png":
                raise OSError("catalog unavailable")
            return self.resources.get(reference)

        def bind(self, *args):
            self.binds.append(args)
            if args[0] == "bind-error/image.png":
                raise OSError("write unavailable")

    catalog = Catalog()
    images = [
        StoredImage("a", "tenant/image.png", "image/png"),
        StoredImage("b", "foreign/image.png", "image/png"),
        StoredImage("c", "missing/image.png", "image/png"),
        StoredImage("d", "broken/image.png", "image/png"),
        StoredImage("e", "bind-error/image.png", "image/png"),
        StoredImage("f", "  ", "image/png"),
    ]

    bound = bind_knowledge_image_resources(
        images,
        tenant_id=7,
        knowledge_id="knowledge-1",
        resource_catalog=catalog,
    )

    assert bound == 1
    assert catalog.binds == [
        ("tenant/image.png", "knowledge", "knowledge-1", "extracted_image"),
        ("bind-error/image.png", "knowledge", "knowledge-1", "extracted_image"),
    ]


def test_unresolved_inline_payload_rolls_back_images_before_remote_resolution():
    inline = "data:image/png;base64," + base64.b64encode(_png()).decode("ascii")
    result = SimpleNamespace(markdown_content=f"![example]({inline})")
    files = FileStore()

    class IncompleteResolver:
        def resolve_and_store(self, _result, _file_service, _tenant_id):
            return result.markdown_content, [
                StoredImage(
                    original_ref="page-image",
                    serving_url="tenant/7/page-image.png",
                    mime_type="image/png",
                    newly_stored=True,
                )
            ]

        def resolve_remote_images(self, *_args):
            pytest.fail("remote image pass must not run after unresolved inline payload")

    with pytest.raises(ValueError, match="unresolved inline image base64 payload"):
        parse_module.resolve_knowledge_document_images(
            result, files, 7, IncompleteResolver()
        )

    assert files.deleted == [("tenant/7/page-image.png", 5.0)]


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
