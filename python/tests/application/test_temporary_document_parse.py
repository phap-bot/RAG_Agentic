from io import BytesIO
import time
from types import SimpleNamespace

import pytest

from rag_agentic.application.temporary_document_parse import (
    TemporaryDocumentImage,
    TemporaryDocumentParseResult,
    _normalize_inline_html_tables,
    _with_preview_chunks,
    _validate_ocr_text,
    parse_temporary_document,
)
from rag_agentic.application.document_reader_call import (
    DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS,
    call_document_reader,
    resolve_docreader_call_timeout,
)
from rag_agentic.chunking import approx_token_count, detect_language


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
    assert parsed.token_count == approx_token_count(parsed.content, detect_language(parsed.content))
    assert len(parsed.chunks) == 1
    assert parsed.chunks[0].content == parsed.content
    assert parsed.chunks[0].start == 0
    assert parsed.chunks[0].end == len(parsed.content)


def test_temporary_document_explicit_simple_engine_uses_native_text_parser():
    files = FileService(b"# Native parser\n")

    parsed = parse_temporary_document(
        files,
        object(),
        None,
        tenant_id=8,
        resource_ref="workspace/files/note.md",
        file_name="note.md",
        file_type=".md",
        processing_options={"parser_engine": "simple"},
    )

    assert parsed.content == "# Native parser\n"
    assert parsed.metadata == {"parser": "simple"}
    assert parsed.image_refs == []


def test_temporary_document_explicit_simple_engine_rejects_unsupported_format():
    files = FileService(b"%PDF-data")

    with pytest.raises(RuntimeError, match="unsupported simple format: pdf"):
        parse_temporary_document(
            files,
            object(),
            None,
            tenant_id=8,
            resource_ref="workspace/files/document.pdf",
            file_name="document.pdf",
            file_type=".pdf",
            processing_options={"parser_engine": "simple"},
        )


def test_temporary_preview_uses_auto_chunking_and_embedding_token_counts():
    paragraphs = [f"Section {index}. " + "body content " * 90 for index in range(8)]
    raw = "\r\n\r\n".join(paragraphs)
    result = _with_preview_chunks(
        TemporaryDocumentParseResult(raw, None, {"parser": "plain_text"})
    )
    assert "\r" not in result.content
    assert len(result.chunks) > 1
    assert [chunk.seq for chunk in result.chunks] == list(range(len(result.chunks)))
    for chunk in result.chunks:
        assert result.content[chunk.start : chunk.end] == chunk.content
        assert chunk.token_count == approx_token_count(
            f"{chunk.context_header}\n\n{chunk.content}".strip(),
            detect_language(result.content),
        )
    assert result.token_count == approx_token_count(
        result.content, detect_language(result.content)
    )


def test_temporary_preview_converts_html_tables_but_leaves_fenced_examples_alone():
    table = "<table><tr><th>Name</th><th>Age</th></tr><tr><td>Ada</td><td>37</td></tr></table>"
    normalized = _normalize_inline_html_tables("Before\n" + table + "\nAfter")
    assert "| Name | Age |" in normalized
    assert "| --- | --- |" in normalized
    assert "Before\n\n| Name" in normalized
    assert normalized.endswith("| Ada | 37 |\n\nAfter")

    fenced = _normalize_inline_html_tables("```html\n" + table + "\n```\n" + table)
    assert fenced.startswith("```html\n" + table + "\n```\n")
    assert "| Name | Age |" in fenced

    merged_cells = "<table><tr><td rowspan='2'>A</td><td>B</td></tr></table>"
    fallback = _normalize_inline_html_tables(merged_cells)
    assert "rowspan='2'" in fallback
    assert "| A |" not in fallback


def test_temporary_document_resolves_engine_and_dispatches_docreader_request(monkeypatch):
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

    import rag_agentic.application.temporary_document_parse as temporary_parse

    validated = []
    monkeypatch.setattr(
        temporary_parse,
        "validate_parser_engine_override_urls",
        lambda overrides: validated.append(dict(overrides or {})),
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
    assert captured["timeout"] == DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS
    assert validated == [{"mineru_endpoint": "http://mineru"}]
    assert parsed.content == "# Parsed\ncontent"
    assert parsed.image_refs == [image]
    assert parsed.metadata == {"page_count": "2", "parser": "mineru"}


def test_temporary_document_rejects_private_parser_endpoint_before_reader_call():
    files = FileService(b"%PDF-data")

    class Reader:
        called = False

        def read(self, _request, *, timeout=None):
            self.called = True
            raise AssertionError("SSRF rejection must happen before network dispatch")

    reader = Reader()
    with pytest.raises(ValueError, match="mineru_endpoint failed SSRF validation"):
        parse_temporary_document(
            files,
            reader,
            None,
            tenant_id=8,
            resource_ref="pdf-ref",
            file_name="scan.pdf",
            file_type="pdf",
            parser_engine_overrides={"mineru_endpoint": "http://127.0.0.1:8080"},
            request_factory=request_factory,
        )
    assert reader.called is False


def test_docreader_timeout_uses_go_duration_env_and_caller_deadline_cap(monkeypatch):
    monkeypatch.setenv("WEKNORA_DOCREADER_CALL_TIMEOUT", "2m30s")
    assert resolve_docreader_call_timeout(configured_timeout=90) == 150
    assert resolve_docreader_call_timeout(12) == 12
    assert resolve_docreader_call_timeout(200) == 150
    monkeypatch.delenv("WEKNORA_DOCREADER_CALL_TIMEOUT")
    assert resolve_docreader_call_timeout(configured_timeout=90) == 90

    monkeypatch.setenv("WEKNORA_DOCREADER_CALL_TIMEOUT", "invalid")
    assert resolve_docreader_call_timeout() == DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS
    monkeypatch.setenv("WEKNORA_DOCREADER_CALL_TIMEOUT", "1e10h")
    assert resolve_docreader_call_timeout() == DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS
    monkeypatch.setenv("WEKNORA_DOCREADER_CALL_TIMEOUT", "0.1ns")
    assert resolve_docreader_call_timeout() == DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS


def test_docreader_result_sanitization_matches_go_text_fields():
    image = SimpleNamespace(
        filename="image\x00\ud800.png",
        original_ref="inline\x00ref",
        mime_type="image/png",
        storage_key="key\udfff",
        image_data=b"\x00\xff",
    )
    source_blocks = [{"start": 0, "end": 2, "locator": "keep\x00"}]
    result = SimpleNamespace(
        markdown_content="text\x00\ud800valid",
        image_dir_path="\x00/path",
        error="bad\udffferror",
        metadata={"parser": "mark\x00itdown"},
        image_refs=[image],
        source_blocks=source_blocks,
    )

    class Reader:
        def read(self, _request, *, timeout=None):
            return result

    sanitized = call_document_reader(Reader(), object())

    assert sanitized is result
    assert result.markdown_content == "textvalid"
    assert result.image_dir_path == "/path"
    assert result.error == "baderror"
    assert result.metadata == {"parser": "markitdown"}
    assert (image.filename, image.original_ref, image.storage_key) == (
        "image.png",
        "inlineref",
        "key",
    )
    assert image.image_data == b"\x00\xff"
    assert result.source_blocks is source_blocks
    assert result.source_blocks[0]["locator"] == "keep\x00"


def test_temporary_document_passes_configured_docreader_timeout_to_reader(monkeypatch):
    monkeypatch.delenv("WEKNORA_DOCREADER_CALL_TIMEOUT", raising=False)
    captured = {}

    class Reader:
        def read(self, _request, *, timeout=None):
            captured["timeout"] = timeout
            return SimpleNamespace(
                markdown_content="parsed",
                image_refs=[],
                metadata={},
                error="",
            )

    parse_temporary_document(
        FileService(b"%PDF"),
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pdf-ref",
        file_name="file.pdf",
        file_type="pdf",
        timeout=70,
        docreader_call_timeout=50,
        request_factory=request_factory,
    )

    assert captured["timeout"] == 50


def test_temporary_document_rejects_empty_parser_result():
    class Reader:
        def read(self, _request, *, timeout=None):
            return None

    with pytest.raises(RuntimeError, match="parse document: document parser returned no result"):
        parse_temporary_document(
            FileService(b"%PDF"),
            Reader(),
            None,
            tenant_id=8,
            resource_ref="pdf-ref",
            file_name="file.pdf",
            file_type="pdf",
            request_factory=request_factory,
        )


def test_temporary_document_stores_resolved_images_and_binds_them_to_owner():
    reader_result = SimpleNamespace(
        markdown_content="![chart](images/chart.png)\r\n",
        image_refs=[object()],
        metadata={"page_count": "1"},
        error="",
    )
    stored = SimpleNamespace(
        original_ref="images/chart.png",
        serving_url="resource://chart-ref",
        mime_type="image/png",
    )
    calls = {}

    class Reader:
        def read(self, _request, *, timeout=None):
            return reader_result

    class ImageResolver:
        def resolve_and_store(self, result, file_service, tenant_id):
            calls["resolve"] = (result, file_service, tenant_id)
            return "![chart](resource://chart-ref)\r\n", [stored]

    class ResourceCatalog:
        def bind(self, reference, owner_type, owner_id, relation):
            calls.setdefault("bindings", []).append(
                (reference, owner_type, owner_id, relation)
            )

    files = FileService(b"pdf")
    parsed = parse_temporary_document(
        files,
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pdf-ref",
        file_name="scan.pdf",
        file_type=".pdf",
        request_factory=request_factory,
        image_resolver=ImageResolver(),
        resource_catalog=ResourceCatalog(),
        document_id="temporary-document-8",
    )

    assert calls["resolve"] == (reader_result, files, 8)
    assert parsed.content == "![chart](resource://chart-ref)\n"
    assert parsed.stored_images == [
        TemporaryDocumentImage(
            original_ref="images/chart.png",
            url="resource://chart-ref",
            mime_type="image/png",
        )
    ]
    assert calls["bindings"] == [
        (
            "resource://chart-ref",
            "temporary_document",
            "temporary-document-8",
            "extracted_image",
        )
    ]


def test_temporary_document_keeps_parser_content_when_image_resolution_fails():
    reader_result = SimpleNamespace(
        markdown_content="original parser markdown\r\n",
        image_refs=[object()],
        metadata={},
        error="",
    )

    class Reader:
        def read(self, _request, *, timeout=None):
            return reader_result

    class ImageResolver:
        def resolve_and_store(self, _result, _files, _tenant_id):
            raise RuntimeError("storage unavailable")

    parsed = parse_temporary_document(
        FileService(b"pdf"),
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pdf-ref",
        file_name="scan.pdf",
        file_type=".pdf",
        request_factory=request_factory,
        image_resolver=ImageResolver(),
    )

    assert parsed.content == "original parser markdown\n"
    assert parsed.stored_images == []
    assert reader_result.markdown_content == "original parser markdown\r\n"


def test_temporary_document_does_not_require_owner_id_when_images_are_not_resolved():
    class Reader:
        def read(self, _request, *, timeout=None):
            return SimpleNamespace(
                markdown_content="plain parser content",
                image_refs=None,
                metadata={},
                error="",
            )

    class ResourceCatalog:
        def bind(self, *_args):
            raise AssertionError("catalog is unused without an image resolver")

    parsed = parse_temporary_document(
        FileService(b"pdf"),
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pdf-ref",
        file_name="scan.pdf",
        file_type=".pdf",
        request_factory=request_factory,
        resource_catalog=ResourceCatalog(),
    )

    assert parsed.content == "plain parser content"
    assert parsed.stored_images is None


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


def test_temporary_document_ocr_uses_original_page_bytes_and_preserves_page_order(monkeypatch):
    import threading

    monkeypatch.setenv("WEKNORA_CHAT_ATTACHMENT_OCR_MAX_PAGES", "2")
    monkeypatch.setenv("WEKNORA_CHAT_ATTACHMENT_OCR_CONCURRENCY", "2")
    images = [
        SimpleNamespace(image_data=b"page-1"),
        SimpleNamespace(image_data=b"page-2"),
        SimpleNamespace(image_data=b"page-3"),
    ]
    result = SimpleNamespace(
        markdown_content="![1](page-1)\n![2](page-2)\n![3](page-3)",
        image_refs=images,
        metadata={},
        error="",
    )

    class Reader:
        def read(self, _request, *, timeout=None):
            return result

    class VLM:
        def __init__(self):
            self.calls = []
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def predict(self, image_bytes, prompt):
            data = image_bytes[0]
            with self.lock:
                self.calls.append((data, prompt))
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            if data == b"page-1":
                time.sleep(0.05)
            try:
                return data.decode()
            finally:
                with self.lock:
                    self.active -= 1

    class Models:
        def __init__(self):
            self.vlm = VLM()

        def get_vlm_model(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (8, "vision")
            return self.vlm

    class Resolver:
        def resolve_and_store(self, _result, _files, _tenant_id):
            return "![resolved](resource://stored-image)", []

    models = Models()
    parsed = parse_temporary_document(
        FileService(b"pdf"),
        Reader(),
        None,
        tenant_id=8,
        resource_ref="pdf-ref",
        file_name="scan.pdf",
        file_type=".pdf",
        processing_options={"vlm_model_id": "vision", "image_understanding": True},
        request_factory=request_factory,
        image_resolver=Resolver(),
        vlm_model_service=models,
    )

    assert parsed.content.endswith("page-1\n\npage-2")
    assert [call[0] for call in models.vlm.calls] == [b"page-1", b"page-2"]
    assert models.vlm.max_active == 2
    assert all("scanned PDF document" in prompt for _, prompt in models.vlm.calls)
    assert parsed.metadata["image_understanding"] == "vlm"


def test_temporary_document_image_caption_runs_only_after_sparse_ocr():
    image = SimpleNamespace(image_data=b"original-image")
    result = SimpleNamespace(
        markdown_content="",
        image_refs=[image],
        metadata={},
        error="",
    )

    class Reader:
        def read(self, _request, *, timeout=None):
            return result

    class VLM:
        def __init__(self):
            self.prompts = []

        def predict(self, image_bytes, prompt):
            assert image_bytes == [b"image"]
            self.prompts.append(prompt)
            if "OCR assistant" in prompt:
                return "No text content."
            return "A flowchart about login"

    vlm = VLM()

    class Models:
        def get_vlm_model(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (8, "vision")
            return vlm

    parsed = parse_temporary_document(
        FileService(b"image"),
        Reader(),
        None,
        tenant_id=8,
        resource_ref="image-ref",
        file_name="diagram.png",
        file_type=".png",
        processing_options={"vlm_model_id": "vision"},
        request_factory=request_factory,
        vlm_model_service=Models(),
    )

    assert parsed.content == "A flowchart about login"
    assert len(vlm.prompts) == 2
    assert "OCR assistant" in vlm.prompts[0]
    assert "brief and concise description" in vlm.prompts[1]
    assert parsed.metadata["image_understanding"] == "vlm"


def test_temporary_document_ocr_sanitizer_rejects_empty_and_repetitive_output():
    assert _validate_ocr_text("```markdown\nNo text content.\n```") == ""
    with pytest.raises(ValueError, match="empty_content"):
        _validate_ocr_text("<html><body><div class='image'><img/></div></body></html>")
    with pytest.raises(ValueError, match="repetitive_content"):
        _validate_ocr_text("按钮 " * 200)


def test_temporary_document_ocr_sanitizer_converts_html_content_and_tables():
    text = (
        "<html><body><h1>标题</h1><p>这是一段很长的正文内容，用来测试 HTML 到 Markdown 的转换。</p>"
        "<table><tr><th>指标</th><th>数值</th></tr><tr><td>营收</td><td>10亿</td></tr>"
        "</table></body></html>"
    )
    result = _validate_ocr_text(text)

    assert "# 标题" in result
    assert "| 指标 | 数值 |" in result
    assert "| --- | --- |" in result
