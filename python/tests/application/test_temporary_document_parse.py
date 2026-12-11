from io import BytesIO
import time
from types import SimpleNamespace

import pytest

from rag_agentic.application.temporary_document_parse import (
    TemporaryDocumentImage,
    _validate_ocr_text,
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
