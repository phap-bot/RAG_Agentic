import io
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from docreader.models.document import Document
import docreader.parser.pdf_parser as pdf_parser
from docreader.main import DocReaderServicer
from docreader.parser.stream import ParsedDocumentStream
from docreader.proto.docreader_pb2 import ReadConfig, ReadRequest


def _scanned_pdf(page_count=2):
    buffer = io.BytesIO()
    pages = [Image.new("RGB", (64, 64), color) for color in ("white", "black")]
    sequence = (pages * ((page_count // len(pages)) + 1))[:page_count]
    sequence[0].save(
        buffer,
        format="PDF",
        save_all=True,
        append_images=sequence[1:],
    )
    return buffer.getvalue()


class _NoopPreprocessRunner:
    def __init__(self):
        self.limits = SimpleNamespace(max_workers=1)

    def run(self, *args, **kwargs):
        return None

    def close(self):
        pass


class _RequestContext:
    def __init__(self, remaining=10.0, active=True):
        self.remaining = remaining
        self.active = active

    def is_active(self):
        return self.active

    def time_remaining(self):
        return self.remaining


class _TimeoutCapturingParser:
    def __init__(self):
        self.timeouts = []

    def parse_file(
        self,
        file_name,
        file_type,
        content,
        parser_engine=None,
        engine_overrides=None,
        timeout=None,
    ):
        self.timeouts.append(timeout)
        return Document(content="# parsed")

    def parse_file_stream(
        self,
        file_name,
        file_type,
        content,
        parser_engine=None,
        engine_overrides=None,
        timeout=None,
    ):
        self.timeouts.append(timeout)
        return ParsedDocumentStream(
            document=Document(content="# streamed"), image_count=0
        )

    def parse_url(
        self, url, title, parser_engine=None, engine_overrides=None, timeout=None
    ):
        self.timeouts.append(timeout)
        return Document(content="# url parsed")


class ReadStreamPDFTest(unittest.TestCase):
    def test_unary_read_passes_grpc_deadline_to_parser(self):
        service = DocReaderServicer(preprocess_runner=_NoopPreprocessRunner())
        parser = _TimeoutCapturingParser()
        service.parser = parser
        try:
            response = service.Read(
                ReadRequest(file_name="note.md", file_type="md", file_content=b"# note"),
                _RequestContext(remaining=4.5),
            )

            self.assertEqual("# parsed", response.markdown_content)
            self.assertEqual([4.5], parser.timeouts)
        finally:
            service.close()

    def test_url_read_passes_grpc_deadline_to_parser(self):
        service = DocReaderServicer(preprocess_runner=_NoopPreprocessRunner())
        parser = _TimeoutCapturingParser()
        service.parser = parser
        try:
            response = service.Read(
                ReadRequest(url="https://example.test/article", title="Article"),
                _RequestContext(remaining=1.75),
            )

            self.assertEqual("# url parsed", response.markdown_content)
            self.assertEqual([1.75], parser.timeouts)
        finally:
            service.close()

    def test_stream_read_passes_grpc_deadline_to_parser(self):
        service = DocReaderServicer(preprocess_runner=_NoopPreprocessRunner())
        parser = _TimeoutCapturingParser()
        service.parser = parser
        try:
            frames = list(
                service.ReadStream(
                    ReadRequest(
                        file_name="note.md", file_type="md", file_content=b"# note"
                    ),
                    _RequestContext(remaining=2.25),
                )
            )

            self.assertEqual("# streamed", frames[0].meta.markdown_content)
            self.assertEqual([2.25], parser.timeouts)
        finally:
            service.close()

    def test_inactive_grpc_context_does_not_start_parser(self):
        service = DocReaderServicer(preprocess_runner=_NoopPreprocessRunner())
        parser = _TimeoutCapturingParser()
        service.parser = parser
        try:
            response = service.Read(
                ReadRequest(file_name="note.md", file_type="md", file_content=b"# note"),
                _RequestContext(remaining=None, active=False),
            )

            self.assertIn("no longer active", response.error)
            self.assertEqual([], parser.timeouts)
        finally:
            service.close()

    def test_metadata_precedes_lazy_scanned_page_rendering(self):
        config = ReadConfig()
        config.parser_engine_overrides["pdf_force_scanned"] = "true"
        request = ReadRequest(
            file_content=_scanned_pdf(2),
            file_name="scan.pdf",
            file_type="pdf",
            config=config,
        )
        service = DocReaderServicer(preprocess_runner=_NoopPreprocessRunner())
        real_render = pdf_parser._render_page_to_jpeg
        stream = None

        try:
            with patch.object(
                pdf_parser,
                "CONFIG",
                replace(pdf_parser.CONFIG, pdf_render_parallelism=1),
            ):
                with patch.object(
                    pdf_parser,
                    "_render_page_to_jpeg",
                    wraps=real_render,
                ) as render:
                    stream = service.ReadStream(request, None)
                    meta = next(stream).meta
                    self.assertEqual(meta.image_count, 2)
                    self.assertEqual(render.call_count, 0)

                    first = next(stream).image
                    self.assertEqual(first.filename, "scan_page_1.jpg")
                    self.assertTrue(first.image_data.startswith(b"\xff\xd8"))
                    self.assertEqual(render.call_count, 1)

                    second = next(stream).image
                    self.assertEqual(second.filename, "scan_page_2.jpg")
                    self.assertTrue(second.image_data.startswith(b"\xff\xd8"))
                    self.assertEqual(render.call_count, 2)

                    with self.assertRaises(StopIteration):
                        next(stream)
        finally:
            if stream is not None:
                stream.close()
            service.close()

    def test_cancelling_after_metadata_removes_temporary_pdf(self):
        config = ReadConfig()
        config.parser_engine_overrides["pdf_force_scanned"] = "true"
        request = ReadRequest(
            file_content=_scanned_pdf(2),
            file_name="scan.pdf",
            file_type="pdf",
            config=config,
        )
        service = DocReaderServicer(preprocess_runner=_NoopPreprocessRunner())
        real_write = pdf_parser._write_pdf_temp_file
        temp_paths = []
        stream = None

        def record_temp_path(content):
            path = real_write(content)
            temp_paths.append(path)
            return path

        try:
            with patch.object(
                pdf_parser,
                "CONFIG",
                replace(pdf_parser.CONFIG, pdf_render_parallelism=1),
            ):
                with patch.object(
                    pdf_parser,
                    "_write_pdf_temp_file",
                    side_effect=record_temp_path,
                ):
                    stream = service.ReadStream(request, None)
                    self.assertEqual(next(stream).meta.image_count, 2)
                    self.assertEqual(len(temp_paths), 1)
                    self.assertTrue(os.path.exists(temp_paths[0]))
                    stream.close()
                    self.assertFalse(os.path.exists(temp_paths[0]))
        finally:
            if stream is not None:
                stream.close()
            service.close()


if __name__ == "__main__":
    unittest.main()
