import base64
import unittest
from unittest.mock import patch

from docreader.client.domain_reader import ImageRef, ReadResult
from docreader.models.document import Document
from docreader.parser.base_parser import BaseParser
from docreader.parser.parser import Parser, detect_effective_file_type
from docreader.parser.stream import ParsedDocumentStream, StreamedImage
from docreader.parser.markitdown_parser import MarkitdownParser
from docreader.parser.markdown_parser import MarkdownParser
from docreader.parser.pdf_parser import PDFParser
from docreader.parser.registry import BUILTIN_ENGINE, ParserEngineRegistry, registry
from docreader.parser.registry import (
    MINERU_CLOUD_ENGINE,
    MINERU_ENGINE,
    PADDLEOCR_VL_CLOUD_ENGINE,
    PADDLEOCR_VL_ENGINE,
    SIMPLE_ENGINE,
    WEKNORA_CLOUD_ENGINE,
)
from docreader.parser.audio_parser import AudioParser
from docreader.parser.csv_parser import CSVParser
from docreader.parser.image_parser import ImageParser
from docreader.parser.json_parser import JSONParser
from docreader.parser.text_parser import TextParser
from docreader.parser.xmind_parser import XMindParser
from docreader.parser.mineru_parser import MinerUCloudParser, MinerUParser
from docreader.parser.weknoracloud_parser import WeKnoraCloudParser
from docreader.parser.paddleocr_vl_parser import (
    PaddleOCRVLCloudParser,
    PaddleOCRVLParser,
)


OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


class _RecordingParser(BaseParser):
    last_file_type = ""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        type(self).last_file_type = self.file_type

    def parse_into_text(self, content: bytes) -> Document:
        return Document(content="parsed")


class _StreamingParser(_RecordingParser):
    def parse_stream(self, content: bytes) -> ParsedDocumentStream:
        return ParsedDocumentStream(
            document=Document(content="streamed"),
            image_count=1,
            images=iter([StreamedImage("images/page.jpg", b"jpeg")]),
        )


class _TimeoutParser(_RecordingParser):
    timeouts = []

    def parse_with_timeout(self, content: bytes, timeout):
        type(self).timeouts.append(timeout)
        return self.parse(content)


class _ImageRecordingParser(_RecordingParser):
    def parse_into_text(self, content: bytes) -> Document:
        return Document(content="parsed", images={"images/page.jpg": "anBlZw=="})


class _RecordingRegistry:
    def __init__(self, parser_class=_RecordingParser):
        self.requested_file_type = ""
        self.parser_class = parser_class

    def get_parser_class(self, engine: str, file_type: str):
        self.requested_file_type = file_type
        return self.parser_class


class ParserRoutingTest(unittest.TestCase):
    def test_mineru_engines_are_registered_with_go_capabilities(self):
        self.assertIs(registry.get_parser_class(MINERU_ENGINE, "pdf"), MinerUParser)
        self.assertIs(
            registry.get_parser_class(MINERU_CLOUD_ENGINE, "pdf"), MinerUCloudParser
        )
        self.assertIs(
            registry.get_parser_class(WEKNORA_CLOUD_ENGINE, "pdf"),
            WeKnoraCloudParser,
        )
        self.assertIs(
            registry.get_parser_class(PADDLEOCR_VL_ENGINE, "pdf"),
            PaddleOCRVLParser,
        )

        engines = {item["name"]: item for item in registry.list_engines()}
        self.assertEqual(
            {
                "pdf",
                "jpg",
                "jpeg",
                "png",
                "bmp",
                "tiff",
                "doc",
                "docx",
                "ppt",
                "pptx",
            },
            set(engines[MINERU_ENGINE]["file_types"]),
        )
        self.assertFalse(engines[MINERU_ENGINE]["available"])
        self.assertEqual("MinerU service not configured", engines[MINERU_ENGINE]["unavailable_reason"])
        self.assertFalse(engines[MINERU_CLOUD_ENGINE]["available"])
        self.assertFalse(engines[WEKNORA_CLOUD_ENGINE]["available"])
        self.assertFalse(engines[PADDLEOCR_VL_ENGINE]["available"])
        self.assertEqual(
            "PaddleOCR-VL service not configured",
            engines[PADDLEOCR_VL_ENGINE]["unavailable_reason"],
        )
        self.assertEqual(
            "WeKnoraCloud credentials not configured",
            engines[WEKNORA_CLOUD_ENGINE]["unavailable_reason"],
        )

    def test_parser_facade_adapts_mineru_result_and_forwards_timeout(self):
        class _Reader:
            calls = []

            def __init__(self, overrides):
                self.overrides = overrides

            def read(self, request, *, timeout=None):
                type(self).calls.append((request, timeout, self.overrides))
                return ReadResult(
                    markdown_content="# MinerU",
                    image_refs=[
                        ImageRef(
                            original_ref="images/page.png",
                            image_data=b"png",
                        )
                    ],
                    metadata={"engine": "mineru"},
                    source_blocks=[
                        {"start": 0, "end": 7, "locator": {"type": "pdf", "page": 1}}
                    ],
                )

            def close(self):
                return None

        with patch.object(MinerUParser, "reader_cls", _Reader):
            document = Parser().parse_file(
                "report.pdf",
                "pdf",
                b"payload",
                parser_engine=MINERU_ENGINE,
                engine_overrides={"mineru_endpoint": "http://mineru"},
                timeout=4,
            )

        self.assertEqual("# MinerU", document.content)
        self.assertEqual(
            base64.b64encode(b"png").decode("ascii"), document.images["images/page.png"]
        )
        self.assertEqual("mineru", document.metadata["engine"])
        self.assertEqual(1, document.source_blocks[0]["locator"]["page"])
        request, timeout, overrides = _Reader.calls[-1]
        self.assertEqual(4, timeout)
        self.assertEqual(MINERU_ENGINE, request.parser_engine)
        self.assertEqual("http://mineru", overrides["mineru_endpoint"])

    def test_mineru_availability_uses_go_override_keys(self):
        with patch("docreader.parser.registry.ping_mineru", return_value=(True, "")) as ping:
            engines = {
                item["name"]: item
                for item in registry.list_engines(
                    {
                        "mineru_endpoint": "http://mineru",
                        "mineru_server_api_key": "server-key",
                    }
                )
            }

        ping.assert_called_once_with("http://mineru", "server-key")
        self.assertTrue(engines[MINERU_ENGINE]["available"])

    def test_weknoracloud_availability_requires_both_credentials(self):
        engines = {
            item["name"]: item
            for item in registry.list_engines(
                {
                    "weknoracloud_app_id": "app-id",
                    "weknoracloud_app_secret": "app-secret",
                }
            )
        }
        self.assertTrue(engines[WEKNORA_CLOUD_ENGINE]["available"])

    def test_parser_facade_adapts_weknoracloud_result(self):
        class _Reader:
            calls = []

            def __init__(self, app_id, api_key):
                self.credentials = (app_id, api_key)

            def read(self, request, *, timeout=None):
                type(self).calls.append((request, timeout, self.credentials))
                return ReadResult(markdown_content="# Cloud", metadata={"mode": "cloud"})

            def close(self):
                return None

        with patch.object(WeKnoraCloudParser, "reader_cls", _Reader):
            document = Parser().parse_file(
                "report.pdf",
                "pdf",
                b"payload",
                parser_engine=WEKNORA_CLOUD_ENGINE,
                engine_overrides={
                    "weknoracloud_app_id": "app-id",
                    "weknoracloud_app_secret": "app-secret",
                },
                timeout=6,
            )

        self.assertEqual("# Cloud", document.content)
        request, timeout, credentials = _Reader.calls[-1]
        self.assertEqual(WEKNORA_CLOUD_ENGINE, request.parser_engine)
        self.assertEqual(6, timeout)
        self.assertEqual(("app-id", "app-secret"), credentials)

    def test_parser_facade_adapts_paddleocr_vl_result(self):
        class _Reader:
            calls = []

            def __init__(self, overrides):
                self.overrides = overrides

            def read(self, request, *, timeout=None):
                type(self).calls.append((request, timeout, self.overrides))
                return ReadResult(markdown_content="# Paddle")

            def close(self):
                return None

        with patch.object(PaddleOCRVLParser, "reader_cls", _Reader):
            document = Parser().parse_file(
                "report.pdf",
                "pdf",
                b"payload",
                parser_engine=PADDLEOCR_VL_ENGINE,
                engine_overrides={"paddleocr_vl_endpoint": "http://paddle"},
                timeout=8,
            )

        self.assertEqual("# Paddle", document.content)
        request, timeout, overrides = _Reader.calls[-1]
        self.assertEqual(PADDLEOCR_VL_ENGINE, request.parser_engine)
        self.assertEqual(8, timeout)
        self.assertEqual("http://paddle", overrides["paddleocr_vl_endpoint"])

    def test_paddleocr_vl_cloud_is_registered_as_its_own_engine(self):
        self.assertIs(
            registry.get_parser_class(PADDLEOCR_VL_CLOUD_ENGINE, "pdf"),
            PaddleOCRVLCloudParser,
        )
        engine = next(
            item
            for item in registry.list_engines(
                {"paddleocr_vl_cloud_token": "token"}
            )
            if item["name"] == PADDLEOCR_VL_CLOUD_ENGINE
        )
        self.assertEqual("PaddleOCR-VL Cloud API", engine["description"])
        self.assertEqual(["bmp", "jpeg", "jpg", "pdf", "png", "tiff"], engine["file_types"])
        self.assertTrue(engine["available"])

    def test_builtin_registry_routes_xmind_to_xmind_parser(self):
        parser_class = registry.get_parser_class(BUILTIN_ENGINE, "xmind")

        self.assertIs(parser_class, XMindParser)

    def test_parse_file_stream_forwards_timeout_to_non_stream_parser(self):
        _TimeoutParser.timeouts = []
        parser = Parser()
        parser.registry = _RecordingRegistry(_TimeoutParser)

        result = parser.parse_file_stream(
            "note.md", "md", b"# note", timeout=3.75
        )

        self.assertEqual("parsed", result.document.content)
        self.assertEqual([3.75], _TimeoutParser.timeouts)

    def test_legacy_doc_payload_renamed_to_docx_uses_doc_parser(self):
        registry = _RecordingRegistry()
        parser = Parser()
        parser.registry = registry

        result = parser.parse_file(
            "legacy.docx",
            "docx",
            OLE_MAGIC + b"legacy-word-payload",
        )

        self.assertEqual("parsed", result.content)
        self.assertEqual("doc", registry.requested_file_type)
        self.assertEqual("doc", _RecordingParser.last_file_type)

    def test_streaming_parser_result_is_forwarded(self):
        parser = Parser()
        parser.registry = _RecordingRegistry(_StreamingParser)

        result = parser.parse_file_stream("scan.pdf", "pdf", b"%PDF-data")

        self.assertEqual(result.document.content, "streamed")
        self.assertEqual(result.image_count, 1)
        self.assertEqual(next(result.images).ref_path, "images/page.jpg")

    def test_non_streaming_parser_keeps_materialized_image_behavior(self):
        parser = Parser()
        parser.registry = _RecordingRegistry(_ImageRecordingParser)

        result = parser.parse_file_stream("page.png", "png", b"image-data")

        self.assertEqual(result.document.content, "parsed")
        self.assertEqual(result.image_count, 1)
        self.assertEqual(result.document.images, {"images/page.jpg": "anBlZw=="})

    def test_real_docx_payload_keeps_docx_parser_route(self):
        self.assertEqual(
            "docx",
            detect_effective_file_type(".DOCX", b"PK\x03\x04ooxml-payload"),
        )

    def test_ooxml_zip_payload_named_wps_uses_docx_parser(self):
        self.assertEqual(
            "docx",
            detect_effective_file_type(".WPS", b"PK\x03\x04ooxml-payload"),
        )
        self.assertEqual("wps", detect_effective_file_type("wps", OLE_MAGIC))

    def test_unrelated_ole_type_is_not_reclassified(self):
        self.assertEqual("xls", detect_effective_file_type("xls", OLE_MAGIC))
        self.assertEqual("et", detect_effective_file_type("et", OLE_MAGIC))

    def test_empty_engine_routes_pptx_to_markitdown(self):
        self.assertIs(registry.get_parser_class("", "pptx"), MarkitdownParser)
        self.assertIs(registry.get_parser_class("", "ppt"), MarkitdownParser)
        self.assertIs(registry.get_parser_class("", "dps"), MarkitdownParser)
        self.assertIs(registry.get_parser_class("", ".PPTX"), MarkitdownParser)

    def test_builtin_engine_still_parses_pptx(self):
        self.assertIs(registry.get_parser_class(BUILTIN_ENGINE, "pptx"), MarkitdownParser)

    def test_simple_engine_routes_all_native_formats(self):
        expected = {
            "md": MarkdownParser,
            "markdown": MarkdownParser,
            "txt": TextParser,
            "text": TextParser,
            "csv": CSVParser,
            "json": JSONParser,
            "jpg": ImageParser,
            "mp3": AudioParser,
        }

        for file_type, parser_class in expected.items():
            with self.subTest(file_type=file_type):
                self.assertIs(
                    registry.get_parser_class(SIMPLE_ENGINE, file_type), parser_class
                )

    def test_simple_engine_rejects_non_simple_formats(self):
        with self.assertRaisesRegex(ValueError, "engine 'simple'"):
            registry.get_parser_class(SIMPLE_ENGINE, "docx")

    def test_simple_engine_is_advertised_with_native_formats(self):
        engine = next(
            item for item in registry.list_engines() if item["name"] == SIMPLE_ENGINE
        )

        self.assertTrue(engine["available"])
        self.assertIn("txt", engine["file_types"])
        self.assertIn("png", engine["file_types"])
        self.assertIn("mp3", engine["file_types"])

    def test_parser_facade_dispatches_explicit_simple_engine(self):
        document = Parser().parse_file(
            "note.txt", "txt", b"simple content", parser_engine=SIMPLE_ENGINE
        )

        self.assertEqual("simple content", document.content)

    def test_type_default_when_builtin_lacks_pptx(self):
        isolated = ParserEngineRegistry()
        isolated.register(BUILTIN_ENGINE, {"pdf": PDFParser})
        isolated.register(
            "markitdown",
            {"pptx": MarkitdownParser, "ppt": MarkitdownParser, "csv": MarkitdownParser},
        )

        self.assertIs(isolated.get_parser_class("", "pptx"), MarkitdownParser)
        self.assertIs(isolated.get_parser_class(BUILTIN_ENGINE, "pptx"), MarkitdownParser)
        self.assertIs(isolated.get_parser_class("", "csv"), MarkitdownParser)
        self.assertIs(isolated.get_parser_class(BUILTIN_ENGINE, "csv"), MarkitdownParser)
        self.assertIs(isolated.get_parser_class(BUILTIN_ENGINE, "pdf"), PDFParser)
        self.assertIs(isolated.get_parser_class("", "pdf"), PDFParser)

        with self.assertRaises(ValueError) as ctx:
            isolated.get_parser_class("", "xyz")
        self.assertIn("Unsupported file type: xyz", str(ctx.exception))

    def test_actionable_error_lists_supporting_engines(self):
        isolated = ParserEngineRegistry()
        isolated.register(BUILTIN_ENGINE, {"pdf": PDFParser})
        isolated.register("opendataloader", {"xmind": XMindParser})

        with self.assertRaises(ValueError) as ctx:
            isolated.get_parser_class(BUILTIN_ENGINE, "xmind")
        message = str(ctx.exception)
        self.assertIn("Configure one of:", message)
        self.assertIn("opendataloader", message)


if __name__ == "__main__":
    unittest.main()
