import unittest

from docreader.client.dispatch import RoutedDocumentReader
from docreader.client.domain_reader import (
    DocReaderUnavailableError,
    ReadRequest,
    ReadResult,
)
from docreader.models.document import Document


class _RemoteReader:
    def __init__(self):
        self.requests = []

    def read(self, request, *, timeout=None):
        self.requests.append((request, timeout))
        return ReadResult(markdown_content="remote result")


class DispatchTest(unittest.TestCase):
    def test_explicit_mineru_engines_use_local_parser_without_remote(self):
        class _Parser:
            def __init__(self):
                self.calls = []

            def parse_file(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return Document(content="# local MinerU")

        parser = _Parser()
        reader = RoutedDocumentReader(None, parser=parser)

        result = reader.read(
            ReadRequest(
                parser_engine="mineru_cloud",
                file_name="report.pdf",
                file_type="pdf",
                file_content=b"payload",
            ),
            timeout=7,
        )

        self.assertEqual("# local MinerU", result.markdown_content)
        self.assertEqual(1, len(parser.calls))
        args, kwargs = parser.calls[0]
        self.assertEqual("mineru_cloud", kwargs["parser_engine"])
        self.assertEqual(7, kwargs["timeout"])
        self.assertEqual(b"payload", args[2])

    def test_explicit_weknoracloud_uses_local_parser_without_remote(self):
        class _Parser:
            def parse_file(self, *args, **kwargs):
                return Document(content="# local WeKnoraCloud")

        result = RoutedDocumentReader(None, parser=_Parser()).read(
            ReadRequest(
                parser_engine="weknoracloud",
                file_name="report.pdf",
                file_type="pdf",
                file_content=b"payload",
            )
        )

        self.assertEqual("# local WeKnoraCloud", result.markdown_content)

    def test_explicit_paddleocr_vl_uses_local_parser_without_remote(self):
        class _Parser:
            def parse_file(self, *args, **kwargs):
                self.calls = (args, kwargs)
                return Document(content="# local PaddleOCR-VL")

        parser = _Parser()
        result = RoutedDocumentReader(None, parser=parser).read(
            ReadRequest(
                parser_engine="paddleocr_vl",
                file_name="report.pdf",
                file_type="pdf",
                file_content=b"payload",
            ),
            timeout=9,
        )

        self.assertEqual("# local PaddleOCR-VL", result.markdown_content)
        self.assertEqual("paddleocr_vl", parser.calls[1]["parser_engine"])
        self.assertEqual(9, parser.calls[1]["timeout"])

    def test_empty_engine_routes_simple_file_locally(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(file_name="note.txt", file_type="txt", file_content=b"local")
        )

        self.assertEqual("local", result.markdown_content)
        self.assertEqual([], remote.requests)

    def test_file_type_falls_back_to_filename_extension(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(file_name="note.TXT", file_content=b"local")
        )

        self.assertEqual("local", result.markdown_content)
        self.assertEqual([], remote.requests)

    def test_local_image_result_preserves_original_ref_and_bytes(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(
                file_name="photo one.png",
                file_type="png",
                file_content=b"\x89PNG\r\n\x1a\nimage",
            )
        )

        self.assertEqual(
            "![photo one.png](images/photo%20one.png)", result.markdown_content
        )
        self.assertIsNotNone(result.image_refs)
        self.assertEqual(1, len(result.image_refs))
        image = result.image_refs[0]
        self.assertEqual("photo one.png", image.filename)
        self.assertEqual("images/photo%20one.png", image.original_ref)
        self.assertEqual("image/png", image.mime_type)
        self.assertEqual(b"\x89PNG\r\n\x1a\nimage", image.image_data)
        self.assertTrue(image.is_original)
        self.assertEqual([], remote.requests)

    def test_local_audio_result_preserves_asr_payload(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)
        audio = b"fake audio payload"

        result = reader.read(
            ReadRequest(
                file_name="voice.mp3",
                file_type="mp3",
                file_content=audio,
            )
        )

        self.assertEqual("[Audio file: voice.mp3]", result.markdown_content)
        self.assertTrue(result.is_audio)
        self.assertEqual(audio, result.audio_data)
        self.assertEqual([], remote.requests)

    def test_empty_engine_routes_complex_file_to_remote(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(
                file_name="report.docx",
                file_type="docx",
                file_content=b"payload",
                request_id="req-1",
            ),
            timeout=3,
        )

        self.assertEqual("remote result", result.markdown_content)
        self.assertEqual(1, len(remote.requests))
        self.assertEqual("req-1", remote.requests[0][0].request_id)
        self.assertEqual(3, remote.requests[0][1])

    def test_url_always_uses_remote_for_empty_engine(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(ReadRequest(url="https://example.com", title="Example"))

        self.assertEqual("remote result", result.markdown_content)
        self.assertEqual(1, len(remote.requests))

    def test_explicit_simple_engine_stays_local(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(
                parser_engine="simple",
                file_name="note.txt",
                file_type="txt",
                file_content=b"local",
            )
        )

        self.assertEqual("local", result.markdown_content)
        self.assertEqual([], remote.requests)

    def test_explicit_non_simple_engine_uses_remote_even_for_simple_file(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(
                parser_engine="builtin",
                file_name="note.txt",
                file_type="txt",
                file_content=b"payload",
            )
        )

        self.assertEqual("remote result", result.markdown_content)
        self.assertEqual(1, len(remote.requests))

    def test_unknown_engine_uses_remote(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(
                parser_engine="future-engine",
                file_name="note.txt",
                file_type="txt",
                file_content=b"payload",
            )
        )

        self.assertEqual("remote result", result.markdown_content)
        self.assertEqual(1, len(remote.requests))

    def test_whitespace_engine_name_is_not_silently_localized(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        result = reader.read(
            ReadRequest(
                parser_engine=" simple ",
                file_name="note.txt",
                file_type="txt",
                file_content=b"payload",
            )
        )

        self.assertEqual("remote result", result.markdown_content)
        self.assertEqual(1, len(remote.requests))

    def test_simple_engine_rejects_unsupported_type_before_remote(self):
        remote = _RemoteReader()
        reader = RoutedDocumentReader(remote)

        with self.assertRaises(ValueError):
            reader.read(
                ReadRequest(
                    parser_engine="simple",
                    file_name="report.docx",
                    file_type="docx",
                    file_content=b"payload",
                )
            )
        self.assertEqual([], remote.requests)

    def test_missing_remote_is_reported_for_complex_file(self):
        reader = RoutedDocumentReader(None)

        with self.assertRaises(DocReaderUnavailableError):
            reader.read(
                ReadRequest(
                    file_name="report.docx", file_type="docx", file_content=b"payload"
                )
            )


if __name__ == "__main__":
    unittest.main()
