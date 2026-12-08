import base64
import unittest

from docreader.main import _iter_image_refs, _resolve_images
from docreader.parser.image_parser import ImageParser, detect_image_mime
from docreader.parser.registry import registry


PNG_BYTES = b"\x89PNG\r\n\x1a\nimage"


class ImageParserTest(unittest.TestCase):
    def test_standalone_image_preserves_bytes_and_safe_reference(self):
        document = ImageParser(file_name="photo one.png", file_type="png").parse_into_text(
            PNG_BYTES
        )

        self.assertEqual(
            "![photo one.png](images/photo%20one.png)",
            document.content,
        )
        self.assertEqual(
            base64.b64encode(PNG_BYTES).decode("ascii"),
            document.images["images/photo%20one.png"],
        )

    def test_markdown_escapes_filename_and_keeps_original_image_name(self):
        file_name = r"a[b]\c).png"
        ref_path = "images/a%5Bb%5D%5Cc%29.png"
        document = ImageParser(file_name=file_name, file_type="png").parse_into_text(
            PNG_BYTES
        )

        self.assertEqual(r"![a\[b\]\\c).png](images/a%5Bb%5D%5Cc%29.png)", document.content)
        _, refs = _resolve_images(document.images, "request-1")
        self.assertEqual(file_name, refs[0].filename)
        self.assertEqual(ref_path, refs[0].original_ref)

    def test_empty_filename_uses_go_default(self):
        document = ImageParser(file_type="png").parse_into_text(PNG_BYTES)

        self.assertEqual("![image.png](images/image.png)", document.content)
        self.assertIn("images/image.png", document.images)

    def test_content_mime_detection_matches_image_signatures(self):
        self.assertEqual("image/png", detect_image_mime(PNG_BYTES))
        self.assertEqual("image/jpeg", detect_image_mime(b"\xff\xd8\xff\xe0jpeg"))
        self.assertEqual("image/gif", detect_image_mime(b"GIF89a"))
        self.assertEqual("image/bmp", detect_image_mime(b"BMdata"))
        self.assertEqual("image/tiff", detect_image_mime(b"II*\x00data"))
        self.assertEqual("image/webp", detect_image_mime(b"RIFFxxxxWEBPdata"))
        self.assertEqual("text/plain; charset=utf-8", detect_image_mime(b"plain text"))

    def test_main_image_resolution_sniffs_bytes_not_extension(self):
        image_path = "images/photo.jpg"
        _, refs = _resolve_images(
            {image_path: base64.b64encode(PNG_BYTES).decode("ascii")},
            "request-1",
        )

        self.assertEqual(1, len(refs))
        self.assertEqual("photo.jpg", refs[0].filename)
        self.assertEqual(image_path, refs[0].original_ref)
        self.assertEqual("image/png", refs[0].mime_type)
        self.assertEqual(PNG_BYTES, refs[0].image_data)

    def test_stream_resolution_unquotes_filename_and_frees_source(self):
        images = {
            "images/photo%20one.png": base64.b64encode(PNG_BYTES).decode("ascii")
        }
        refs = list(_iter_image_refs(images))

        self.assertEqual({}, images)
        self.assertEqual("photo one.png", refs[0].filename)
        self.assertEqual("image/png", refs[0].mime_type)

    def test_registry_routes_supported_image_extensions_to_image_parser(self):
        for extension in ("jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"):
            with self.subTest(extension=extension):
                self.assertIs(registry.get_parser_class("", extension), ImageParser)


if __name__ == "__main__":
    unittest.main()
