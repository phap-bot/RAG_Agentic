import base64
import json
import unittest

from docreader.parser.mineru_result import (
    mineru_image_original_refs,
    mineru_result_lookup_keys,
    mineru_upload_file_name,
    normalize_mineru_image_path,
    normalize_mineru_markdown,
    parse_mineru_file_parse_response,
    process_mineru_images,
    resolve_mineru_parse_method,
)


class MinerUResultTest(unittest.TestCase):
    def test_parse_method_preserves_explicit_and_legacy_modes(self):
        self.assertEqual("auto", resolve_mineru_parse_method())
        self.assertEqual("auto", resolve_mineru_parse_method("", True))
        self.assertEqual("txt", resolve_mineru_parse_method("", False))
        self.assertEqual("ocr", resolve_mineru_parse_method(" OCR ", False))
        self.assertEqual("auto", resolve_mineru_parse_method("invalid", True))

    def test_upload_filename_sanitizes_path_controls_and_extension(self):
        self.assertEqual(
            "Illustrator 研报.pdf",
            mineru_upload_file_name("reports/Illustrator 研报.pdf", "pdf"),
        )
        self.assertEqual(
            "Illustrator export.pdf",
            mineru_upload_file_name("reports/\r\nIllustrator\x00 export", "pdf"),
        )
        self.assertEqual("report.pdf", mineru_upload_file_name("report", "pdf"))
        self.assertEqual("document.pdf", mineru_upload_file_name("", ".PDF"))
        self.assertEqual("document", mineru_upload_file_name("", "../pdf"))

    def test_result_keys_prefer_upload_stem_then_legacy_keys(self):
        self.assertEqual(
            ["Illustrator 研报", "document", "files"],
            mineru_result_lookup_keys("Illustrator 研报.pdf"),
        )

        body = {
            "results": {
                "Illustrator 研报": {"md_content": "from-stem", "images": {}},
                "document": {"md_content": "legacy", "images": {}},
            }
        }
        markdown, images, key = parse_mineru_file_parse_response(
            json.dumps(body, ensure_ascii=False).encode(), "Illustrator 研报.pdf"
        )
        self.assertEqual(("from-stem", {}, "Illustrator 研报"), (markdown, images, key))

    def test_response_parser_supports_files_and_empty_fallback(self):
        markdown, images, key = parse_mineru_file_parse_response(
            {"results": {"files": {"md_content": "from-files", "images": {}}}},
            "document.pdf",
        )
        self.assertEqual("from-files", markdown)
        self.assertEqual({}, images)
        self.assertEqual("files", key)
        with self.assertRaises(ValueError):
            parse_mineru_file_parse_response(b"not-json", "document")

    def test_markdown_normalization_only_unescapes_images_and_headings(self):
        source = "\\# Heading\n!\\[cover\\](images/cover.jpg)\n\\<details>keep</details>"
        result = normalize_mineru_markdown(source)
        self.assertIn("# Heading", result)
        self.assertIn("![cover](images/cover.jpg)", result)
        self.assertIn(r"\<details>keep</details>", result)

    def test_image_path_matching_handles_variants_and_deduplicates(self):
        markdown = (
            "![](images/cover.jpg)\n"
            '<img src="./images/cover.jpg">\n'
            "![](plain.jpg)\n"
            "![](images/cover.jpg)"
        )
        self.assertEqual("cover.jpg", normalize_mineru_image_path("%2E%2Fimages/cover.jpg"))
        self.assertEqual(
            ["images/cover.jpg", "./images/cover.jpg"],
            mineru_image_original_refs(markdown, "cover.jpg"),
        )

    def test_process_images_decodes_data_uri_and_raw_payloads_without_rewriting(self):
        data = b"\x89PNG\r\n\x1a\nimage-bytes"
        encoded = base64.b64encode(data).decode("ascii")
        markdown = "![](images/cover.jpg)\n<img src='./images/profile.jpg'>"
        refs, unchanged = process_mineru_images(
            markdown,
            {
                "cover.jpg": "data:image/png;base64," + encoded,
                "profile.jpg": encoded,
                "missing.jpg": encoded,
            },
        )
        self.assertEqual(markdown, unchanged)
        self.assertEqual(2, len(refs))
        self.assertEqual({"images/cover.jpg", "./images/profile.jpg"}, {ref.original_ref for ref in refs})
        self.assertEqual({data}, {ref.image_data for ref in refs})
        self.assertEqual({"image/png", "image/jpeg"}, {ref.mime_type for ref in refs})


if __name__ == "__main__":
    unittest.main()
