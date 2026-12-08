import io
import json
import unittest
import zipfile

from docreader.parser.mineru_layout import (
    extract_mineru_content_list_from_response,
    extract_mineru_content_list_from_zip,
    mineru_source_blocks,
)


LEGACY_CONTENT = [
    {
        "type": "text",
        "text": "8.14.11 索夹与吊索施工应符合下列规定：",
        "page_idx": 56,
        "bbox": [80, 100, 900, 120],
    },
    {
        "type": "text",
        "text": "1 在满足施工需要的前提下，应减小猫道面层开孔面积。",
        "page_idx": 56,
        "bbox": [80, 130, 920, 170],
    },
    {
        "type": "table",
        "table_body": "<table><tr><td>高度</td><td>12m</td></tr></table>",
        "table_caption": ["表 1"],
        "page_idx": 57,
        "bbox": [50, 10, 950, 2000],
    },
]


MIDDLE = {
    "schema": "docvortex.middle",
    "schema_version": "2.0",
    "pages": [
        {
            "page_idx": 4,
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "bbox": [0.1, 0.2, 0.9, 0.3],
                    "content": [
                        {"type": "text", "content": "设备"},
                        {"type": "hyperlink", "content": [{"type": "text", "content": "验收合格"}]},
                    ],
                },
                {
                    "type": "table",
                    "index": 1,
                    "bbox": [0.1, 0.4, 0.9, 0.8],
                    "content": [
                        {"type": "table_caption", "bbox": [0.1, 0.4, 0.9, 0.45], "content": [{"type": "text", "content": "设备参数表"}]},
                        {"type": "table_body", "bbox": [0.1, 0.46, 0.9, 0.8], "content": "<table><tr><td>限值</td><td>1.5毫米</td></tr></table>"},
                    ],
                },
            ],
        }
    ],
}


class MinerULayoutTests(unittest.TestCase):
    def test_legacy_content_list_aligns_pages_and_boxes(self):
        markdown = (
            "## 8.14.11 索夹与吊索施工应符合下列规定：\n\n"
            "1 在满足施工需要的前提下，应减小猫道面层开孔面积。\n\n"
            "表 1\n\n| 高度 | 12m |\n| --- | --- |\n"
        )
        blocks = mineru_source_blocks(markdown, json.dumps(LEGACY_CONTENT, ensure_ascii=False), "pdf")
        self.assertEqual(3, len(blocks))
        self.assertEqual(57, blocks[0]["locator"]["page"])
        self.assertEqual([0.08, 0.1, 0.9, 0.12], blocks[0]["locator"]["bbox"])
        self.assertEqual(58, blocks[2]["locator"]["page"])
        self.assertNotIn("bbox", blocks[2]["locator"])
        self.assertEqual("exact", blocks[0]["locator"]["mapping"])

        string_form = json.dumps(json.dumps(LEGACY_CONTENT, ensure_ascii=False), ensure_ascii=False)
        self.assertEqual(3, len(mineru_source_blocks(markdown, string_form, "pdf")))
        self.assertEqual([], mineru_source_blocks(markdown, json.dumps(LEGACY_CONTENT), "docx"))

    def test_middle_json_nested_blocks_and_validation(self):
        markdown = "设备验收合格\n\n设备参数表\n\n|限值|1.5毫米|"
        blocks = mineru_source_blocks(markdown, json.dumps(MIDDLE, ensure_ascii=False), "pdf")
        self.assertEqual(3, len(blocks))
        self.assertEqual(5, blocks[0]["locator"]["page"])
        self.assertEqual([0.1, 0.2, 0.9, 0.3], blocks[0]["locator"]["bbox"])
        self.assertEqual("mineru:2:4:0", blocks[0]["locator"]["source_id"])
        self.assertEqual([0.1, 0.46, 0.9, 0.8], blocks[2]["locator"]["bbox"])

        invalid = json.loads(json.dumps(MIDDLE))
        invalid["schema_version"] = "9.0"
        self.assertEqual([], mineru_source_blocks(markdown, json.dumps(invalid), "pdf"))

    def test_zip_prefers_valid_middle_json_then_shallowest_legacy(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("doc/doc.md", "x")
            archive.writestr("doc/doc_content_list.json", "[1]")
            archive.writestr("doc/auto/doc_content_list.json", "[2]")
        self.assertEqual(b"[1]", extract_mineru_content_list_from_zip(output.getvalue()))

        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("doc/middle_json.json", json.dumps(MIDDLE))
            archive.writestr("doc/doc_content_list.json", "[1]")
        self.assertEqual(
            MIDDLE,
            json.loads(extract_mineru_content_list_from_zip(output.getvalue())),
        )

    def test_legacy_response_content_list_uses_selected_result_key(self):
        body = {
            "results": {
                "report": {"md_content": "text", "content_list": LEGACY_CONTENT},
                "other": {"content_list": [{"page_idx": 99}]},
            }
        }
        raw = extract_mineru_content_list_from_response(body, "report")
        self.assertEqual(LEGACY_CONTENT, json.loads(raw))
        self.assertIsNone(extract_mineru_content_list_from_response(body, "missing"))

    def test_alignment_does_not_assign_unmatched_or_ambiguous_text(self):
        markdown = "First matched line.\nUnmatched evidence in between.\nLast matched line."
        raw = [
            {"type": "text", "text": "First matched line.", "page_idx": 1},
            {"type": "text", "text": "Not present", "page_idx": 1},
            {"type": "text", "text": "Last matched line.", "page_idx": 1},
        ]
        blocks = mineru_source_blocks(markdown, raw, "pdf")
        self.assertEqual(2, len(blocks))
        self.assertNotIn("bbox", blocks[0]["locator"])
        self.assertEqual(markdown.index("Last"), blocks[1]["start"])

        repeated = [{"type": "text", "text": "Repeated paragraph", "page_idx": 0}]
        self.assertEqual([], mineru_source_blocks("Repeated paragraph\nRepeated paragraph", repeated, "pdf"))
        numeric = [{"type": "text", "text": "limit 1.5 mm", "page_idx": 0}]
        self.assertEqual([], mineru_source_blocks("limit 15 mm", numeric, "pdf"))


if __name__ == "__main__":
    unittest.main()
