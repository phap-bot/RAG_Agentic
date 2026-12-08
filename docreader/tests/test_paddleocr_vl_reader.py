import base64
import json
import os
import unittest
from unittest import mock

from docreader.client.domain_reader import ReadRequest
from docreader.parser.paddleocr_vl_reader import (
    PaddleOCRVLReader,
    PaddleOCRVLReaderError,
    ping_paddleocr_vl,
)
from docreader.parser.paddleocr_vl_cloud_reader import (
    PaddleOCRVLCloudReader,
    ping_paddleocr_vl_cloud,
)
from docreader.utils.ssrf import reset_ssrf_whitelist_cache_for_test


class _Response:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self.content = body

    def close(self):
        return None


class _Session:
    def __init__(self, response):
        self.response = response
        self.posts = []
        self.gets = []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self.response

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        return self.response


class _QueueSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.posts = []
        self.gets = []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self.responses.pop(0)

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        return self.responses.pop(0)


class PaddleOCRVLReaderTest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"SSRF_WHITELIST": "127.0.0.1"})
        self.env.start()
        reset_ssrf_whitelist_cache_for_test()

    def tearDown(self):
        self.env.stop()
        reset_ssrf_whitelist_cache_for_test()

    def test_missing_endpoint_and_content_are_domain_errors(self):
        self.assertEqual(
            "PaddleOCR-VL endpoint is not configured",
            PaddleOCRVLReader().read(ReadRequest(file_content=b"x")).error,
        )
        reader = PaddleOCRVLReader({"paddleocr_vl_endpoint": "http://127.0.0.1:8080"})
        self.assertEqual("no file content provided", reader.read(ReadRequest()).error)

    def test_payload_and_response_merge_tables_images_and_layout(self):
        image = base64.b64encode(b"png-bytes").decode()
        response = _Response(
            200,
            json.dumps(
                {
                    "errorCode": 0,
                    "result": {
                        "layoutParsingResults": [
                            {
                                "markdown": {
                                    "text": "# First\n\n![](images/a.png)\n\n<table><tr><th>A</th></tr><tr><td>B</td></tr></table>",
                                    "images": {"images/a.png": image, "unused.png": image},
                                },
                                "prunedResult": {
                                    "width": 100,
                                    "height": 200,
                                    "parsing_res_list": [
                                        {
                                            "block_content": "<p># First</p>",
                                            "block_bbox": [-1, 0, 50, 100],
                                        }
                                    ],
                                },
                            },
                            {
                                "markdown": {
                                    "text": "Second",
                                    "images": {"images/a.png": "bad-duplicate"},
                                }
                            },
                        ]
                    },
                }
            ).encode(),
        )
        session = _Session(response)
        reader = PaddleOCRVLReader(
            {
                "paddleocr_vl_endpoint": "http://127.0.0.1:8080/",
                "paddleocr_vl_use_seal_recognition": "false",
                "paddleocr_vl_use_chart_recognition": "true",
            },
            session=session,
        )
        result = reader.read(
            ReadRequest(file_content=b"%PDF", file_name="report.pdf", file_type="pdf")
        )

        self.assertEqual("http://127.0.0.1:8080/layout-parsing", session.posts[0][0])
        payload = session.posts[0][1]["json"]
        self.assertEqual(0, payload["fileType"])
        self.assertEqual(base64.b64encode(b"%PDF").decode(), payload["file"])
        self.assertFalse(payload["useSealRecognition"])
        self.assertTrue(payload["useChartRecognition"])
        self.assertTrue(payload["mergeTables"])
        self.assertIn("# First", result.markdown_content)
        self.assertIn("Second", result.markdown_content)
        self.assertEqual([b"png-bytes"], [item.image_data for item in result.image_refs])
        self.assertEqual(2, len(result.source_blocks))
        self.assertEqual([0.0, 0.0, 0.5, 0.5], result.source_blocks[0]["locator"]["bbox"])

    def test_image_file_type_and_original_reference(self):
        response = _Response(
            200,
            b'{"errorCode":0,"result":{"layoutParsingResults":[]}}',
        )
        session = _Session(response)
        reader = PaddleOCRVLReader({"paddleocr_vl_endpoint": "http://127.0.0.1:8080"}, session=session)
        request = ReadRequest(
            file_content=b"\x89PNG\r\n\x1a\nimage",
            file_name="photo.png",
            file_type="png",
        )
        result = reader.read(request)
        self.assertEqual(1, session.posts[0][1]["json"]["fileType"])
        self.assertTrue(result.markdown_content.startswith("![photo.png](images/photo.png)"))
        self.assertTrue(result.image_refs[0].is_original)

    def test_http_and_protocol_failures_raise(self):
        reader = PaddleOCRVLReader(
            {"paddleocr_vl_endpoint": "http://127.0.0.1:8080"},
            session=_Session(_Response(502, b"upstream")),
        )
        with self.assertRaisesRegex(PaddleOCRVLReaderError, "status 502"):
            reader.read(ReadRequest(file_content=b"x", file_type="pdf"))

        reader = PaddleOCRVLReader(
            {"paddleocr_vl_endpoint": "http://127.0.0.1:8080"},
            session=_Session(_Response(200, b'{"errorCode":7,"errorMsg":"bad"}')),
        )
        with self.assertRaisesRegex(PaddleOCRVLReaderError, "error 7: bad"):
            reader.read(ReadRequest(file_content=b"x", file_type="pdf"))

    def test_ping_contract(self):
        self.assertEqual((False, "未配置 PaddleOCR-VL 端点"), ping_paddleocr_vl(""))
        self.assertEqual(
            (True, ""),
            ping_paddleocr_vl(
                "http://127.0.0.1:8080", session=_Session(_Response(404, b"not found"))
            ),
        )
        self.assertEqual(
            (False, "PaddleOCR-VL 服务返回状态 503"),
            ping_paddleocr_vl(
                "http://127.0.0.1:8080", session=_Session(_Response(503, b"down"))
            ),
        )

    def test_cloud_reader_submits_polls_and_parses_jsonl(self):
        session = _QueueSession(
            [
                _Response(200, b'{"data":{"jobId":"job-1"},"errorCode":0}'),
                _Response(
                    200,
                    b'{"data":{"state":"done","resultUrl":{"jsonUrl":"http://127.0.0.1:8080/result.jsonl"}}}',
                ),
                _Response(
                    200,
                    b'{"result":{"layoutParsingResults":[{"markdown":{"text":"# Parsed"}}]}}\n',
                ),
            ]
        )
        reader = PaddleOCRVLCloudReader(
            {
                "paddleocr_vl_cloud_token": "token",
                "paddleocr_vl_cloud_base_url": "http://127.0.0.1:8080/jobs",
                "paddleocr_vl_cloud_model": "test-model",
                "paddleocr_vl_cloud_use_chart_recognition": "true",
            },
            session=session,
        )

        result = reader.read(
            ReadRequest(file_content=b"%PDF", file_name="report.pdf", file_type="pdf")
        )

        self.assertEqual("http://127.0.0.1:8080/jobs", session.posts[0][0])
        self.assertEqual("test-model", session.posts[0][1]["data"]["model"])
        self.assertEqual("bearer token", session.posts[0][1]["headers"]["Authorization"])
        self.assertTrue(
            json.loads(session.posts[0][1]["data"]["optionalPayload"])[
                "useChartRecognition"
            ]
        )
        self.assertEqual("# Parsed", result.markdown_content)
        self.assertEqual("http://127.0.0.1:8080/jobs/job-1", session.gets[0][0])
        self.assertEqual("http://127.0.0.1:8080/result.jsonl", session.gets[1][0])

    def test_cloud_availability_only_checks_token_configuration(self):
        self.assertEqual((False, "未配置 PaddleOCR-VL Cloud Token"), ping_paddleocr_vl_cloud(""))
        self.assertEqual((True, ""), ping_paddleocr_vl_cloud("token"))

    def test_cloud_downloads_only_referenced_images_and_aligns_layout(self):
        session = _QueueSession(
            [
                _Response(200, b'{"data":{"jobId":"job-2"}}'),
                _Response(
                    200,
                    b'{"data":{"state":"done","resultUrl":{"jsonUrl":"http://127.0.0.1:8080/result"}}}',
                ),
                _Response(
                    200,
                    (
                        '{"result":{"layoutParsingResults":[{"markdown":'
                        '{"text":"# Page\\n\\n![crop](images/crop.png)",'
                        '"images":{"images/crop.png":"http://127.0.0.1:8080/crop",'
                        '"unused.png":"http://127.0.0.1:8080/unused"}},'
                        '"prunedResult":{"width":100,"height":100,'
                        '"parsing_res_list":[{"block_content":"Page",'
                        '"block_bbox":[10,20,80,90]}]}}]}}\n'
                    ).encode(),
                ),
                _Response(200, b"crop-bytes"),
            ]
        )
        reader = PaddleOCRVLCloudReader(
            {
                "paddleocr_vl_cloud_token": "token",
                "paddleocr_vl_cloud_base_url": "http://127.0.0.1:8080/jobs",
            },
            session=session,
        )

        result = reader.read(
            ReadRequest(file_content=b"pdf", file_name="x.pdf", file_type="pdf")
        )

        self.assertEqual("http://127.0.0.1:8080/crop", session.gets[2][0])
        self.assertEqual(b"crop-bytes", result.image_refs[0].image_data)
        self.assertEqual("images/crop.png", result.image_refs[0].original_ref)
        self.assertEqual([0.1, 0.2, 0.8, 0.9], result.source_blocks[0]["locator"]["bbox"])


if __name__ == "__main__":
    unittest.main()
