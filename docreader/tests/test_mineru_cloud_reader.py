import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import unittest
import zipfile
from unittest import mock

from docreader.client.domain_reader import ReadRequest
from docreader.parser.mineru_cloud_reader import (
    DEFAULT_MINERU_CLOUD_TIMEOUT,
    MinerUCloudReader,
    MinerUCloudReaderError,
    ping_mineru_cloud,
)
from docreader.utils.ssrf import reset_ssrf_whitelist_cache_for_test


def _zip_result():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("doc/markdown.md", "# Cloud\n\n![](images/page.png)")
        archive.writestr("doc/images/page.png", b"cloud-image")
        archive.writestr(
            "doc/doc_content_list.json",
            '[{"type":"text","text":"Cloud","page_idx":1,"bbox":[100,200,900,400]}]',
        )
    return output.getvalue()


class _CloudState:
    def __init__(self):
        self.api_key = "cloud-key"
        self.poll_states = ["running", "done"]
        self.poll_count = 0
        self.uploaded = b""
        self.upload_auth = ""
        self.apply_payload = None
        self.auth = ""
        self.zip_data = _zip_result()
        self.inline = "# Inline cloud result"
        self.fail_message = ""


class _CloudHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    @property
    def state(self):
        return self.server.state

    def _write(self, status, value, content_type="application/json"):
        body = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path == "/file-urls/batch":
            self.state.auth = self.headers.get("Authorization", "")
            self.state.apply_payload = json.loads(body)
            if self.state.api_key and self.state.auth != f"Bearer {self.state.api_key}":
                self._write(401, {"code": 401, "msg": "bad key"})
                return
            upload_url = f"http://127.0.0.1:{self.server.server_port}/signed/upload"
            self._write(
                200,
                {"code": 0, "msg": "ok", "data": {"batch_id": "batch-1", "file_urls": [upload_url]}},
            )
            return
        self._write(404, {})

    def do_PUT(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.state.upload_auth = self.headers.get("Authorization", "")
        self.state.uploaded = self.rfile.read(length)
        self._write(200, b"", "text/plain")

    def do_GET(self):
        if self.path == "/extract-results/batch/batch-1":
            state = self.state.poll_states[min(self.state.poll_count, len(self.state.poll_states) - 1)]
            self.state.poll_count += 1
            item = {"state": state, "file_name": "report.pdf"}
            if state == "failed":
                item["err_msg"] = self.state.fail_message
            elif state == "done":
                if self.state.fail_message:
                    item["err_msg"] = self.state.fail_message
                elif self.state.inline:
                    item["markdown"] = self.state.inline
                else:
                    item["full_zip_url"] = f"http://127.0.0.1:{self.server.server_port}/result.zip"
            self._write(200, {"code": 0, "data": {"extract_result": [item]}})
            return
        if self.path == "/result.zip":
            self._write(200, self.state.zip_data, "application/zip")
            return
        self._write(404, {})


class _CloudServer:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _CloudHandler)
        self.httpd.state = _CloudState()
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.httpd.server_port}"

    @property
    def state(self):
        return self.httpd.state

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


class MinerUCloudReaderTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"SSRF_WHITELIST": "127.0.0.1"}, clear=False)
        self.env.start()
        reset_ssrf_whitelist_cache_for_test()

    def tearDown(self):
        self.env.stop()
        reset_ssrf_whitelist_cache_for_test()

    def test_missing_config_and_timeout_defaults(self):
        self.assertEqual(
            "MinerU Cloud API key is not configured",
            MinerUCloudReader().read(ReadRequest(file_content=b"x")).error,
        )
        with mock.patch.dict(os.environ, {"WEKNORA_MINERU_CLOUD_TIMEOUT": ""}):
            self.assertEqual(DEFAULT_MINERU_CLOUD_TIMEOUT, MinerUCloudReader({}).timeout)

    def test_apply_upload_inline_result_and_html_model(self):
        server = _CloudServer()
        try:
            reader = MinerUCloudReader(
                {
                    "mineru_api_key": "cloud-key",
                    "mineru_cloud_model": "vlm",
                    "mineru_cloud_enable_ocr": "false",
                }
            )
            reader.base_url = server.url
            reader.poll_interval = 0.001
            result = reader.read(
                ReadRequest(file_content=b"pdf", file_name="report.html", file_type="html")
            )
            self.assertEqual("# Inline cloud result", result.markdown_content)
            self.assertEqual(b"pdf", server.state.uploaded)
            self.assertEqual("", server.state.upload_auth)
            self.assertEqual("Bearer cloud-key", server.state.auth)
            self.assertEqual("MinerU-HTML", server.state.apply_payload["model_version"])
            self.assertFalse(server.state.apply_payload["is_ocr"])
        finally:
            server.close()

    def test_zip_result_images_and_source_blocks(self):
        server = _CloudServer()
        server.state.inline = ""
        try:
            reader = MinerUCloudReader({"mineru_api_key": "cloud-key"})
            reader.base_url = server.url
            reader.poll_interval = 0.001
            result = reader.read(
                ReadRequest(file_content=b"pdf", file_name="report.pdf", file_type="pdf")
            )
            self.assertTrue(result.markdown_content.startswith("# Cloud"))
            self.assertEqual(b"cloud-image", result.image_refs[0].image_data)
            self.assertEqual(1, len(result.source_blocks))
            self.assertEqual(2, result.source_blocks[0]["locator"]["page"])
        finally:
            server.close()

    def test_failed_batch_and_timeout(self):
        server = _CloudServer()
        server.state.poll_states = ["failed"]
        server.state.inline = ""
        server.state.fail_message = "bad input"
        try:
            reader = MinerUCloudReader({"mineru_api_key": "cloud-key"})
            reader.base_url = server.url
            reader.poll_interval = 0.001
            with self.assertRaisesRegex(MinerUCloudReaderError, "bad input"):
                reader.read(ReadRequest(file_content=b"x", file_name="a.pdf", file_type="pdf"))
        finally:
            server.close()

        server = _CloudServer()
        server.state.poll_states = ["running"]
        try:
            reader = MinerUCloudReader({"mineru_api_key": "cloud-key"})
            reader.base_url = server.url
            reader.timeout = 0.05
            reader.poll_interval = 0.005
            with self.assertRaisesRegex(MinerUCloudReaderError, "timed out"):
                reader.read(ReadRequest(file_content=b"x", file_name="a.pdf", file_type="pdf"))
        finally:
            server.close()

    def test_ping_cloud_api_key(self):
        server = _CloudServer()
        try:
            self.assertEqual((True, ""), ping_mineru_cloud("cloud-key", base_url=server.url))
            ok, message = ping_mineru_cloud("", base_url=server.url)
            self.assertFalse(ok)
            self.assertIn("未配置", message)
            server.state.api_key = "other-key"
            ok, message = ping_mineru_cloud("cloud-key", base_url=server.url)
            self.assertFalse(ok)
            self.assertIn("无效", message)
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
