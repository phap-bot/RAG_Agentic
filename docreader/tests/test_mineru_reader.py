import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import threading
import unittest
import zipfile
from unittest import mock

from docreader.client.domain_reader import ReadRequest
from docreader.parser.mineru_reader import (
    MINERU_PROTOCOL_LEGACY,
    MINERU_PROTOCOL_V1,
    MinerUReader,
    MinerUReaderError,
    MinerUV1Client,
    detect_mineru_protocol,
    extract_markdown_zip,
    ping_mineru,
)
from docreader.utils.ssrf import reset_ssrf_whitelist_cache_for_test


def _json_bytes(value):
    return json.dumps(value).encode()


def _zip_fixture():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(
            "report/report.md",
            "# Report\n\n![](images/%E7%AC%AC%201%20%E9%A1%B5.png)\n"
            '<img src="./images/table.jpg">',
        )
        archive.writestr("report/images/第 1 页.png", b"png-1")
        archive.writestr("report/images/table.jpg", b"jpg-2")
        archive.writestr("report/images/unused.png", b"unused")
        archive.writestr(
            "report/doc_content_list.json",
            '[{"type":"text","text":"Report","page_idx":0,"bbox":[0,0,1000,1000]}]',
        )
    return output.getvalue()


class _State:
    def __init__(self, *, api_key="", v1=True, zip_data=None):
        self.api_key = api_key
        self.v1 = v1
        self.zip_data = zip_data or _zip_fixture()
        self.uploaded = b""
        self.upload_auth = ""
        self.upload_mime = ""
        self.job_payload = None
        self.polls = 0
        self.poll_statuses = []
        self.canceled = False
        self.upload_url = ""
        self.put_auth = ""


class _MinerHandler(BaseHTTPRequestHandler):
    server_version = "MinerTest/1"

    def log_message(self, *_args):
        return

    @property
    def state(self):
        return self.server.state

    def _write(self, status, body, content_type="application/json"):
        if isinstance(body, dict):
            body = _json_bytes(body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authed(self):
        return not self.state.api_key or self.headers.get("Authorization") == f"Bearer {self.state.api_key}"

    def do_GET(self):
        if self.path == "/v1/health":
            if self.state.v1:
                self._write(200, {"status": "ok", "version": "1.0"})
            else:
                self._write(404, {"detail": "Not Found"})
            return
        if self.path.startswith("/v1/parse/jobs"):
            if not self._authed():
                self._write(401, {"error": {"code": "invalid_api_key", "message": "bad key"}})
                return
            if self.path == "/v1/parse/jobs?limit=1":
                self._write(200, {"data": []})
                return
            status = "completed"
            if self.state.polls < len(self.state.poll_statuses):
                status = self.state.poll_statuses[self.state.polls]
            self.state.polls += 1
            file_info = {"name": "report.pdf", "status": status}
            if status == "completed":
                file_info["output_files"] = {"zip": {"file_id": "file-zip"}}
            if status == "failed":
                file_info["error"] = {"code": "parse_failed", "message": "corrupt pdf"}
            self._write(200, {"job_id": "job-1", "status": status, "files": [file_info]})
            return
        if self.path == "/v1/files/file-zip/content":
            if not self._authed():
                self._write(401, {"error": {"code": "invalid_api_key", "message": "bad key"}})
                return
            self._write(200, self.state.zip_data, "application/zip")
            return
        if self.path == "/docs":
            self._write(200, b"docs", "text/plain")
            return
        self._write(404, {})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path == "/file_parse":
            # The legacy contract is multipart; retain a response keyed to the
            # sanitized upload stem and let the test assert the multipart bytes.
            image = base64.b64encode(b"legacy-image").decode()
            self._write(
                200,
                {
                    "results": {
                        "report": {
                            "md_content": "# Legacy\n![](img.png)",
                            "images": {"img.png": image},
                            "content_list": [
                                {"type": "text", "text": "Legacy", "page_idx": 0}
                            ],
                        }
                    }
                },
            )
            self.server.legacy_body = body
            return
        if not self._authed():
            self._write(401, {"error": {"code": "invalid_api_key", "message": "bad key"}})
            return
        if self.path == "/v1/uploads":
            payload = json.loads(body)
            self.state.upload_mime = payload.get("mime_type", "")
            self.state.upload_auth = self.headers.get("Authorization", "")
            if self.state.upload_url:
                upload_url = self.state.upload_url
            else:
                upload_url = "/v1/uploads/upload-1/content"
            self._write(200, {"id": "upload-1", "status": "pending", "upload_url": upload_url, "upload_method": "PUT"})
            return
        if self.path == "/v1/uploads/upload-1/complete":
            self._write(200, {"status": "completed", "file": {"id": "file-src"}})
            return
        if self.path == "/v1/parse/jobs":
            self.state.job_payload = json.loads(body)
            self._write(202, {"job_id": "job-1", "status": "queued"})
            return
        self._write(404, {})

    def do_PUT(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.state.uploaded = self.rfile.read(length)
        self.state.put_auth = self.headers.get("Authorization", "")
        self._write(200, b"", "text/plain")

    def do_DELETE(self):
        if self.path == "/v1/parse/jobs/job-1" and self._authed():
            self.state.canceled = True
            self._write(200, {"status": "canceled"})
            return
        self._write(404, {})


class _Server:
    def __init__(self, state):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MinerHandler)
        self.httpd.state = state
        self.httpd.legacy_body = b""
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.httpd.server_port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


class _Response:
    def __init__(self, status, body):
        self.status_code = status
        self.content = body

    def close(self):
        return None


class _ProbeSession:
    def __init__(self, response):
        self.response = response

    def get(self, *_args, **_kwargs):
        return self.response


class MinerUReaderTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"SSRF_WHITELIST": "127.0.0.1"}, clear=False)
        self.env.start()
        reset_ssrf_whitelist_cache_for_test()

    def tearDown(self):
        self.env.stop()
        reset_ssrf_whitelist_cache_for_test()

    def test_protocol_detection_contract(self):
        self.assertEqual(MINERU_PROTOCOL_V1, detect_mineru_protocol(_ProbeSession(_Response(200, b'{"status":"ok"}')), "http://127.0.0.1"))
        self.assertEqual(MINERU_PROTOCOL_LEGACY, detect_mineru_protocol(_ProbeSession(_Response(404, b"not found")), "http://127.0.0.1"))
        self.assertEqual(MINERU_PROTOCOL_LEGACY, detect_mineru_protocol(_ProbeSession(_Response(405, b"")), "http://127.0.0.1"))
        with self.assertRaisesRegex(MinerUReaderError, "model_preload_files_missing: weights missing"):
            detect_mineru_protocol(_ProbeSession(_Response(503, _json_bytes({"error": {"code": "model_preload_files_missing", "message": "weights missing"}}))), "http://127.0.0.1")

    def test_extract_zip_resolves_nested_and_encoded_images(self):
        markdown, refs = extract_markdown_zip(_zip_fixture())
        self.assertIn("# Report", markdown)
        self.assertEqual([b"png-1", b"jpg-2"], [ref.image_data for ref in refs])
        self.assertEqual("image/jpeg", refs[1].mime_type)

    def test_legacy_reader_sends_safe_multipart_and_normalizes_images(self):
        state = _State(v1=False)
        server = _Server(state)
        try:
            reader = MinerUReader({"mineru_endpoint": server.url})
            result = reader.read(ReadRequest(file_content=b"pdf-bytes", file_name="reports/report.pdf", file_type="pdf"))
            self.assertEqual("# Legacy\n![](img.png)", result.markdown_content)
            self.assertEqual(b"legacy-image", result.image_refs[0].image_data)
            self.assertEqual(1, len(result.source_blocks))
            self.assertEqual(1, result.source_blocks[0]["locator"]["page"])
            self.assertIn(b'name="files"', server.httpd.legacy_body)
            self.assertIn(b'filename="report.pdf"', server.httpd.legacy_body)
            self.assertIn(b"pdf-bytes", server.httpd.legacy_body)
        finally:
            server.close()

    def test_v1_full_flow_and_job_payload(self):
        state = _State(api_key="server-key")
        server = _Server(state)
        try:
            client = MinerUV1Client(server.url, "server-key", job_timeout=5)
            client.poll_initial = 0.001
            client.poll_max = 0.002
            markdown, refs = client.parse(b"%PDF", "report.pdf", tier="advanced", ocr_mode="txt")
            self.assertTrue(markdown.startswith("# Report"))
            self.assertEqual(2, len(refs))
            self.assertEqual(b"%PDF", state.uploaded)
            self.assertEqual("Bearer server-key", state.put_auth)
            self.assertEqual("application/pdf", state.upload_mime)
            self.assertEqual("advanced", state.job_payload["tier"])
            self.assertEqual("txt", state.job_payload["ocr_mode"])
            self.assertEqual(["zip"], state.job_payload["output_formats"])
            reader = MinerUReader(
                {
                    "mineru_endpoint": server.url,
                    "mineru_server_api_key": "server-key",
                }
            )
            result = reader.read(
                ReadRequest(file_content=b"%PDF", file_name="report.pdf", file_type="pdf")
            )
            self.assertEqual(1, len(result.source_blocks))
            self.assertEqual(
                "mineru:legacy:0:0",
                result.source_blocks[0]["locator"]["source_id"],
            )
        finally:
            server.close()

    def test_v1_failed_job_and_timeout_cancel(self):
        state = _State()
        state.poll_statuses = ["failed"]
        server = _Server(state)
        try:
            client = MinerUV1Client(server.url, job_timeout=2)
            client.poll_initial = 0.001
            with self.assertRaisesRegex(MinerUReaderError, "parse_failed: corrupt pdf"):
                client.parse(b"x", "a.pdf")
        finally:
            server.close()

        state = _State()
        state.poll_statuses = ["running"] * 1000
        server = _Server(state)
        try:
            # Keep enough budget for the upload/job setup on slower Windows CI;
            # the poll loop itself still times out deterministically.
            client = MinerUV1Client(server.url, job_timeout=0.3)
            client.poll_initial = 0.001
            client.poll_max = 0.002
            with self.assertRaises(MinerUReaderError):
                client.parse(b"x", "a.pdf")
            self.assertTrue(state.canceled)
        finally:
            server.close()

    def test_ping_v1_auth_and_legacy(self):
        state = _State(api_key="server-key")
        server = _Server(state)
        try:
            self.assertEqual((True, ""), ping_mineru(server.url, "server-key"))
            ok, message = ping_mineru(server.url, "wrong")
            self.assertFalse(ok)
            self.assertIn("invalid", message.lower())
            ok, message = ping_mineru(server.url, "")
            self.assertFalse(ok)
            self.assertIn("required", message.lower())
        finally:
            server.close()

        state = _State(v1=False)
        server = _Server(state)
        try:
            self.assertEqual((True, ""), ping_mineru(server.url))
        finally:
            server.close()

    def test_cross_origin_upload_does_not_leak_api_key(self):
        storage_state = _State()
        storage = _Server(storage_state)
        api_state = _State(api_key="server-key")
        api_state.upload_url = storage.url + "/v1/uploads/upload-1/content"
        api = _Server(api_state)
        try:
            client = MinerUV1Client(api.url, "server-key", job_timeout=5)
            client.poll_initial = 0.001
            client.parse(b"bytes", "a.pdf")
            self.assertEqual("", storage_state.put_auth)
        finally:
            api.close()
            storage.close()

    def test_reader_rejects_missing_endpoint_without_network(self):
        result = MinerUReader().read(ReadRequest(file_content=b"x"))
        self.assertIn("not configured", result.error)

    def test_standalone_image_keeps_original_ref(self):
        state = _State(v1=False)
        server = _Server(state)
        try:
            reader = MinerUReader({"mineru_endpoint": server.url})
            request = ReadRequest(file_content=b"\x89PNG\r\n\x1a\nraw", file_name="photo.png", file_type="png")
            result = reader.read(request)
            self.assertTrue(result.markdown_content.startswith("![photo.png](images/photo.png)"))
            original = result.image_refs[-1]
            self.assertTrue(original.is_original)
            self.assertEqual("images/photo.png", original.original_ref)
            self.assertEqual("image/png", original.mime_type)
            self.assertEqual(request.file_content, original.image_data)
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
