import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from concurrent import futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import TestCase, main
from unittest.mock import patch

import grpc

from docreader.client import (
    AuthConfig,
    DocReaderClient,
    DocumentReader,
    DocReaderHTTPError,
    DocReaderFailure,
    DocReaderCallTimeoutError,
    DocReaderProtocolError,
    DocReaderRPCError,
    DocReaderUnavailableError,
    GRPCDocumentReader,
    HTTPDocumentReader,
    WeKnoraCloudSignedDocumentReader,
    ReadRequest,
    DOCREADER_PARSE_FAILED,
    DOCREADER_TIMEOUT,
    DOCREADER_UNAVAILABLE,
    classify_docreader_failure,
    merge_engine_catalog,
    read_with_timeout,
    create_document_reader,
    image_refs_from_response,
    max_message_size_from_env,
)
from docreader.proto import docreader_pb2, docreader_pb2_grpc
from docreader.utils.ssrf import reset_ssrf_whitelist_cache_for_test
from docreader.client.weknoracloud import _sign_headers


class _DocReaderServicer(docreader_pb2_grpc.DocReaderServicer):
    def __init__(self):
        self.metadata = []

    def _record_metadata(self, context):
        self.metadata = list(context.invocation_metadata())

    def Read(self, request, context):
        self._record_metadata(context)
        return docreader_pb2.ReadResponse(
            markdown_content=f"read:{request.file_name}",
            image_refs=[
                docreader_pb2.ImageRef(
                    filename="image.png",
                    original_ref="images/image.png",
                    mime_type="image/png",
                    storage_key="tenant/image.png",
                    image_data=b"png",
                )
            ],
        )

    def ReadStream(self, request, context):
        self._record_metadata(context)
        yield docreader_pb2.ReadStreamResponse(
            meta=docreader_pb2.ReadStreamMeta(
                markdown_content=f"stream:{request.file_name}",
                image_count=1,
                source_blocks=[
                    docreader_pb2.SourceBlock(
                        start=0,
                        end=6,
                        locator_json='{"type":"pdf","page":2}',
                    )
                ],
            )
        )
        yield docreader_pb2.ReadStreamResponse(
            image=docreader_pb2.ImageRef(
                filename="page.png", mime_type="image/png", image_data=b"page"
            )
        )

    def ListEngines(self, request, context):
        self._record_metadata(context)
        return docreader_pb2.ListEnginesResponse(
            engines=[
                docreader_pb2.ParserEngineInfo(
                    name="builtin", file_types=["md"], available=True
                )
            ]
        )

    def PreprocessImage(self, request, context):
        self._record_metadata(context)
        if request.image == b"not-a-page":
            return docreader_pb2.PreprocessImageResponse(
                fallback_needed=True, status="no_text"
            )
        if request.image == b"empty-success":
            return docreader_pb2.PreprocessImageResponse(status="ok")
        return docreader_pb2.PreprocessImageResponse(
            image=b"rectified:" + request.image, status="ok"
        )

    def GetInfo(self, request, context):
        self._record_metadata(context)
        return docreader_pb2.GetInfoResponse(version="1.2.3", commit_id="abc123")


class _ReconnectDocReaderServicer(_DocReaderServicer):
    def __init__(self, markdown, *, list_engines_unimplemented=False):
        super().__init__()
        self.markdown = markdown
        self.list_engines_unimplemented = list_engines_unimplemented
        self.list_engines_calls = 0

    def ListEngines(self, request, context):
        self.list_engines_calls += 1
        if self.list_engines_unimplemented:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "older docreader")
        return docreader_pb2.ListEnginesResponse()

    def ReadStream(self, request, context):
        yield docreader_pb2.ReadStreamResponse(
            meta=docreader_pb2.ReadStreamMeta(markdown_content=self.markdown)
        )


class _UnimplementedError(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNIMPLEMENTED

    def details(self):
        return "streaming RPC unavailable"


class _FallbackClient:
    def __init__(self):
        self.requests = []
        self.closed = False

    def read_stream(self, request, *, timeout=None):
        self.requests.append(("stream", request, timeout))
        raise _UnimplementedError()

    def read(self, request, *, timeout=None):
        self.requests.append(("read", request, timeout))
        return docreader_pb2.ReadResponse(
            markdown_content="unary markdown",
            metadata={"mode": "unary"},
            source_blocks=[
                docreader_pb2.SourceBlock(
                    start=0,
                    end=6,
                    locator_json='{"type":"page","page":1}',
                )
            ],
            image_refs=[
                docreader_pb2.ImageRef(
                    filename="fallback.png", image_data=b"fallback"
                )
            ],
        )

    def list_engines(self, request, *, timeout=None):
        return docreader_pb2.ListEnginesResponse(
            engines=[
                docreader_pb2.ParserEngineInfo(
                    name="fallback", file_types=["txt"], available=False,
                    unavailable_reason="disabled",
                )
            ]
        )

    def close(self):
        self.closed = True


class _NoMetaClient:
    def read_stream(self, request, *, timeout=None):
        return iter(
            [
                docreader_pb2.ReadStreamResponse(
                    image=docreader_pb2.ImageRef(filename="orphan.png")
                )
            ]
        )

    def close(self):
        pass


class _HTTPDocReaderHandler(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.__class__.requests.append((self.path, payload))
        if self.path == "/read":
            response = {
                "markdown_content": "http markdown",
                "metadata": {"mode": "http"},
                "image_refs": [
                    {
                        "filename": "http.png",
                        "original_ref": "images/http.png",
                        "mime_type": "image/png",
                        "image_data": base64.b64encode(b"http-image").decode("ascii"),
                    }
                ],
                "source_blocks": [
                    {
                        "start": 0,
                        "end": 4,
                        "locator_json": '{"type":"text","start":1,"end":4}',
                    }
                ],
            }
            self._send_json(200, response)
            return
        if self.path == "/list-engines":
            self._send_json(
                200,
                {
                    "engines": [
                        {
                            "name": "http-engine",
                            "description": "HTTP engine",
                            "file_types": ["pdf"],
                            "available": True,
                        }
                    ]
                },
            )
            return
        if self.path == "/redirect/read":
            self.send_response(302)
            self.send_header("Location", "http://example.com/read")
            self.end_headers()
            return
        self._send_json(404, {"error": "not found"})

    def _send_json(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _FakeStreamingHTTPResponse:
    def __init__(self, body, *, status_code=200, headers=None):
        self.body = body
        self.status_code = status_code
        self.headers = headers or {}
        self.is_redirect = status_code in {301, 302, 303, 307, 308}
        self.is_permanent_redirect = status_code in {308, 301}
        self.closed = False

    def iter_content(self, chunk_size):
        for offset in range(0, len(self.body), chunk_size):
            yield self.body[offset : offset + chunk_size]

    def close(self):
        self.closed = True


class _FakeStreamingHTTPSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


class DocReaderClientTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        cls.servicer = _DocReaderServicer()
        docreader_pb2_grpc.add_DocReaderServicer_to_server(cls.servicer, cls.server)
        cls.port = cls.server.add_insecure_port("127.0.0.1:0")
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop(None).wait()

    def setUp(self):
        self.client = DocReaderClient(
            f"127.0.0.1:{self.port}",
            auth_config=AuthConfig(auth_token="test-token"),
        )

    def tearDown(self):
        self.client.close()

    def test_read_sends_request_and_auth_metadata(self):
        response = self.client.read(
            docreader_pb2.ReadRequest(file_name="note.md", file_type="md")
        )

        self.assertEqual("read:note.md", response.markdown_content)
        self.assertIn(("authorization", "Bearer test-token"), self.servicer.metadata)
        refs = image_refs_from_response(response)
        self.assertEqual(
            [
                {
                    "filename": "image.png",
                    "original_ref": "images/image.png",
                    "mime_type": "image/png",
                    "storage_key": "tenant/image.png",
                }
            ],
            [ref.__dict__ for ref in refs],
        )

    def test_stream_and_list_engines(self):
        frames = list(
            self.client.read_stream(
                docreader_pb2.ReadRequest(file_name="scan.pdf", file_type="pdf")
            )
        )
        self.assertEqual("stream:scan.pdf", frames[0].meta.markdown_content)
        self.assertEqual(b"page", frames[1].image.image_data)

        engines = self.client.list_engines().engines
        self.assertEqual("builtin", engines[0].name)
        self.assertEqual(["md"], list(engines[0].file_types))

    def test_read_and_read_stream_reject_raw_file_over_limit_before_rpc(self):
        from unittest.mock import Mock

        request = docreader_pb2.ReadRequest(file_content=b"four", file_name="x")

        self.client.max_message_size = 4
        self.assertEqual("read:x", self.client.read(request).markdown_content)

        self.client.max_message_size = 3
        self.client._stub = Mock()

        for call in (self.client.read, self.client.read_stream):
            with self.subTest(rpc=call.__name__):
                with self.assertRaises(grpc.RpcError) as raised:
                    call(request)
                self.assertEqual(
                    grpc.StatusCode.RESOURCE_EXHAUSTED, raised.exception.code()
                )

        self.client._stub.Read.assert_not_called()
        self.client._stub.ReadStream.assert_not_called()

    def test_channel_allows_grpc_envelope_slack_over_raw_file_cap(self):
        from unittest.mock import patch

        with patch("docreader.client.reader.grpc.insecure_channel") as create_channel:
            create_channel.return_value = object()
            with patch("docreader.client.reader.docreader_pb2_grpc.DocReaderStub"):
                DocReaderClient(
                    "localhost:50051",
                    max_message_size=1234,
                )

        options = create_channel.call_args.kwargs["options"]
        self.assertIn(
            ("grpc.max_send_message_length", 1234 + (1 << 20)), options
        )
        self.assertIn(
            ("grpc.max_receive_message_length", 1234 + (1 << 20)), options
        )

    def test_bundled_auth_token_is_scoped_to_exact_docreader_address(self):
        with tempfile.TemporaryDirectory() as directory:
            token_path = Path(directory) / "token"
            token_path.write_text(" private-token \n", encoding="utf-8")
            env = {
                "DOCREADER_BUNDLED_TOKEN_FILE": str(token_path),
                "GRPC_AUTH_TOKEN": "",
            }
            with patch.dict(os.environ, env):
                self.assertEqual(
                    "private-token", AuthConfig.for_address("docreader:50051").auth_token
                )
                self.assertEqual(
                    "", AuthConfig.for_address("another.example:50051").auth_token
                )
                self.assertEqual("", AuthConfig.for_address("docreader:50052").auth_token)

                token_path.write_text("\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "empty bundled"):
                    AuthConfig.for_address("docreader:50051")

                env["GRPC_AUTH_TOKEN"] = "explicit"
                with patch.dict(os.environ, env):
                    self.assertEqual(
                        "explicit", AuthConfig.for_address("docreader:50051").auth_token
                    )

    def test_bundled_auth_token_missing_file_fails_closed(self):
        with patch.dict(
            os.environ,
            {
                "DOCREADER_BUNDLED_TOKEN_FILE": "missing-docreader-token",
                "GRPC_AUTH_TOKEN": "",
            },
        ):
            with self.assertRaisesRegex(ValueError, "read bundled DocReader credential"):
                AuthConfig.for_address("docreader:50051")

    def test_preprocess_image_and_get_info_rpc_methods(self):
        response = self.client.preprocess_image(
            b"photo", timeout=3, metadata=(("x-request", "client-test"),)
        )
        self.assertIn(("x-request", "client-test"), self.servicer.metadata)
        info = self.client.get_info(timeout=2)

        self.assertEqual(b"rectified:photo", response.image)
        self.assertEqual("ok", response.status)
        self.assertEqual(("1.2.3", "abc123"), (info.version, info.commit_id))
        self.assertIn(("authorization", "Bearer test-token"), self.servicer.metadata)

    def test_max_message_size_matches_go_defaults(self):
        with patch.dict(os.environ, {"MAX_FILE_SIZE_MB": "12"}):
            self.assertEqual(12 * 1024 * 1024, max_message_size_from_env())
        with patch.dict(os.environ, {"MAX_FILE_SIZE_MB": "invalid"}):
            self.assertEqual(50 * 1024 * 1024, max_message_size_from_env())
        with patch.dict(os.environ, {"MAX_FILE_SIZE_MB": " 12"}):
            self.assertEqual(50 * 1024 * 1024, max_message_size_from_env())

    def test_mtls_requires_cert_and_key_together(self):
        with self.assertRaisesRegex(ValueError, "must be set together"):
            AuthConfig(tls_enabled=True, cert_file="cert.pem").channel_credentials()

    def test_channel_options_preserve_go_transport_defaults(self):
        options = AuthConfig(server_name="reader.internal").channel_options(1234)
        self.assertIn(("grpc.lb_policy_name", "round_robin"), options)
        self.assertIn(("grpc.max_send_message_length", 1234), options)
        self.assertIn(("grpc.max_receive_message_length", 1234), options)
        self.assertIn(("grpc.ssl_target_name_override", "reader.internal"), options)

    def test_empty_image_response_preserves_go_nil_result(self):
        self.assertIsNone(image_refs_from_response(None))
        self.assertIsNone(image_refs_from_response(docreader_pb2.ReadResponse()))


class GRPCDocumentReaderTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        cls.servicer = _DocReaderServicer()
        docreader_pb2_grpc.add_DocReaderServicer_to_server(cls.servicer, cls.server)
        cls.port = cls.server.add_insecure_port("127.0.0.1:0")
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop(None).wait()

    def test_stream_maps_domain_result_and_source_blocks(self):
        reader = GRPCDocumentReader()
        self.assertIsInstance(reader, DocumentReader)
        reader.reconnect(f"127.0.0.1:{self.port}")
        result = reader.read(
            ReadRequest(
                file_name="scan.pdf",
                file_type="pdf",
                parser_engine="pdfium",
                parser_engine_overrides={"quality": "high"},
            )
        )

        self.assertEqual("stream:scan.pdf", result.markdown_content)
        self.assertEqual(["page.png"], [image.filename for image in result.image_refs])
        self.assertEqual(
            [{"start": 0, "end": 6, "locator": {"type": "pdf", "page": 2}}],
            result.source_blocks,
        )
        reader.close()
        self.assertFalse(reader.is_connected())

    def test_reconnect_probes_before_swap_and_close_clears_lifecycle(self):
        servers = []

        def start_server(markdown, *, list_engines_unimplemented=False):
            server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
            service = _ReconnectDocReaderServicer(
                markdown,
                list_engines_unimplemented=list_engines_unimplemented,
            )
            docreader_pb2_grpc.add_DocReaderServicer_to_server(service, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            servers.append(server)
            self.addCleanup(lambda: server.stop(None).wait())
            return f"127.0.0.1:{port}", service

        addr1, _ = start_server("server-one")
        addr2, service2 = start_server("server-two")
        legacy_addr, legacy = start_server(
            "legacy-server", list_engines_unimplemented=True
        )

        reader = GRPCDocumentReader(f" {addr1} ")
        self.addCleanup(reader.close)
        self.assertEqual("server-one", reader.read(ReadRequest()).markdown_content)

        with self.assertRaisesRegex(ValueError, "address cannot be empty"):
            reader.reconnect("   ")

        dead_server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        dead_port = dead_server.add_insecure_port("127.0.0.1:0")
        dead_server.stop(None).wait()
        with self.assertRaises(DocReaderRPCError):
            reader.reconnect(f"127.0.0.1:{dead_port}")
        self.assertTrue(reader.is_connected())
        self.assertEqual(addr1, reader.addr)
        self.assertEqual("server-one", reader.read(ReadRequest()).markdown_content)

        with patch.dict(
            os.environ,
            {
                "GRPC_TLS_ENABLED": "true",
                "GRPC_TLS_CA": "missing-docreader-ca.pem",
                "GRPC_TLS_CERT": "",
                "GRPC_TLS_KEY": "",
                "GRPC_AUTH_TOKEN": "",
            },
        ):
            with self.assertRaisesRegex(
                ValueError, "failed to read TLS certificate"
            ):
                reader.reconnect(addr2)
        self.assertTrue(reader.is_connected())
        self.assertEqual(addr1, reader.addr)

        reader.reconnect(addr2)
        self.assertGreater(service2.list_engines_calls, 0)
        self.assertEqual("server-two", reader.read(ReadRequest()).markdown_content)

        reader.reconnect(legacy_addr)
        self.assertGreater(legacy.list_engines_calls, 0)
        self.assertEqual("legacy-server", reader.read(ReadRequest()).markdown_content)

        reader.close()
        self.assertFalse(reader.is_connected())
        self.assertEqual("", reader.addr)
        with self.assertRaises(DocReaderUnavailableError):
            reader.read(ReadRequest())
        with self.assertRaisesRegex(RuntimeError, "client is closed"):
            reader.reconnect(addr1)
        self.assertFalse(reader.is_connected())
        self.assertEqual("", reader.addr)

    def test_unimplemented_stream_falls_back_to_unary(self):
        client = _FallbackClient()
        reader = GRPCDocumentReader("fake", client=client)
        result = reader.read(
            ReadRequest(file_name="note.md", file_type="md", request_id="req-1"),
            timeout=3,
        )

        self.assertEqual("unary markdown", result.markdown_content)
        self.assertEqual("unary", result.metadata["mode"])
        self.assertEqual("fallback.png", result.image_refs[0].filename)
        self.assertEqual("read", client.requests[-1][0])
        self.assertEqual("req-1", client.requests[-1][1].request_id)
        self.assertEqual("md", client.requests[-1][1].file_type)

    def test_missing_stream_metadata_is_protocol_error(self):
        reader = GRPCDocumentReader("fake", client=_NoMetaClient())
        with self.assertRaisesRegex(
            DocReaderProtocolError, "no metadata frame"
        ):
            reader.read(ReadRequest(file_name="orphan.pdf"))

    def test_disconnected_operations_raise_domain_error(self):
        reader = GRPCDocumentReader()
        with self.assertRaises(DocReaderUnavailableError):
            reader.read(ReadRequest(file_name="note.md"))
        with self.assertRaises(DocReaderUnavailableError):
            reader.list_engines()

    def test_list_engines_maps_domain_info(self):
        reader = GRPCDocumentReader("fake", client=_FallbackClient())
        engines = reader.list_engines({"preferred": "fallback"})
        self.assertEqual("fallback", engines[0].name)
        self.assertEqual(["txt"], engines[0].file_types)
        self.assertFalse(engines[0].available)
        self.assertEqual("disabled", engines[0].unavailable_reason)

    def test_preprocess_image_and_get_version_info(self):
        reader = GRPCDocumentReader(f"127.0.0.1:{self.port}")

        self.assertEqual(("1.2.3", "abc123"), reader.get_version_info(timeout=2))
        self.assertEqual((b"rectified:photo", False), reader.preprocess_image(b"photo"))
        self.assertEqual((b"", True), reader.preprocess_image(b"not-a-page"))
        self.assertEqual((b"", True), reader.preprocess_image(b"empty-success"))
        reader.close()

    def test_disconnected_preprocess_and_version_calls_raise_domain_error(self):
        reader = GRPCDocumentReader()
        with self.assertRaises(DocReaderUnavailableError):
            reader.preprocess_image(b"photo")
        with self.assertRaises(DocReaderUnavailableError):
            reader.get_version_info()

    def test_capability_rpc_failures_preserve_grpc_status(self):
        class _FailedClient:
            def preprocess_image(self, image, *, timeout=None):
                error = grpc.RpcError()
                error.code = lambda: grpc.StatusCode.UNAVAILABLE
                raise error

            def get_info(self, *, timeout=None):
                error = grpc.RpcError()
                error.code = lambda: grpc.StatusCode.UNAVAILABLE
                raise error

        reader = GRPCDocumentReader("fake", client=_FailedClient())
        with self.assertRaises(DocReaderRPCError) as preprocess_error:
            reader.preprocess_image(b"photo")
        with self.assertRaises(DocReaderRPCError) as info_error:
            reader.get_version_info()
        self.assertEqual(grpc.StatusCode.UNAVAILABLE, preprocess_error.exception.code())
        self.assertEqual(grpc.StatusCode.UNAVAILABLE, info_error.exception.code())

    def test_rpc_error_preserves_status_for_non_fallback_failures(self):
        class _FailedClient(_FallbackClient):
            def read_stream(self, request, *, timeout=None):
                error = grpc.RpcError()
                error.code = lambda: grpc.StatusCode.INTERNAL
                raise error

        reader = GRPCDocumentReader("fake", client=_FailedClient())
        with self.assertRaises(DocReaderRPCError) as raised:
            reader.read(ReadRequest(file_name="bad.md"))
        self.assertEqual(grpc.StatusCode.INTERNAL, raised.exception.code())


class HTTPDocumentReaderTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _HTTPDocReaderHandler)
        cls.port = cls.server.server_address[1]
        _HTTPDocReaderHandler.requests = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.whitelist = patch.dict(
            os.environ, {"SSRF_WHITELIST": "127.0.0.1"}, clear=False
        )
        self.whitelist.start()
        reset_ssrf_whitelist_cache_for_test()
        self.url = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.whitelist.stop()
        reset_ssrf_whitelist_cache_for_test()

    def test_read_encodes_request_and_maps_json_result(self):
        reader = HTTPDocumentReader(self.url)
        result = reader.read(
            ReadRequest(
                file_content=b"hello",
                file_name="note.md",
                file_type="md",
                parser_engine="markitdown",
                parser_engine_overrides={"quality": "high"},
                request_id="http-1",
            )
        )

        self.assertEqual("http markdown", result.markdown_content)
        self.assertEqual(b"http-image", result.image_refs[0].image_data)
        self.assertEqual(
            [{"start": 0, "end": 4, "locator": {"type": "text", "start": 1, "end": 4}}],
            result.source_blocks,
        )
        path, payload = _HTTPDocReaderHandler.requests[-1]
        self.assertEqual("/read", path)
        self.assertEqual(base64.b64encode(b"hello").decode("ascii"), payload["file_content"])
        self.assertEqual("markitdown", payload["config"]["parser_engine"])
        self.assertEqual("http-1", payload["request_id"])

    def test_reconnect_normalizes_probes_and_preserves_current_url_on_failure(self):
        reader = HTTPDocumentReader(self.url)
        _HTTPDocReaderHandler.requests = []

        reader.reconnect(f"127.0.0.1:{self.port}///")
        self.assertEqual(self.url, reader._base())
        self.assertEqual("/list-engines", _HTTPDocReaderHandler.requests[-1][0])

        with self.assertRaisesRegex(DocReaderHTTPError, "docreader probe failed"):
            reader.reconnect(self.url + "/bad")
        self.assertEqual(self.url, reader._base())

    def test_reconnect_rejects_empty_address(self):
        reader = HTTPDocumentReader(self.url)
        with self.assertRaisesRegex(DocReaderHTTPError, "address cannot be empty"):
            reader.reconnect("  ")

    def test_bare_address_uses_https_transport_and_keeps_active_scheme(self):
        bare_addr = f"127.0.0.1:{self.port}"
        with patch.dict(os.environ, {"DOCREADER_TRANSPORT": "HTTPS"}):
            reader = HTTPDocumentReader(bare_addr)
        self.assertEqual(f"https://{bare_addr}", reader._base())

        with patch.dict(os.environ, {"DOCREADER_TRANSPORT": "http"}):
            with patch.object(reader, "_list_engines_at", return_value=[]):
                reader.reconnect(f"{bare_addr}///")
        self.assertEqual(f"https://{bare_addr}", reader._base())

    def test_read_result_has_separate_cap_from_control_plane_json(self):
        body = json.dumps({"markdown_content": "x" * 1024}).encode()
        response = _FakeStreamingHTTPResponse(body)
        session = _FakeStreamingHTTPSession(response)
        reader = HTTPDocumentReader(self.url, session=session)
        reader.MAX_CONTROL_RESPONSE_BYTES = 16
        reader.MAX_RESULT_RESPONSE_BYTES = len(body)

        result = reader.read(ReadRequest(file_name="large.md"))

        self.assertEqual(1024, len(result.markdown_content))
        self.assertTrue(response.closed)
        self.assertTrue(session.calls[-1][1]["stream"])

    def test_http_json_responses_are_capped_and_error_preview_is_bounded(self):
        control_response = _FakeStreamingHTTPResponse(b"{" * 32)
        control = HTTPDocumentReader(
            self.url, session=_FakeStreamingHTTPSession(control_response)
        )
        control.MAX_CONTROL_RESPONSE_BYTES = 16
        with self.assertRaisesRegex(DocReaderHTTPError, "response exceeds maximum size"):
            control.list_engines()
        self.assertTrue(control_response.closed)

        result_response = _FakeStreamingHTTPResponse(b"{" * 32)
        result = HTTPDocumentReader(
            self.url, session=_FakeStreamingHTTPSession(result_response)
        )
        result.MAX_RESULT_RESPONSE_BYTES = 16
        with self.assertRaisesRegex(DocReaderHTTPError, "response exceeds maximum size"):
            result.read(ReadRequest(file_name="large.md"))
        self.assertTrue(result_response.closed)

        error_response = _FakeStreamingHTTPResponse(b"x" * 10000, status_code=502)
        failed = HTTPDocumentReader(
            self.url, session=_FakeStreamingHTTPSession(error_response)
        )
        with self.assertRaises(DocReaderHTTPError) as raised:
            failed.read(ReadRequest())
        self.assertLess(len(str(raised.exception)), 4200)
        self.assertTrue(error_response.closed)

    def test_list_engines_maps_json_result(self):
        reader = HTTPDocumentReader(self.url)
        engines = reader.list_engines({"tenant": "acme"})

        self.assertEqual("http-engine", engines[0].name)
        self.assertEqual(["pdf"], engines[0].file_types)
        self.assertTrue(engines[0].available)
        path, payload = _HTTPDocReaderHandler.requests[-1]
        self.assertEqual("/list-engines", path)
        self.assertEqual({"tenant": "acme"}, payload["config_overrides"])

    def test_preprocess_image_is_a_normal_fallback_for_http_transport(self):
        reader = HTTPDocumentReader(self.url)

        self.assertEqual((b"", True), reader.preprocess_image(b"photo"))

    def test_disconnected_and_http_status_errors_are_domain_errors(self):
        with self.assertRaisesRegex(DocReaderHTTPError, "not connected"):
            HTTPDocumentReader().read(ReadRequest(file_name="note.md"))

        reader = HTTPDocumentReader(self.url + "/bad")
        with self.assertRaisesRegex(DocReaderHTTPError, "status 404"):
            reader.read(ReadRequest(file_name="note.md"))

    def test_constructor_rejects_untrusted_direct_ip(self):
        self.whitelist.stop()
        with patch.dict(os.environ, {"SSRF_WHITELIST": ""}, clear=False):
            reset_ssrf_whitelist_cache_for_test()
            with self.assertRaisesRegex(DocReaderHTTPError, "SSRF validation"):
                HTTPDocumentReader(self.url)

    def test_cross_origin_redirect_is_blocked_before_replaying_payload(self):
        reader = HTTPDocumentReader(self.url + "/redirect")
        with self.assertRaisesRegex(DocReaderHTTPError, "cross-origin redirect"):
            reader.read(ReadRequest(file_name="note.md"))


class _CloudResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _CloudSession:
    def __init__(self, poll_payloads, submit_status=202):
        self.poll_payloads = list(poll_payloads)
        self.submit_status = submit_status
        self.posts = []
        self.gets = []

    def post(self, url, *, data, headers, timeout):
        self.posts.append((url, data, headers, timeout))
        return _CloudResponse(self.submit_status, {"task_id": "task-1"})

    def get(self, url, *, data, headers, timeout):
        self.gets.append((url, data, headers, timeout))
        return _CloudResponse(200, self.poll_payloads.pop(0))


class WeKnoraCloudReaderTest(TestCase):
    def test_preprocess_image_is_a_normal_fallback_for_cloud_transport(self):
        reader = WeKnoraCloudSignedDocumentReader("app", "key")
        self.assertEqual((b"", True), reader.preprocess_image(b"photo"))
        reader.close()

    @patch("docreader.client.weknoracloud.time.time", return_value=1700000000)
    @patch("docreader.client.weknoracloud.secrets.choice", return_value="n")
    def test_signer_matches_canonical_header_formula(self, _choice, _time):
        headers = _sign_headers("app", "key", "request", "{}")
        canonical = (
            "body=99914b932bd37a50b983c5e7c90ae93b"
            "&x-api-key=key&x-appid=app&x-nonce=nnnnnnnnnnnnnnnn"
            "&x-request-id=request&x-timestamp=1700000000"
        )
        self.assertEqual(hashlib.md5(canonical.encode()).hexdigest(), headers["X-Signature"])

    def test_signed_submit_poll_and_result_mapping(self):
        session = _CloudSession(
            [
                {"task_id": "task-1", "status": "running"},
                {
                    "task_id": "task-1",
                    "status": "completed",
                    "result": {
                        "markdown_content": "cloud markdown",
                        "metadata": {"mode": "cloud"},
                        "image_refs": [
                            {
                                "filename": "page.png",
                                "original_ref": "images/page.png",
                                "mime_type": "image/png",
                                "image_data": base64.b64encode(b"png").decode(),
                            }
                        ],
                        "source_blocks": [
                            {
                                "start": 0,
                                "end": 5,
                                "locator_json": '{"type":"pdf","page":1}',
                            }
                        ],
                    },
                },
            ]
        )
        reader = WeKnoraCloudSignedDocumentReader(
            "app-id",
            "api-key",
            session=session,
            initial_poll_interval=0,
        )

        result = reader.read(
            ReadRequest(
                file_content=b"payload",
                file_name="scan.pdf",
                file_type="pdf",
                parser_engine="weknoracloud",
                parser_engine_overrides={"quality": "high"},
                request_id="request-1",
            ),
            timeout=5,
        )

        self.assertEqual("cloud markdown", result.markdown_content)
        self.assertEqual(b"png", result.image_refs[0].image_data)
        self.assertEqual(
            [{"start": 0, "end": 5, "locator": {"type": "pdf", "page": 1}}],
            result.source_blocks,
        )
        self.assertEqual(1, len(session.posts))
        url, raw_body, headers, request_timeout = session.posts[0]
        self.assertTrue(url.endswith("/reader"))
        self.assertEqual(5, request_timeout)
        payload = json.loads(raw_body)
        self.assertEqual(base64.b64encode(b"payload").decode(), payload["file_content"])
        self.assertEqual("weknoracloud", payload["config"]["parser_engine"])
        self.assertEqual("request-1", payload["request_id"])
        self.assertEqual("app-id", headers["X-APPID"])
        self.assertEqual("api-key", headers["X-API-Key"])
        self.assertEqual(16, len(headers["X-Nonce"]))
        self.assertEqual(32, len(headers["X-Signature"]))
        self.assertEqual(2, len(session.gets))
        self.assertEqual(b"{}", session.gets[0][1])
        self.assertNotEqual(session.gets[0][2]["X-Request-ID"], session.gets[1][2]["X-Request-ID"])

    def test_constructor_and_terminal_statuses_preserve_contract(self):
        with self.assertRaisesRegex(ValueError, "appID is required"):
            WeKnoraCloudSignedDocumentReader("", "key")
        with self.assertRaisesRegex(ValueError, "apiKey is required"):
            WeKnoraCloudSignedDocumentReader("app", "")

        failed = WeKnoraCloudSignedDocumentReader(
            "app", "key", session=_CloudSession([{"status": "failed", "error": "bad"}])
        )
        with self.assertRaisesRegex(DocReaderHTTPError, "task failed: bad"):
            failed.read(ReadRequest(file_name="bad.pdf"), timeout=1)

        cancelled = WeKnoraCloudSignedDocumentReader(
            "app",
            "key",
            session=_CloudSession([{"status": "cancelled"}]),
        )
        with self.assertRaisesRegex(DocReaderHTTPError, "task cancelled$"):
            cancelled.read(ReadRequest(file_name="cancelled.pdf"), timeout=1)

    def test_completed_without_result_and_engine_listing(self):
        reader = WeKnoraCloudSignedDocumentReader(
            "app",
            "key",
            session=_CloudSession([{"status": "completed"}]),
        )
        result = reader.read(ReadRequest(file_name="empty.pdf"), timeout=1)
        self.assertEqual("", result.markdown_content)
        self.assertTrue(reader.is_connected())
        self.assertEqual("weknoracloud", reader.list_engines()[0].name)
        self.assertEqual([], reader.list_engines()[0].file_types[9:])
        reader.reconnect("ignored")
        reader.close()


class DocumentReaderFactoryTest(TestCase):
    def test_defaults_to_disconnected_grpc_reader(self):
        with patch.dict(os.environ, {}, clear=True):
            reader = create_document_reader()
        self.assertIsInstance(reader, GRPCDocumentReader)
        self.assertFalse(reader.is_connected())

    def test_environment_selects_http_reader(self):
        with patch.dict(
            os.environ,
            {"DOCREADER_ADDR": "", "DOCREADER_TRANSPORT": "HTTPS"},
            clear=False,
        ):
            reader = create_document_reader()
        self.assertIsInstance(reader, HTTPDocumentReader)
        self.assertFalse(reader.is_connected())

    def test_bare_http_address_gets_compatibility_prefix(self):
        with patch(
            "docreader.client.factory.HTTPDocumentReader"
        ) as constructor:
            create_document_reader("reader.internal:8080", "http")
        constructor.assert_called_once_with("http://reader.internal:8080")

    def test_bare_https_address_preserves_transport_scheme(self):
        with patch("docreader.client.factory.HTTPDocumentReader") as constructor:
            create_document_reader("reader.internal:8080", "https")
        constructor.assert_called_once_with("https://reader.internal:8080")

    def test_unknown_transport_preserves_go_grpc_fallback(self):
        reader = create_document_reader(addr="", transport="custom")
        self.assertIsInstance(reader, GRPCDocumentReader)


class DocReaderFailureTest(TestCase):
    def test_timeout_classification_hides_transport_details(self):
        error = RuntimeError("docreader call timeout after 30m: private-address")
        failure = classify_docreader_failure(error)
        self.assertEqual(
            DocReaderFailure(DOCREADER_TIMEOUT, failure.message), failure
        )
        self.assertNotIn("private-address", failure.message)

    def test_grpc_unavailable_classification(self):
        error = grpc.RpcError()
        error.code = lambda: grpc.StatusCode.UNAVAILABLE
        failure = classify_docreader_failure(error)
        self.assertEqual(DOCREADER_UNAVAILABLE, failure.code)

    def test_connection_error_classification(self):
        failure = classify_docreader_failure(ConnectionError("connection refused"))
        self.assertEqual(DOCREADER_UNAVAILABLE, failure.code)

    def test_parse_failure_is_the_default(self):
        failure = classify_docreader_failure(ValueError("bad document"))
        self.assertEqual(DOCREADER_PARSE_FAILED, failure.code)
        self.assertIn("Document parsing failed", failure.message)


class DocReaderCallTimeoutTest(TestCase):
    def test_forwards_default_timeout_and_returns_result(self):
        class _Reader:
            def read(self, request, *, timeout=None):
                self.timeout = timeout
                return type("Result", (), {"markdown_content": "ok"})()

        reader = _Reader()
        result = read_with_timeout(reader, ReadRequest(file_name="note.md"), timeout=4)
        self.assertEqual(4, reader.timeout)
        self.assertEqual("ok", result.markdown_content)

    def test_normalizes_timeout_error(self):
        class _Reader:
            def read(self, request, *, timeout=None):
                raise TimeoutError("socket timed out")

        with self.assertRaises(DocReaderCallTimeoutError) as raised:
            read_with_timeout(_Reader(), ReadRequest(file_name="slow.pdf"), timeout=2)
        self.assertEqual(2, raised.exception.timeout)
        self.assertIn("docreader call timeout", str(raised.exception))

    def test_normalizes_grpc_deadline_status(self):
        class _Reader:
            def read(self, request, *, timeout=None):
                error = grpc.RpcError()
                error.code = lambda: grpc.StatusCode.DEADLINE_EXCEEDED
                raise error

        with self.assertRaises(DocReaderCallTimeoutError):
            read_with_timeout(_Reader(), ReadRequest(file_name="slow.pdf"), timeout=3)

    def test_rejects_non_positive_timeout(self):
        with self.assertRaises(ValueError):
            read_with_timeout(object(), ReadRequest(), timeout=0)


class EngineCatalogTest(TestCase):
    def test_remote_metadata_overrides_local_capabilities_only(self):
        merged = merge_engine_catalog(
            [
                {
                    "name": "builtin",
                    "description": "local builtin",
                    "file_types": ["md"],
                    "available": False,
                    "unavailable_reason": "service offline",
                }
            ],
            [
                {
                    "name": "builtin",
                    "description": "remote builtin",
                    "file_types": ["pdf", "md"],
                    "available": True,
                },
                {
                    "name": "remote-only",
                    "description": "remote engine",
                    "file_types": ["pptx"],
                    "available": True,
                },
            ],
        )

        self.assertEqual(["builtin", "remote-only"], [engine.name for engine in merged])
        self.assertEqual("remote builtin", merged[0].description)
        self.assertEqual(["pdf", "md"], merged[0].file_types)
        self.assertFalse(merged[0].available)
        self.assertEqual("service offline", merged[0].unavailable_reason)
        self.assertTrue(merged[1].available)

    def test_empty_remote_fields_keep_local_values(self):
        merged = merge_engine_catalog(
            [{"name": "builtin", "description": "local", "file_types": ["md"]}],
            [{"name": "builtin", "description": "", "file_types": []}],
        )
        self.assertEqual("local", merged[0].description)
        self.assertEqual(["md"], merged[0].file_types)


if __name__ == "__main__":
    main()
