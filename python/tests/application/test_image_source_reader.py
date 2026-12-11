from io import BytesIO

import pytest

from rag_agentic.application.image_source_reader import read_image_bytes


class FileService:
    def __init__(self, data=b"stored", error=None):
        self.data = data
        self.error = error
        self.references = []

    def get_file(self, reference):
        self.references.append(reference)
        if self.error:
            raise self.error
        return BytesIO(self.data)


class HTTPResponse:
    def __init__(self, data=b"remote", status=200, headers=None, chunk_size=None):
        self.data = data
        self.status = status
        self.headers = headers or {}
        self.chunk_size = chunk_size
        self.position = 0
        self.read_sizes = []
        self.closed = False

    def read(self, size=-1):
        self.read_sizes.append(size)
        limit = len(self.data) - self.position if size < 0 else size
        if self.chunk_size is not None:
            limit = min(limit, self.chunk_size)
        start = self.position
        self.position += limit
        return self.data[start : start + limit]

    def close(self):
        self.closed = True


class HTTPClient:
    def __init__(self, response=None, error=None):
        self.response = response or HTTPResponse()
        self.error = error
        self.requests = []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        if self.error:
            raise self.error
        return self.response


def test_provider_and_resource_references_are_read_only_through_file_service():
    file_service = FileService()
    http_client = HTTPClient()

    provider = "storage://backend-id/local://tenant/images/image.png"
    assert read_image_bytes(
        {"image_url": provider}, file_service=file_service, http_client=http_client
    ) == b"stored"
    reference = "resource://Abcdefghijklmnopqrstuv"
    assert read_image_bytes(
        {"image_url": reference}, file_service=file_service, http_client=http_client
    ) == b"stored"

    assert file_service.references == [provider, reference]
    assert not http_client.requests


def test_provider_file_service_errors_do_not_fall_back_to_http():
    failure = OSError("object missing")
    http_client = HTTPClient()

    with pytest.raises(RuntimeError, match="file service get") as caught:
        read_image_bytes(
            {"image_url": "minio://bucket/image.png"},
            file_service=FileService(error=failure),
            http_client=http_client,
        )

    assert caught.value.__cause__ is failure
    assert not http_client.requests


def test_local_path_is_tried_before_safe_http_download():
    response = HTTPResponse(b"remote image")
    client = HTTPClient(response)
    data = read_image_bytes(
        {
            "image_url": "https://images.example/image.png",
            "image_local_path": "missing-image.png",
        },
        file_service=None,
        http_client=client,
        max_file_bytes=64,
    )

    assert data == b"remote image"
    assert client.requests[0][0:2] == ("GET", "https://images.example/image.png")
    assert client.requests[0][2]["timeout"] == 60
    assert response.read_sizes == [65, 53]
    assert response.closed


def test_http_status_and_download_size_are_checked():
    response = HTTPResponse(b"body", status=204)
    with pytest.raises(RuntimeError, match="HTTP 204"):
        read_image_bytes(
            {"image_url": "https://images.example/empty"},
            file_service=None,
            http_client=HTTPClient(response),
        )
    assert response.closed

    too_large = HTTPResponse(b"12345", headers={"Content-Length": "5"})
    with pytest.raises(RuntimeError, match="exceeds limit"):
        read_image_bytes(
            {"image_url": "https://images.example/large"},
            file_service=None,
            http_client=HTTPClient(too_large),
            max_file_bytes=4,
        )
    assert not too_large.read_sizes
    assert too_large.closed


def test_http_body_is_limited_even_without_content_length():
    response = HTTPResponse(b"12345")
    with pytest.raises(RuntimeError, match="exceeds limit"):
        read_image_bytes(
            {"image_url": "https://images.example/chunked"},
            file_service=None,
            http_client=HTTPClient(response),
            max_file_bytes=4,
        )
    assert response.read_sizes == [5]
    assert response.closed


def test_http_reader_collects_short_stream_reads_until_eof():
    response = HTTPResponse(b"remote image", chunk_size=2)
    result = read_image_bytes(
        {"image_url": "https://images.example/short-reads"},
        file_service=None,
        http_client=HTTPClient(response),
        max_file_bytes=64,
    )

    assert result == b"remote image"
    assert len(response.read_sizes) > 1
    assert response.closed


def test_null_json_fields_match_zero_value_strings_in_go_payloads():
    client = HTTPClient()
    result = read_image_bytes(
        {"image_url": None, "image_local_path": None},
        file_service=None,
        http_client=client,
    )

    assert result == b"remote"
    assert client.requests[0][1] == ""
