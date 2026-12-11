from io import BytesIO

import pytest

from rag_agentic.application.image_source_reader import (
    read_image_bytes,
    resolve_image_file_service,
)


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


class TenantRepository:
    def __init__(self, tenant=None, error=None):
        self.tenant = tenant
        self.error = error
        self.tenant_ids = []

    def get_tenant_by_id(self, tenant_id):
        self.tenant_ids.append(tenant_id)
        if self.error:
            raise self.error
        return self.tenant


class StorageResolver:
    def __init__(self, file_service=None, error=None):
        self.file_service = file_service
        self.error = error
        self.calls = []

    def resolve_file_service(self, tenant, backend_id, provider, local_base_dir):
        self.calls.append((tenant, backend_id, provider, local_base_dir))
        if self.error:
            raise self.error
        return self.file_service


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


def test_storage_backend_url_resolves_its_explicit_backend_before_kb_defaults():
    tenant, selected = {"id": 7}, FileService()
    tenant_repo = TenantRepository(tenant)
    resolver = StorageResolver(selected)

    result = resolve_image_file_service(
        "storage://backend-4/minio://bucket/key.png",
        tenant_id=7,
        tenant_repository=tenant_repo,
        storage_resolver=resolver,
        default_file_service=FileService(b"fallback"),
        knowledge_base_loader=lambda: pytest.fail("explicit provider makes KB lookup unnecessary"),
        local_base_dir="  C:/storage  ",
    )

    assert result is selected
    assert tenant_repo.tenant_ids == [7]
    assert resolver.calls == [(tenant, "backend-4", "minio", "C:/storage")]


def test_image_reader_uses_the_selected_storage_service_for_provider_urls():
    selected = FileService(b"backend object")
    resolver = StorageResolver(selected)

    result = read_image_bytes(
        {"image_url": "local://tenant/images/image.png"},
        file_service=None,
        tenant_id=7,
        tenant_repository=TenantRepository({"id": 7}),
        storage_resolver=resolver,
        default_file_service=FileService(b"fallback"),
    )

    assert result == b"backend object"
    assert selected.references == ["local://tenant/images/image.png"]


def test_resource_catalog_binding_overrides_kb_storage_and_resolution_errors_fall_back():
    tenant, selected = {"id": 7}, FileService()

    class ResourceCatalog:
        def resolve(self, reference):
            assert reference == "resource://Abcdefghijklmnopqrstuv"
            return {"storage_backend_id": "resource-backend", "provider": " COS "}

    resolver = StorageResolver(selected)

    def knowledge_base_loader():
        pytest.fail("resource binding already has provider")

    result = resolve_image_file_service(
        "resource://Abcdefghijklmnopqrstuv",
        tenant_id=7,
        tenant_repository=TenantRepository(tenant),
        storage_resolver=resolver,
        default_file_service=FileService(b"fallback"),
        resource_catalog=ResourceCatalog(),
        knowledge_base_loader=knowledge_base_loader,
    )
    assert result is selected
    assert resolver.calls == [(tenant, "resource-backend", "cos", "")]

    resolver = StorageResolver(error=OSError("backend unavailable"))
    fallback = FileService()
    assert resolve_image_file_service(
        "local://tenant/file.png",
        tenant_id=7,
        tenant_repository=TenantRepository(tenant),
        storage_resolver=resolver,
        default_file_service=fallback,
    ) is fallback


def test_kb_defaults_are_used_only_when_url_does_not_name_a_provider():
    tenant = {"id": 7}
    resolver = StorageResolver(FileService())
    kb = {
        "storage_backend_id": "kb-backend",
        "storage_provider_config": {"provider": " COS "},
    }
    resolve_image_file_service(
        "resource://Abcdefghijklmnopqrstuv",
        tenant_id=7,
        tenant_repository=TenantRepository(tenant),
        storage_resolver=resolver,
        default_file_service=FileService(),
        knowledge_base_loader=lambda: kb,
    )
    assert resolver.calls == [(tenant, "kb-backend", "cos", "")]


def test_missing_tenant_or_resolver_uses_default_file_service():
    fallback = FileService()
    assert resolve_image_file_service(
        "local://tenant/file.png",
        tenant_id=7,
        tenant_repository=TenantRepository(),
        storage_resolver=StorageResolver(FileService()),
        default_file_service=fallback,
    ) is fallback

    assert resolve_image_file_service(
        "local://tenant/file.png",
        tenant_id=7,
        tenant_repository=TenantRepository({"id": 7}),
        storage_resolver=None,
        default_file_service=fallback,
    ) is fallback
