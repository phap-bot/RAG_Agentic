"""Read image bytes from provider storage, legacy local files, or HTTP(S)."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import os
from pathlib import Path
from threading import Event
from typing import Any, Protocol

from rag_agentic.application.temporary_document_parse import (
    FileService,
    max_file_size_bytes,
)
from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient

_DEFAULT_HTTP_TIMEOUT_SECONDS = 60
_DEFAULT_HTTP_CLIENT = SSRFHTTPClient(
    HTTPClientConfig(timeout=_DEFAULT_HTTP_TIMEOUT_SECONDS, max_redirects=10)
)
_PROVIDER_SCHEMES = {"local", "minio", "cos", "tos", "s3", "oss", "ks3", "obs", "dummy"}
_RESOURCE_HANDLE_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)
logger = logging.getLogger(__name__)


class ImageHTTPResponse(Protocol):
    status: int
    headers: Mapping[str, Any]

    def read(self, size: int = -1) -> bytes: ...

    def close(self) -> None: ...


class ImageHTTPClient(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> ImageHTTPResponse: ...


class TenantRepository(Protocol):
    def get_tenant_by_id(self, tenant_id: int) -> Any: ...


class ResourceCatalog(Protocol):
    def resolve(self, reference: str) -> Any: ...


class StorageBackendResolver(Protocol):
    def resolve_file_service(
        self, tenant: Any, backend_id: str, provider: str, local_base_dir: str
    ) -> FileService: ...


def resolve_image_file_service(
    image_url: str,
    *,
    tenant_id: int,
    tenant_repository: TenantRepository | None,
    storage_resolver: StorageBackendResolver | None,
    default_file_service: FileService | None,
    resource_catalog: ResourceCatalog | None = None,
    knowledge_base_loader: Any | None = None,
    local_base_dir: str | None = None,
) -> FileService | None:
    """Select the storage adapter holding an image, with Go's fallback order.

    Tenant lookup failure, resource lookup failure, or backend resolution
    failure falls back to the process-wide FileService. A resource's recorded
    backend wins over the current knowledge-base storage settings.
    """
    if tenant_repository is None:
        return default_file_service
    try:
        tenant = tenant_repository.get_tenant_by_id(tenant_id)
    except Exception:
        logger.warning("tenant lookup failed while resolving image storage", exc_info=True)
        return default_file_service
    if tenant is None:
        logger.warning("tenant %s missing while resolving image storage", tenant_id)
        return default_file_service

    backend_id, provider_path, wrapped = _storage_backend_parts(image_url)
    provider = _provider_scheme(provider_path if wrapped else image_url)
    if _is_resource_reference(image_url) and resource_catalog is not None:
        try:
            resource = resource_catalog.resolve(image_url)
        except Exception:
            logger.warning("resource lookup failed while resolving image storage", exc_info=True)
        else:
            if resource is not None:
                backend_id = _resource_value(resource, "storage_backend_id") or ""
                provider = _normalized_provider(_resource_value(resource, "provider"))

    if not provider and knowledge_base_loader is not None:
        try:
            knowledge_base = knowledge_base_loader()
        except Exception:
            logger.warning("knowledge-base lookup failed while resolving image storage", exc_info=True)
            knowledge_base = None
        if knowledge_base is not None:
            kb_provider, kb_backend_id = _knowledge_base_storage(knowledge_base)
            provider = kb_provider
            if not backend_id:
                backend_id = kb_backend_id

    if storage_resolver is None:
        return default_file_service
    base_dir = os.getenv("LOCAL_STORAGE_BASE_DIR", "").strip() if local_base_dir is None else local_base_dir.strip()
    try:
        return storage_resolver.resolve_file_service(tenant, backend_id, provider, base_dir)
    except Exception:
        logger.warning("storage backend resolution failed; using default file service", exc_info=True)
        return default_file_service


def read_image_bytes(
    payload: Mapping[str, Any],
    *,
    file_service: FileService | None,
    http_client: ImageHTTPClient | None = None,
    max_file_bytes: int | None = None,
    cancellation_event: Event | None = None,
    tenant_id: int | None = None,
    tenant_repository: TenantRepository | None = None,
    storage_resolver: StorageBackendResolver | None = None,
    default_file_service: FileService | None = None,
    resource_catalog: ResourceCatalog | None = None,
    knowledge_base_loader: Any | None = None,
    local_base_dir: str | None = None,
) -> bytes:
    """Mirror Go's readImageBytes routing and bounded SSRF-safe HTTP fetch.

    A recognized ``resource://`` or provider URL is always read through the
    storage adapter. Storage errors never fall through to HTTP. The deprecated
    local path is attempted only for non-stored URLs, then HTTP(S) is fetched
    through the repository's SSRF-aware transport with redirect checks.
    """
    image_url = _string_field(payload.get("image_url"))
    local_path = _string_field(payload.get("image_local_path"))
    if _is_stored_image_url(image_url):
        selected_file_service = file_service
        if selected_file_service is None and tenant_id is not None:
            selected_file_service = resolve_image_file_service(
                image_url,
                tenant_id=tenant_id,
                tenant_repository=tenant_repository,
                storage_resolver=storage_resolver,
                default_file_service=default_file_service,
                resource_catalog=resource_catalog,
                knowledge_base_loader=knowledge_base_loader,
                local_base_dir=local_base_dir,
            )
        if selected_file_service is None:
            raise RuntimeError(f"no file service available for {image_url}")
        try:
            source = selected_file_service.get_file(image_url)
        except Exception as error:
            raise RuntimeError(f"file service get {image_url}: {error}") from error
        try:
            try:
                data = source.read()
            except Exception as error:
                raise RuntimeError(f"read {image_url}: {error}") from error
            return data if isinstance(data, bytes) else bytes(data)
        finally:
            try:
                source.close()
            except Exception:
                pass

    if local_path:
        try:
            return Path(local_path).read_bytes()
        except OSError:
            pass

    limit = max_file_size_bytes() if max_file_bytes is None else max_file_bytes
    if limit < 0:
        raise ValueError("max_file_bytes must be non-negative")
    client = http_client or _DEFAULT_HTTP_CLIENT
    try:
        response = client.request(
            "GET",
            image_url,
            timeout=_DEFAULT_HTTP_TIMEOUT_SECONDS,
            cancellation_event=cancellation_event,
        )
    except Exception as error:
        raise RuntimeError(f"download {image_url}: {error}") from error

    try:
        if response.status != 200:
            raise RuntimeError(f"download {image_url}: HTTP {response.status}")
        content_length = _content_length(response.headers)
        if content_length is not None and content_length > limit:
            raise RuntimeError(
                f"download {image_url}: size exceeds limit of {limit} bytes (MAX_FILE_SIZE_MB)"
            )
        return _read_limited_body(response, limit, image_url)
    finally:
        try:
            response.close()
        except Exception:
            pass


def _is_stored_image_url(image_url: str) -> bool:
    if _is_resource_reference(image_url):
        return True
    return _provider_scheme(image_url) in _PROVIDER_SCHEMES


def _is_resource_reference(image_url: str) -> bool:
    reference = image_url.strip()
    if not reference.startswith("resource://"):
        return False
    handle = reference[len("resource://") :]
    return len(handle) == 22 and all(char in _RESOURCE_HANDLE_CHARS for char in handle)


def _provider_scheme(image_url: str) -> str:
    candidate = _storage_backend_parts(image_url)[1]
    scheme, separator, _ = candidate.partition("://")
    return scheme if separator and scheme in _PROVIDER_SCHEMES else ""


def _storage_backend_parts(image_url: str) -> tuple[str, str, bool]:
    if not image_url.startswith("storage://"):
        return "", image_url, False
    backend_id, separator, provider_path = image_url[len("storage://") :].partition("/")
    if not separator or not backend_id.strip() or not provider_path:
        return "", image_url, False
    return backend_id, provider_path, True


def _resource_value(resource: Any, key: str) -> Any:
    if isinstance(resource, Mapping):
        return resource.get(key)
    return getattr(resource, key, None)


def _normalized_provider(value: Any) -> str:
    provider = value.strip().lower() if isinstance(value, str) else ""
    return "" if provider == "__pending_env__" else provider


def _knowledge_base_storage(knowledge_base: Any) -> tuple[str, str]:
    getter = getattr(knowledge_base, "get_storage_provider", None)
    if callable(getter):
        provider = _normalized_provider(getter())
    else:
        provider_config = _resource_value(knowledge_base, "storage_provider_config")
        provider = _normalized_provider(_resource_value(provider_config, "provider"))
        if not provider:
            legacy_config = _resource_value(knowledge_base, "storage_config")
            provider = _normalized_provider(_resource_value(legacy_config, "provider"))
    backend_id = _resource_value(knowledge_base, "storage_backend_id") or ""
    return provider, backend_id if isinstance(backend_id, str) else ""


def _content_length(headers: Mapping[str, Any]) -> int | None:
    value = next(
        (value for key, value in headers.items() if str(key).lower() == "content-length"),
        None,
    )
    try:
        length = int(value)
    except (TypeError, ValueError):
        return None
    return length if length >= 0 else None


def _read_limited_body(response: ImageHTTPResponse, limit: int, image_url: str) -> bytes:
    body = bytearray()
    while len(body) <= limit:
        size = min(64 * 1024, limit + 1 - len(body))
        try:
            chunk = response.read(size)
        except Exception as error:
            raise RuntimeError(f"download {image_url}: read body: {error}") from error
        if not chunk:
            return bytes(body)
        body.extend(chunk)
        if len(body) > limit:
            raise RuntimeError(
                f"download {image_url}: size exceeds limit of {limit} bytes (MAX_FILE_SIZE_MB)"
            )
    return bytes(body)


def _string_field(value: Any) -> str:
    return value if isinstance(value, str) else ""
