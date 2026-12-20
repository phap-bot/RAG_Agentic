"""Parse a permanent knowledge document through the DocReader boundary.

This is the Python application counterpart of the read phase in Go
``knowledgeService.convert``. Knowledge state transitions, retry accounting,
and stage events remain owned by the worker use case.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import logging
from typing import Any, BinaryIO, Protocol

from rag_agentic.application.knowledge_process_source import (
    DocumentSourceKind,
    PassageChunk,
    build_passage_chunks,
    download_file_url,
    select_document_source,
    validate_downloaded_file_type,
)
from rag_agentic.application.document_reader_call import (
    DocumentReader,
    call_document_reader,
)
from rag_agentic.application.csv_document_parser import csv_to_markdown
from rag_agentic.application.simple_media_parser import (
    AUDIO_FORMATS,
    IMAGE_FORMATS,
    audio_to_result,
    image_to_result,
)
from rag_agentic.application.knowledge_image_resolver import (
    StoredImage,
    has_unresolved_inline_image_payload,
    sort_images_by_position,
)
from rag_agentic.models.document_reader import DocumentReadRequest, DocumentReadResult
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.application.json_document_parser import json_to_markdown
from rag_agentic.application.simple_text_parser import decode_text_content
from rag_agentic.models.http_transport import SSRFHTTPClient
from rag_agentic.models.parser_engine import (
    ChunkingConfig,
    apply_parser_rule_overrides,
    merge_parser_engine_overrides,
    validate_parser_engine_override_urls,
)
from rag_agentic.models.security import validate_url_for_ssrf

logger = logging.getLogger(__name__)


class KnowledgeFileStore(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...

    def save_bytes(
        self, data: bytes, tenant_id: int, file_name: str, temp: bool = False
    ) -> str: ...


class KnowledgeImageFileService(KnowledgeFileStore, Protocol):
    def delete_file(self, storage_ref: str, *, timeout: float) -> None: ...


class KnowledgeImageResolver(Protocol):
    def resolve_and_store(
        self, result: object, file_service: KnowledgeImageFileService, tenant_id: int
    ) -> tuple[str, list[StoredImage]]: ...


class KnowledgeResourceCatalog(Protocol):
    def resolve(self, reference: str) -> Any: ...

    def bind(self, reference: str, owner_type: str, owner_id: str, relation: str) -> None: ...

    def resolve_remote_images(
        self, markdown: str, file_service: KnowledgeImageFileService, tenant_id: int
    ) -> tuple[str, list[StoredImage]]: ...


@dataclass(frozen=True, slots=True)
class PreparedKnowledgeSource:
    """Materialized source handed to the next document-processing stage."""

    kind: str
    payload: DocumentProcessPayload
    parse_result: Any = None
    passage_chunks: tuple[PassageChunk, ...] = ()
    stored_images: tuple[StoredImage, ...] = ()
    original_markdown: str = ""


def parse_knowledge_document(
    file_store: KnowledgeFileStore,
    document_reader: DocumentReader,
    *,
    resource_ref: str = "",
    file_name: str = "",
    file_type: str = "",
    url: str = "",
    title: str = "",
    request_id: str = "",
    chunking_config: ChunkingConfig,
    tenant_parser_overrides: Mapping[str, str] | None = None,
    document_parser_overrides: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> Any:
    """Read one file or URL and return its sanitized DocReader result.

    File resources are always closed, including when reading or parsing fails.
    URLs and parser endpoints are checked before the outbound request. Parser
    rules use the same file-type resolution as the Go ingestion worker.
    """
    overrides = merge_parser_engine_overrides(
        tenant_parser_overrides, document_parser_overrides
    )
    apply_parser_rule_overrides(overrides, chunking_config, file_type)
    validate_parser_engine_override_urls(overrides)

    is_url = bool(url)
    if is_url:
        validate_url_for_ssrf(url)
        engine_file_type = "url"
    else:
        if not resource_ref:
            raise ValueError("resource_ref is required for file parsing")
        engine_file_type = file_type
    parser_engine = chunking_config.resolve_parser_engine(engine_file_type)

    request = DocumentReadRequest(
        file_name=file_name,
        file_type=file_type,
        url=url,
        title=title,
        parser_engine=parser_engine,
        request_id=request_id,
        parser_engine_overrides=overrides,
    )
    if is_url:
        return call_document_reader(document_reader, request, timeout=timeout)

    source = file_store.get_file(resource_ref)
    try:
        request.file_content = source.read()
    finally:
        source.close()
    normalized_type = engine_file_type.strip().lower().removeprefix(".")
    if parser_engine in ("", "simple"):
        if normalized_type in IMAGE_FORMATS:
            return image_to_result(file_name, request.file_content)
        if normalized_type in AUDIO_FORMATS:
            return audio_to_result(file_name, request.file_content)
        if normalized_type in {"md", "markdown", "txt", "text"}:
            return DocumentReadResult(
                markdown_content=decode_text_content(request.file_content)
            )
        if normalized_type == "json":
            return DocumentReadResult(
                markdown_content=json_to_markdown(request.file_content)
            )
        if normalized_type == "csv":
            return DocumentReadResult(
                markdown_content=csv_to_markdown(request.file_content)
            )
        if parser_engine == "simple":
            raise ValueError(f"unsupported simple format: {normalized_type}")
    return call_document_reader(document_reader, request, timeout=timeout)


def prepare_knowledge_process_source(
    file_store: KnowledgeFileStore,
    document_reader: DocumentReader,
    payload: DocumentProcessPayload,
    *,
    chunking_config: ChunkingConfig,
    title: str = "",
    tenant_parser_overrides: Mapping[str, str] | None = None,
    document_parser_overrides: Mapping[str, str] | None = None,
    timeout: float | None = None,
    http_client: SSRFHTTPClient | None = None,
    image_resolver: KnowledgeImageResolver | None = None,
    image_file_service: KnowledgeImageFileService | None = None,
    resource_catalog: KnowledgeResourceCatalog | None = None,
) -> PreparedKnowledgeSource:
    """Select, materialize, and parse one source from a Go process payload.

    Remote file bytes are stored as temporary tenant-owned resources before
    DocReader access. The returned payload carries the resolved file metadata
    and storage reference for downstream state persistence by the worker.
    ``file_url`` deliberately takes precedence over URL and passage fields.
    Parser images are stored after text parsing, before chunking or indexing,
    when the resolver and image file-service adapters are configured.
    """
    kind = select_document_source(payload)
    if (image_resolver is None) != (image_file_service is None):
        raise ValueError("image_resolver and image_file_service must be configured together")
    if kind == DocumentSourceKind.PASSAGES:
        return PreparedKnowledgeSource(
            kind=kind,
            payload=payload,
            passage_chunks=tuple(build_passage_chunks(payload.passages)),
        )

    effective_payload = payload
    url = ""
    resource_ref = payload.file_path
    if kind == DocumentSourceKind.FILE_URL:
        downloaded = download_file_url(
            payload.file_url,
            file_name=payload.file_name,
            file_type=payload.file_type,
            client=http_client,
        )
        validate_downloaded_file_type(downloaded.file_type)
        resource_ref = file_store.save_bytes(
            downloaded.content,
            payload.tenant_id,
            downloaded.file_name,
            True,
        )
        effective_payload = replace(
            payload,
            file_path=resource_ref,
            file_name=downloaded.file_name,
            file_type=downloaded.file_type,
        )
    elif kind == DocumentSourceKind.URL:
        url = payload.url

    parsed = parse_knowledge_document(
        file_store,
        document_reader,
        resource_ref=resource_ref,
        file_name=effective_payload.file_name,
        file_type=effective_payload.file_type,
        url=url,
        title=title,
        request_id=effective_payload.request_id,
        chunking_config=chunking_config,
        tenant_parser_overrides=tenant_parser_overrides,
        document_parser_overrides=document_parser_overrides,
        timeout=timeout,
    )
    original_markdown = _result_markdown(parsed)
    stored_images: tuple[StoredImage, ...] = ()
    if image_resolver is not None and image_file_service is not None:
        stored_images = tuple(
            resolve_knowledge_document_images(
                parsed,
                image_file_service,
                payload.tenant_id,
                image_resolver,
                resource_catalog=resource_catalog,
                knowledge_id=payload.knowledge_id,
            )
        )
    return PreparedKnowledgeSource(
        kind=kind,
        payload=effective_payload,
        parse_result=parsed,
        stored_images=stored_images,
        original_markdown=original_markdown,
    )


def resolve_knowledge_document_images(
    result: Any,
    file_service: KnowledgeImageFileService,
    tenant_id: int,
    image_resolver: KnowledgeImageResolver,
    *,
    resource_catalog: KnowledgeResourceCatalog | None = None,
    knowledge_id: str = "",
) -> list[StoredImage]:
    """Resolve parser-provided, inline, then remote images before ingestion.

    Inline storage errors propagate because the Markdown may still contain an
    unbound payload. Remote downloads are best-effort, consistent with the Go
    knowledge-processing stage. Successful images are returned in document
    order for resource binding and multimodal fan-out by the worker.
    """
    markdown, images = image_resolver.resolve_and_store(result, file_service, tenant_id)
    if markdown is None:
        markdown = ""
    if not isinstance(markdown, str):
        raise TypeError("image resolver must return Markdown text")
    setattr(result, "markdown_content", markdown)
    if has_unresolved_inline_image_payload(markdown):
        for image in images:
            if image.newly_stored:
                try:
                    file_service.delete_file(image.serving_url, timeout=5.0)
                except Exception:
                    logger.warning(
                        "failed to rollback unbound image %s",
                        image.serving_url,
                        exc_info=True,
                    )
        raise ValueError("unresolved inline image base64 payload remains before chunking")

    try:
        updated_markdown, remote_images = image_resolver.resolve_remote_images(
            markdown, file_service, tenant_id
        )
    except Exception:
        logger.warning("remote knowledge image resolution failed", exc_info=True)
    else:
        if remote_images:
            markdown = updated_markdown or ""
            setattr(result, "markdown_content", markdown)
            images.extend(remote_images)

    ordered_images = sort_images_by_position(markdown, images)
    bind_knowledge_image_resources(
        ordered_images,
        tenant_id=tenant_id,
        knowledge_id=knowledge_id,
        resource_catalog=resource_catalog,
    )
    return ordered_images


def bind_knowledge_image_resources(
    images: list[StoredImage],
    *,
    tenant_id: int,
    knowledge_id: str,
    resource_catalog: KnowledgeResourceCatalog | None,
) -> int:
    """Best-effort claim of same-tenant extracted images for file access."""
    if resource_catalog is None or not knowledge_id:
        return 0
    bound = 0
    for image in images:
        reference = image.serving_url.strip()
        if not reference:
            continue
        try:
            resource = resource_catalog.resolve(reference)
        except Exception:
            logger.warning("failed to resolve extracted image %s", reference, exc_info=True)
            continue
        if resource is None:
            logger.warning("skip binding unknown extracted image %s", reference)
            continue
        resource_tenant_id = _resource_tenant_id(resource)
        if resource_tenant_id != tenant_id:
            logger.warning("skip binding cross-tenant extracted image %s", reference)
            continue
        try:
            resource_catalog.bind(reference, "knowledge", knowledge_id, "extracted_image")
        except Exception:
            logger.warning("failed to bind extracted image %s", reference, exc_info=True)
            continue
        bound += 1
    return bound


def _resource_tenant_id(resource: Any) -> int | None:
    value = resource.get("tenant_id") if isinstance(resource, Mapping) else getattr(
        resource, "tenant_id", None
    )
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _result_markdown(result: Any) -> str:
    value = result.get("markdown_content", "") if isinstance(result, Mapping) else getattr(
        result, "markdown_content", ""
    )
    return value if isinstance(value, str) else ""


__all__ = [
    "KnowledgeImageFileService",
    "KnowledgeImageResolver",
    "KnowledgeResourceCatalog",
    "KnowledgeFileStore",
    "bind_knowledge_image_resources",
    "resolve_knowledge_document_images",
    "PreparedKnowledgeSource",
    "parse_knowledge_document",
    "prepare_knowledge_process_source",
    "resolve_knowledge_document_images",
]
