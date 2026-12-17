"""Parse a permanent knowledge document through the DocReader boundary.

This is the Python application counterpart of the read phase in Go
``knowledgeService.convert``. Knowledge state transitions, retry accounting,
and stage events remain owned by the worker use case.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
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
from rag_agentic.models.document_reader import DocumentReadRequest
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.models.http_transport import SSRFHTTPClient
from rag_agentic.models.parser_engine import (
    ChunkingConfig,
    apply_parser_rule_overrides,
    merge_parser_engine_overrides,
    validate_parser_engine_override_urls,
)
from rag_agentic.models.security import validate_url_for_ssrf


class KnowledgeFileStore(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...

    def save_bytes(
        self, data: bytes, tenant_id: int, file_name: str, temp: bool = False
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class PreparedKnowledgeSource:
    """Materialized source handed to the next document-processing stage."""

    kind: str
    payload: DocumentProcessPayload
    parse_result: Any = None
    passage_chunks: tuple[PassageChunk, ...] = ()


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
) -> PreparedKnowledgeSource:
    """Select, materialize, and parse one source from a Go process payload.

    Remote file bytes are stored as temporary tenant-owned resources before
    DocReader access. The returned payload carries the resolved file metadata
    and storage reference for downstream state persistence by the worker.
    ``file_url`` deliberately takes precedence over URL and passage fields.
    """
    kind = select_document_source(payload)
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
    return PreparedKnowledgeSource(
        kind=kind, payload=effective_payload, parse_result=parsed
    )


__all__ = [
    "KnowledgeFileStore",
    "PreparedKnowledgeSource",
    "parse_knowledge_document",
    "prepare_knowledge_process_source",
]
