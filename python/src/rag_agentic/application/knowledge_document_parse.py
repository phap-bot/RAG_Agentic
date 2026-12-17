"""Parse a permanent knowledge document through the DocReader boundary.

This is the Python application counterpart of the read phase in Go
``knowledgeService.convert``. Knowledge state transitions, retry accounting,
and stage events remain owned by the worker use case.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, BinaryIO, Protocol

from rag_agentic.application.document_reader_call import (
    DocumentReader,
    call_document_reader,
)
from rag_agentic.models.document_reader import DocumentReadRequest
from rag_agentic.models.parser_engine import (
    ChunkingConfig,
    apply_parser_rule_overrides,
    merge_parser_engine_overrides,
    validate_parser_engine_override_urls,
)
from rag_agentic.models.security import validate_url_for_ssrf


class KnowledgeFileStore(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...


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


__all__ = ["KnowledgeFileStore", "parse_knowledge_document"]
