"""Temporary-document resource loading and parser dispatch."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import re
from typing import Any, BinaryIO, Callable, Mapping, Protocol

from rag_agentic.application.audio_transcription import (
    transcribe_temporary_document_audio,
)

logger = logging.getLogger(__name__)
_MAX_FILE_SIZE_ENV = re.compile(r"[+-]?\d+\Z")
_TEXT_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".csv", ".json", ".xml", ".yaml", ".yml", ".log",
}
_AUDIO_EXTENSIONS = {"mp3", "wav", "m4a", "flac", "ogg", "aac"}


class FileService(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...

    def save_bytes(
        self, data: bytes, tenant_id: int, file_name: str, temp: bool = False
    ) -> str: ...

    def delete_file(self, storage_ref: str, *, timeout: float) -> None: ...


class DocumentReader(Protocol):
    def read(self, request: Any, *, timeout: float | None = None) -> Any: ...


class ASRModelService(Protocol):
    def get_asr_model(self, tenant_id: int, model_id: str): ...


class ResolvedImage(Protocol):
    original_ref: str
    serving_url: str
    mime_type: str


class TemporaryImageResolver(Protocol):
    def resolve_and_store(
        self, result: Any, file_service: FileService, tenant_id: int
    ) -> tuple[str, list[ResolvedImage]]: ...


class ResourceCatalog(Protocol):
    def bind(
        self, reference: str, owner_type: str, owner_id: str, relation: str
    ) -> None: ...


@dataclass(frozen=True)
class TemporaryDocumentImage:
    original_ref: str
    url: str
    mime_type: str


@dataclass(frozen=True)
class TemporaryDocumentParseResult:
    content: str
    image_refs: list[Any] | None
    metadata: dict[str, str]
    stored_images: list[TemporaryDocumentImage] | None = None


_RESOURCE_OWNER_TEMPORARY_DOCUMENT = "temporary_document"
_RESOURCE_RELATION_EXTRACTED_IMAGE = "extracted_image"


def max_file_size_bytes() -> int:
    """Mirror MAX_FILE_SIZE_MB parsing and the 50 MiB default in Go."""
    raw = os.getenv("MAX_FILE_SIZE_MB", "")
    if _MAX_FILE_SIZE_ENV.fullmatch(raw):
        try:
            size_mb = int(raw)
        except ValueError:
            size_mb = 0
        if size_mb > 0:
            return size_mb * 1024 * 1024
    return 50 * 1024 * 1024


def _read_options(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (str, bytes, bytearray)):
        try:
            decoded = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return {}
        if isinstance(decoded, Mapping):
            return dict(decoded)
    return {}


def _normalize_file_type(value: str) -> str:
    return value.strip().lower().removeprefix(".")


def _resolve_chat_parser_engine(config: Mapping[str, Any] | None, file_type: str) -> str:
    normalized = _normalize_file_type(file_type)
    rules = config.get("chat_parser_engine_rules", []) if config else []
    if isinstance(rules, list):
        for rule in rules:
            if not isinstance(rule, Mapping):
                continue
            candidates = rule.get("file_types") or []
            if isinstance(candidates, list) and any(
                isinstance(candidate, str)
                and _normalize_file_type(candidate) == normalized
                for candidate in candidates
            ):
                engine = rule.get("engine", "")
                return engine.strip() if isinstance(engine, str) else ""
    if normalized in {"ppt", "pptx", "dps"}:
        return "markitdown"
    return ""


def _default_request_factory(**fields: Any) -> Any:
    try:
        from docreader.client.domain_reader import ReadRequest
    except ImportError as exc:
        raise RuntimeError(
            "DocReader Python client is unavailable; configure a compatible client"
        ) from exc
    return ReadRequest(**fields)


def _audio_file_type(file_type: str) -> bool:
    return _normalize_file_type(file_type) in _AUDIO_EXTENSIONS


def parse_temporary_document(
    file_service: FileService,
    document_reader: DocumentReader,
    model_service: ASRModelService | None,
    *,
    tenant_id: int,
    resource_ref: str,
    file_name: str,
    file_type: str,
    processing_options: Any = None,
    parser_engine_config: Mapping[str, Any] | None = None,
    parser_engine_overrides: Mapping[str, str] | None = None,
    max_file_bytes: int | None = None,
    timeout: float | None = None,
    request_factory: Callable[..., Any] | None = None,
    image_resolver: TemporaryImageResolver | None = None,
    resource_catalog: ResourceCatalog | None = None,
    document_id: str | None = None,
) -> TemporaryDocumentParseResult:
    """Load one temporary file and route it to text, ASR, or DocReader.

    File storage and DocReader are dependencies, so this function can run with
    the concrete adapters selected by the application composition root.
    Image storage and resource binding run after DocReader parsing when their
    application dependencies are provided. VLM enrichment happens later.
    """
    if image_resolver is not None and resource_catalog is not None and not document_id:
        raise ValueError("document_id is required when resource_catalog is configured")

    try:
        source = file_service.get_file(resource_ref)
    except Exception as exc:
        raise RuntimeError(f"open source file: {exc}") from exc

    limit = max_file_size_bytes() if max_file_bytes is None else max_file_bytes
    if limit < 0:
        raise ValueError("max_file_bytes must be non-negative")
    try:
        data = source.read(limit + 1)
    except Exception as exc:
        raise RuntimeError(f"read source file: {exc}") from exc
    finally:
        try:
            source.close()
        except Exception:
            logger.debug("failed to close temporary document source", exc_info=True)
    if not isinstance(data, bytes):
        data = bytes(data)

    options = _read_options(processing_options)
    engine = options.get("parser_engine", "")
    if not isinstance(engine, str):
        engine = ""
    if engine == "" or engine == "auto":
        engine = _resolve_chat_parser_engine(parser_engine_config, file_type)

    if file_type in _TEXT_EXTENSIONS and engine in ("", "auto"):
        return TemporaryDocumentParseResult(
            content=data.decode("utf-8", errors="replace"),
            image_refs=None,
            metadata={"parser": "plain_text"},
        )

    if _audio_file_type(file_type):
        if model_service is None:
            raise RuntimeError("audio transcription model is not configured")
        model_id = options.get("asr_model_id", "")
        if not isinstance(model_id, str):
            model_id = ""
        content, image_refs, metadata = transcribe_temporary_document_audio(
            model_service,
            tenant_id,
            model_id,
            data,
            file_name,
        )
        return TemporaryDocumentParseResult(content, image_refs, metadata)

    engine = engine.strip()
    if engine == "auto":
        engine = ""
    request_builder = request_factory or _default_request_factory
    try:
        request = request_builder(
            file_content=data,
            file_name=file_name,
            file_type=file_type.removeprefix("."),
            parser_engine=engine,
            parser_engine_overrides=dict(parser_engine_overrides or {}),
        )
        result = (
            document_reader.read(request)
            if timeout is None
            else document_reader.read(request, timeout=timeout)
        )
    except Exception as exc:
        raise RuntimeError(f"parse document: {exc}") from exc
    if result.error:
        raise RuntimeError(f"parse document: {result.error}")

    metadata = dict(result.metadata or {})
    if "parser" not in metadata:
        metadata["parser"] = engine or "document_reader"
    content = (result.markdown_content or "").replace("\r\n", "\n").replace("\r", "\n")
    stored_images = None
    if image_resolver is not None:
        try:
            resolved_content, resolved_images = image_resolver.resolve_and_store(
                result, file_service, tenant_id
            )
        except Exception:
            logger.warning("temporary document image resolution failed", exc_info=True)
            stored_images = []
        else:
            content = (resolved_content or "").replace("\r\n", "\n").replace("\r", "\n")
            stored_images = [
                TemporaryDocumentImage(
                    original_ref=image.original_ref,
                    url=image.serving_url,
                    mime_type=image.mime_type,
                )
                for image in resolved_images
            ]
            if resource_catalog is not None:
                for image in stored_images:
                    try:
                        resource_catalog.bind(
                            image.url,
                            _RESOURCE_OWNER_TEMPORARY_DOCUMENT,
                            document_id,
                            _RESOURCE_RELATION_EXTRACTED_IMAGE,
                        )
                    except Exception:
                        logger.debug(
                            "failed to bind temporary document image resource",
                            exc_info=True,
                        )
    return TemporaryDocumentParseResult(
        content=content,
        image_refs=result.image_refs,
        metadata=metadata,
        stored_images=stored_images,
    )
