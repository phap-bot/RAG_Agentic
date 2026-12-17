"""Temporary-document resource loading and parser dispatch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from html import unescape
import json
import logging
import os
import re
from threading import Event
import unicodedata
from typing import Any, BinaryIO, Callable, Mapping, Protocol

from markdownify import markdownify

from rag_agentic.application.document_reader_call import (
    DocumentReader,
    call_document_reader,
)
from rag_agentic.models.parser_engine import (
    default_parser_engine,
    normalize_parser_file_type as _normalize_file_type,
    resolve_chat_parser_engine,
    validate_parser_engine_override_urls,
)
from rag_agentic.application.audio_transcription import (
    transcribe_temporary_document_audio,
)
from rag_agentic.chunking import (
    STRATEGY_AUTO,
    approx_token_count,
    default_config,
    detect_language,
    normalize_line_endings,
    split,
)

logger = logging.getLogger(__name__)
_MAX_FILE_SIZE_ENV = re.compile(r"[+-]?\d+\Z")
_TEXT_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".csv", ".json", ".xml", ".yaml", ".yml", ".log",
}
_AUDIO_EXTENSIONS = {"mp3", "wav", "m4a", "flac", "ogg", "aac"}
_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"}
_IMAGE_MARKDOWN = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]+>")
_FENCED_HTML = re.compile(r"(?s)(?:```|~~~)[^\n]*\n.*?(?:```|~~~)")
_HTML_SPAN_ATTR = re.compile(
    r"(?i)\b(?:row|col)span\s*=\s*[\"']?(?:[2-9]|\d{2,})"
)
_HTML_LAYOUT_ATTR = re.compile(
    r"(?i)\s+(?:style|class|align|valign|width|height|bgcolor)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)"
)
_CODE_FENCE = re.compile(r"(?s)^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$")
_HTML_DOCUMENT = re.compile(r"(?i)^\s*(<!DOCTYPE|<html|<body|<div|<p[\s>]|<table|<h[1-6][\s>])")
_MULTIPLE_NEWLINES = re.compile(r"\n{3,}")
_EMPTY_OCR_REPLIES = {
    "无文字内容", "无法识别", "no text", "no text content", "no content", "empty",
    "图片中没有文字", "图片中没有可识别的文字",
}
_OCR_PROMPT = (
    "You are an OCR assistant. Transcribe only text that is visibly present in the image, "
    "preserving its original language.\n"
    "The image may be a screenshot, photograph, diagram, or document. For scattered labels, "
    "buttons, scores, and other UI text, output plain text in reading order, one item per line. "
    "Do not force this content into a table.\n"
    "Use Markdown tables only when the image contains a real table with readable cells. Never "
    "output empty table cells, invented layout, repeated filler, or descriptions of the image.\n"
    "Preserve readable numbers and symbols. Do not guess unreadable text. Stop after all visible "
    "text has been transcribed; repeat text only when it visibly appears more than once.\n"
    "Output only the extracted text, without explanations, HTML tags, or code fences. If no text "
    "is recognizable, reply only: No text content."
)
_SCANNED_PDF_OCR_PROMPT = (
    "<system_prompt>\n"
    "You are an OCR and document layout extraction assistant. The input image is a page from a scanned PDF document.\n"
    "Your task is to carefully extract all text and layout structure from the image, and output the result in pure Markdown format.\n"
    "</system_prompt>\n\n<instructions>\n"
    "1. Ignore headers, footers, and page numbers.\n"
    "2. Preserve the original document's paragraph and hierarchical structure as much as possible.\n"
    "3. If there are tables, use Markdown table syntax to represent them.\n"
    "4. If there are mathematical formulas, use LaTeX format wrapped in $ or $$.\n"
    "5. Output ONLY the extracted text content. Do NOT include any HTML tags, reasoning, or unrelated comments.\n"
    "6. If there is absolutely no recognizable text content in the image, reply ONLY with: No text content.\n"
    "</instructions>"
)
_DEFAULT_OCR_MAX_PAGES = 8
_LOW_TEXT_RUNES = 200
_OCR_SUFFICIENT_RUNES = 32


class FileService(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...

    def save_bytes(
        self, data: bytes, tenant_id: int, file_name: str, temp: bool = False
    ) -> str: ...

    def delete_file(self, storage_ref: str, *, timeout: float) -> None: ...


class ASRModelService(Protocol):
    def get_asr_model(self, tenant_id: int, model_id: str): ...


class VLMModel(Protocol):
    def predict(
        self, image_bytes: list[bytes], prompt: str, *, cancellation_event: Event | None = None
    ) -> str: ...


class VLMModelService(Protocol):
    def get_vlm_model(self, tenant_id: int, model_id: str) -> VLMModel: ...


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
class TemporaryDocumentChunk:
    seq: int
    content: str
    context_header: str
    start: int
    end: int
    token_count: int


@dataclass(frozen=True)
class TemporaryDocumentParseResult:
    content: str
    image_refs: list[Any] | None
    metadata: dict[str, str]
    stored_images: list[TemporaryDocumentImage] | None = None
    chunks: list[TemporaryDocumentChunk] = field(default_factory=list)
    token_count: int = 0


def _with_preview_chunks(result: TemporaryDocumentParseResult) -> TemporaryDocumentParseResult:
    """Normalize parsed Markdown and attach the same chunks shown by Go preview."""
    content = normalize_line_endings(result.content)
    content = _normalize_inline_html_tables(content)
    language = detect_language(content)
    config = replace(
        default_config(),
        strategy=STRATEGY_AUTO,
        chunk_size=1600,
        chunk_overlap=160,
    )
    chunks: list[TemporaryDocumentChunk] = []
    for chunk in split(content, config):
        chunks.append(
            TemporaryDocumentChunk(
                seq=chunk.seq,
                content=chunk.content,
                context_header=chunk.context_header,
                start=chunk.start,
                end=chunk.end,
                token_count=approx_token_count(chunk.embedding_content(), language),
            )
        )
    return replace(
        result,
        content=content,
        chunks=chunks,
        token_count=approx_token_count(content, language),
    )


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


def _resolve_chat_parser_engine(config: Mapping[str, Any] | None, file_type: str) -> str:
    rules = config.get("chat_parser_engine_rules", []) if config else []
    if isinstance(rules, list):
        return resolve_chat_parser_engine(rules, file_type)
    return default_parser_engine(file_type)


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
    docreader_call_timeout: float | None = None,
    request_factory: Callable[..., Any] | None = None,
    image_resolver: TemporaryImageResolver | None = None,
    resource_catalog: ResourceCatalog | None = None,
    document_id: str | None = None,
    vlm_model_service: VLMModelService | None = None,
    language: str = "English",
    cancellation_event: Event | None = None,
) -> TemporaryDocumentParseResult:
    """Load one temporary file and route it to text, ASR, or DocReader.

    File storage and DocReader are dependencies, so this function can run with
    the concrete adapters selected by the application composition root.
    Image storage and resource binding run after DocReader parsing when their
    application dependencies are provided. VLM fallback consumes original
    inline image bytes before resolution rewrites their markdown URLs.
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
        return _with_preview_chunks(
            TemporaryDocumentParseResult(
                content=data.decode("utf-8", errors="replace"),
                image_refs=None,
                metadata={"parser": "plain_text"},
            )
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
        return _with_preview_chunks(
            TemporaryDocumentParseResult(content, image_refs, metadata)
        )

    engine = engine.strip()
    if engine == "auto":
        engine = ""
    validate_parser_engine_override_urls(parser_engine_overrides)
    request_builder = request_factory or _default_request_factory
    try:
        request = request_builder(
            file_content=data,
            file_name=file_name,
            file_type=file_type.removeprefix("."),
            parser_engine=engine,
            parser_engine_overrides=dict(parser_engine_overrides or {}),
        )
        result = call_document_reader(
            document_reader,
            request,
            timeout=timeout,
            configured_timeout=docreader_call_timeout,
        )
    except Exception as exc:
        raise RuntimeError(f"parse document: {exc}") from exc
    if result.error:
        raise RuntimeError(f"parse document: {result.error}")

    metadata = dict(result.metadata or {})
    if "parser" not in metadata:
        metadata["parser"] = engine or "document_reader"
    content = (result.markdown_content or "").replace("\r\n", "\n").replace("\r", "\n")
    page_limit = _positive_env_int(
        "WEKNORA_CHAT_ATTACHMENT_OCR_MAX_PAGES", _DEFAULT_OCR_MAX_PAGES
    )
    option_page_limit = options.get("ocr_max_pages", 0)
    if (
        isinstance(option_page_limit, int)
        and not isinstance(option_page_limit, bool)
        and option_page_limit > 0
    ):
        page_limit = option_page_limit
    page_images = _collect_image_bytes(result.image_refs, page_limit)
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
    if vlm_model_service is not None:
        enriched = _apply_image_understanding(
            vlm_model_service,
            tenant_id,
            _normalize_file_type(file_type),
            options,
            data,
            page_images,
            content,
            language,
            cancellation_event,
        )
        if enriched:
            content = enriched
            metadata["image_understanding"] = "vlm"
    return _with_preview_chunks(
        TemporaryDocumentParseResult(
            content=content,
            image_refs=result.image_refs,
            metadata=metadata,
            stored_images=stored_images,
        )
    )


def _positive_env_int(name: str, fallback: int) -> int:
    try:
        value = int(os.getenv(name, "").strip())
    except ValueError:
        return fallback
    return value if value > 0 else fallback


def _collect_image_bytes(image_refs: Any, limit: int) -> list[bytes]:
    if limit <= 0:
        return []
    images = []
    for ref in image_refs or []:
        image_data = getattr(ref, "image_data", b"")
        if image_data:
            images.append(bytes(image_data))
            if len(images) >= limit:
                break
    return images


def _approx_text_runes(content: str) -> int:
    return len(_IMAGE_MARKDOWN.sub("", content).strip())


def _apply_image_understanding(
    service: VLMModelService,
    tenant_id: int,
    extension: str,
    options: Mapping[str, Any],
    file_data: bytes,
    page_images: list[bytes],
    content: str,
    language: str,
    cancellation_event: Event | None,
) -> str:
    model_id = options.get("vlm_model_id", "")
    if not isinstance(model_id, str) or not model_id:
        return ""
    low_text = _approx_text_runes(content) < _LOW_TEXT_RUNES
    is_image = extension.lower().removeprefix(".") in _IMAGE_EXTENSIONS
    if is_image:
        if not low_text or not file_data:
            return ""
        images, scanned, caption_fallback = [file_data], False, True
    elif options.get("image_understanding") is True and low_text and page_images:
        images, scanned, caption_fallback = page_images, True, False
    else:
        return ""
    try:
        model = service.get_vlm_model(tenant_id, model_id)
    except Exception:
        logger.warning("temporary document VLM model load failed", exc_info=True)
        return ""

    ocr_prompt = _SCANNED_PDF_OCR_PROMPT if scanned else _OCR_PROMPT
    ocr_results = [""] * len(images)
    concurrency = _positive_env_int("WEKNORA_CHAT_ATTACHMENT_OCR_CONCURRENCY", 8)

    def run_ocr(index: int, image: bytes) -> tuple[int, str]:
        try:
            raw = _predict_vlm(model, [image], ocr_prompt, cancellation_event)
        except Exception:
            logger.warning("temporary document VLM OCR failed on image %d", index, exc_info=True)
            return index, ""
        try:
            return index, _validate_ocr_text(raw)
        except ValueError:
            logger.warning("temporary document VLM OCR rejected on image %d", index, exc_info=True)
            return index, ""

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(run_ocr, i, image)
            for i, image in enumerate(images)
            if image
        ]
        for future in as_completed(futures):
            index, text = future.result()
            ocr_results[index] = text

    parts = [text for text in ocr_results if text]
    ocr_runes = sum(map(len, parts))
    if caption_fallback and images and images[0] and ocr_runes < _OCR_SUFFICIENT_RUNES:
        caption_prompt = (
            "Provide a brief and concise description of the main content of the image in "
            f"{language.strip() or 'English'}."
        )
        try:
            caption = _predict_vlm(
                model, [images[0]], caption_prompt, cancellation_event
            ).strip()
        except Exception:
            logger.warning("temporary document VLM caption failed", exc_info=True)
        else:
            if caption:
                parts.insert(0, caption)
    extracted = "\n\n".join(parts).strip()
    if not extracted:
        return ""
    return extracted if not content.strip() else f"{content}\n\n{extracted}"


def _predict_vlm(
    model: VLMModel,
    images: list[bytes],
    prompt: str,
    cancellation_event: Event | None,
) -> str:
    if cancellation_event is None:
        return model.predict(images, prompt)
    return model.predict(images, prompt, cancellation_event=cancellation_event)


def _validate_ocr_text(raw: str) -> str:
    text = _normalize_ocr_text(raw)
    if _is_known_empty_reply(text):
        return ""
    if not text:
        raise ValueError("invalid OCR output: empty_content")
    if not any(
        char.isalpha() or char.isnumeric()
        or (unicodedata.category(char).startswith("S") and char not in "|~`")
        for char in text
    ):
        raise ValueError("invalid OCR output: no_readable_content")
    if _has_ocr_repetition(text):
        raise ValueError("invalid OCR output: repetitive_content")
    return text


def _normalize_ocr_text(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    match = _CODE_FENCE.fullmatch(text)
    if match:
        text = match.group(1).strip()
    plain = _HTML_TAG.sub("", text).strip()
    if _HTML_TAG.search(text):
        if _is_known_empty_reply(plain):
            return plain
        if len(plain) < 10:
            return ""
    text = _normalize_inline_html_tables(text)
    if _looks_like_html(text):
        converted = markdownify(text, heading_style="ATX", bullets="-").strip()
        text = converted or text
    return _MULTIPLE_NEWLINES.sub("\n\n", text).strip()


def _normalize_inline_html_tables(text: str) -> str:
    table_pattern = re.compile(r"(?is)<table\b[^>]*>(.*?)</table>")
    fenced_ranges = [(match.start(), match.end()) for match in _FENCED_HTML.finditer(text)]

    def convert_table(match: re.Match[str]) -> str:
        rows = []
        for row in re.findall(r"(?is)<tr\b[^>]*>(.*?)</tr>", match.group(1)):
            cells = [
                re.sub(r"\s+", " ", _HTML_TAG.sub("", unescape(cell))).strip()
                for cell in re.findall(r"(?is)<t[hd]\b[^>]*>(.*?)</t[hd]>", row)
            ]
            if cells:
                rows.append(cells)
        if not rows:
            return ""
        width = max(map(len, rows))
        rows = [row + [""] * (width - len(row)) for row in rows]
        rendered = ["| " + " | ".join(row) + " |" for row in rows]
        rendered.insert(1, "| " + " | ".join(["---"] * width) + " |")
        return "\n" + "\n".join(rendered) + "\n"

    output = []
    cursor = 0
    for match in table_pattern.finditer(text):
        prefix = text[cursor : match.start()]
        if any(start <= match.start() < end for start, end in fenced_ranges):
            output.extend((prefix, match.group(0)))
            cursor = match.end()
        elif _HTML_SPAN_ATTR.search(match.group(0)):
            fallback = _HTML_LAYOUT_ATTR.sub("", match.group(0))
            fallback = re.sub(r"(?i)<tr\b", "\n<tr", fallback)
            output.extend((prefix.rstrip("\n"), "\n\n", fallback.strip("\n"), "\n\n"))
            cursor = match.end()
        else:
            output.extend(
                (
                    prefix.rstrip("\n"),
                    "\n\n",
                    convert_table(match).strip("\n"),
                    "\n\n",
                )
            )
            cursor = match.end()
            while cursor < len(text) and text[cursor] == "\n":
                cursor += 1
    output.append(text[cursor:])
    return "".join(output)


def _looks_like_html(text: str) -> bool:
    if _HTML_DOCUMENT.match(text):
        return True
    tags = _HTML_TAG.findall(text)
    return bool(tags) and sum(map(len, tags)) / len(text) > 0.3


def _is_known_empty_reply(text: str) -> bool:
    normalized = text.strip().casefold().rstrip(".!?。！？")
    return normalized in {reply.casefold() for reply in _EMPTY_OCR_REPLIES}


def _has_ocr_repetition(text: str) -> bool:
    runes = " ".join(text.split())
    if len(runes) < 512:
        return False
    coverage = [0] * (len(runes) + 1)
    for period in range(1, min(64, len(runes) // 32) + 1):
        matched = 0

        def record(end: int) -> None:
            span = matched + period
            if span >= 512 and span >= period * 32:
                coverage[end - span] += 1
                coverage[end] -= 1

        for i in range(period, len(runes)):
            if runes[i] == runes[i - period]:
                matched += 1
            else:
                record(i)
                matched = 0
        record(len(runes))
    active = repeated = 0
    for i in range(len(runes)):
        active += coverage[i]
        if active > 0:
            repeated += 1
    return repeated * 5 >= len(runes) * 4
