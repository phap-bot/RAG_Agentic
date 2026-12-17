"""Source selection and materialization for permanent knowledge processing.

Ports the source precedence, passage offsets, and remote file download boundary
from Go ``knowledgeService.ProcessDocument``. State transitions and persistence
remain with the worker use case.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from urllib.parse import unquote, urlsplit

from rag_agentic.application.knowledge_process_validation import (
    SUPPORTED_IMPORT_EXTENSIONS,
)
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.models.http_transport import (
    HTTPClientConfig,
    HTTPError,
    SSRFHTTPClient,
)
from rag_agentic.models.security import validate_url_for_ssrf

_POSITIVE_INTEGER = re.compile(r"[+-]?\d+\Z")
_DEFAULT_MAX_FILE_SIZE_MB = 50
_DEFAULT_MAX_FILE_URL_SIZE_MB = 10


class DocumentSourceKind:
    FILE_URL = "file_url"
    URL = "url"
    PASSAGES = "passages"
    FILE = "file"


@dataclass(frozen=True, slots=True)
class PassageChunk:
    content: str
    seq: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class DownloadedSource:
    content: bytes
    file_name: str
    file_type: str


def select_document_source(payload: DocumentProcessPayload) -> str:
    """Return Go's source precedence: file_url, URL, nonempty passages, file."""
    if payload.file_url:
        return DocumentSourceKind.FILE_URL
    if payload.url:
        return DocumentSourceKind.URL
    if payload.passages:
        return DocumentSourceKind.PASSAGES
    return DocumentSourceKind.FILE


def build_passage_chunks(passages: tuple[str, ...] | list[str] | None) -> list[PassageChunk]:
    """Build direct chunks with Go-compatible Unicode codepoint offsets.

    Empty entries are skipped while sequence numbers retain their original
    indices. Offsets advance only for retained passages, matching ProcessDocument.
    """
    chunks: list[PassageChunk] = []
    offset = 0
    for seq, content in enumerate(passages or ()):
        if not content:
            continue
        end = offset + len(content)
        chunks.append(PassageChunk(content, seq, offset, end))
        offset = end
    return chunks


def max_file_url_size_bytes() -> int:
    """Mirror Go's URL cap, including the MAX_FILE_SIZE_MB upper bound."""
    max_file_mb = _positive_env_mb("MAX_FILE_SIZE_MB", _DEFAULT_MAX_FILE_SIZE_MB)
    max_url_mb = _positive_env_mb("MAX_FILE_URL_SIZE_MB", _DEFAULT_MAX_FILE_URL_SIZE_MB)
    return min(max_url_mb, max_file_mb) * 1024 * 1024


def _positive_env_mb(name: str, default: int) -> int:
    raw = os.getenv(name, "")
    if not _POSITIVE_INTEGER.fullmatch(raw):
        return default
    value = int(raw)
    return value if value > 0 else default


def download_file_url(
    file_url: str,
    *,
    file_name: str = "",
    file_type: str = "",
    client: SSRFHTTPClient | None = None,
) -> DownloadedSource:
    """Safely download a bounded file URL and resolve its name and extension."""
    validate_url_for_ssrf(file_url)
    http_client = client or SSRFHTTPClient(HTTPClientConfig(timeout=60, max_redirects=10))
    try:
        response = http_client.request("GET", file_url, timeout=60)
    except HTTPError as error:
        raise RuntimeError(f"remote server returned status {error.status}") from error
    except Exception as error:
        raise RuntimeError(f"failed to download file from URL: {error}") from error
    try:
        if response.status != 200:
            raise RuntimeError(f"remote server returned status {response.status}")
        limit = max_file_url_size_bytes()
        content_length = _header(response.headers, "Content-Length")
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = -1
            if declared_size > limit:
                raise ValueError(
                    f"file size {declared_size} bytes exceeds URL import limit of {limit} bytes (MAX_FILE_URL_SIZE_MB)"
                )

        if not file_name:
            file_name = _filename_from_content_disposition(
                _header(response.headers, "Content-Disposition")
            )
        if not file_name:
            file_name = _filename_from_url(file_url)
        if not file_type and file_name:
            file_type = _file_type(file_name)

        chunks: list[bytes] = []
        size = 0
        while True:
            block = response.read(min(64 * 1024, limit + 1 - size))
            if not block:
                break
            size += len(block)
            if size > limit:
                raise ValueError(
                    f"file size exceeds URL import limit of {limit} bytes (MAX_FILE_URL_SIZE_MB)"
                )
            chunks.append(block)
        return DownloadedSource(b"".join(chunks), file_name, file_type)
    finally:
        response.close()


def validate_downloaded_file_type(file_type: str) -> None:
    """Reject extensions Go would reject after resolving a remote filename."""
    normalized = file_type.removeprefix(".").lower()
    if normalized and normalized not in SUPPORTED_IMPORT_EXTENSIONS:
        raise ValueError(f"unsupported file type: {file_type}")


def _header(headers, name: str) -> str:
    folded = name.casefold()
    return next((str(value) for key, value in headers.items() if str(key).casefold() == folded), "")


def _filename_from_url(raw_url: str) -> str:
    try:
        decoded_path = unquote(urlsplit(raw_url).path)
        basename = decoded_path.rsplit("/", 1)[-1]
    except ValueError:
        return ""
    return unquote(basename) if basename not in ("", ".", "/") else ""


def _filename_from_content_disposition(header: str) -> str:
    for part in header.split(";"):
        key, separator, value = part.strip().partition("=")
        if separator and key.casefold() == "filename":
            return value.strip().strip("\"'")
    return ""


def _file_type(file_name: str) -> str:
    return file_name.rsplit(".", 1)[-1] if "." in file_name else "unknown"


__all__ = [
    "DocumentSourceKind",
    "DownloadedSource",
    "PassageChunk",
    "build_passage_chunks",
    "download_file_url",
    "max_file_url_size_bytes",
    "select_document_source",
    "validate_downloaded_file_type",
]
