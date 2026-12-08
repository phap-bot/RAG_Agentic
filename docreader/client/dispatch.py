"""Per-request reader dispatch matching the Go ``NewReader`` contract."""

from __future__ import annotations

import base64
import os
from typing import Optional

from docreader.parser.image_parser import detect_image_mime
from docreader.parser.parser import Parser
from docreader.parser.registry import (
    MINERU_CLOUD_ENGINE,
    MINERU_ENGINE,
    PADDLEOCR_VL_ENGINE,
    SIMPLE_ENGINE,
    WEKNORA_CLOUD_ENGINE,
    registry,
)

from .domain_reader import (
    DocReader,
    DocReaderUnavailableError,
    ImageRef,
    ReadRequest,
    ReadResult,
)


def _request_file_type(request: ReadRequest) -> str:
    """Resolve a request extension using Go's file-type fallback rule."""

    file_type = request.file_type
    if not file_type:
        file_type = os.path.splitext(request.file_name)[1]
    return file_type.lower().lstrip(".")


def _is_simple_format(file_type: str) -> bool:
    """Return whether the native simple engine can parse ``file_type``."""

    try:
        registry.get_parser_class(SIMPLE_ENGINE, file_type)
    except ValueError:
        return False
    return True


def _document_to_result(document) -> ReadResult:
    """Map the local parser's document contract to the domain read result."""

    image_refs = []
    for original_ref, encoded in document.images.items():
        image_data = base64.b64decode(encoded)
        filename = os.path.basename(original_ref).replace("%20", " ")
        image_refs.append(
            ImageRef(
                filename=filename,
                original_ref=original_ref,
                mime_type=detect_image_mime(image_data),
                image_data=image_data,
                is_original=True,
            )
        )

    return ReadResult(
        markdown_content=document.content,
        image_refs=image_refs or None,
        metadata={key: str(value) for key, value in document.metadata.items()},
        is_audio=document.is_audio,
        audio_data=document.audio_data,
        source_blocks=document.source_blocks or None,
    )


class RoutedDocumentReader:
    """Choose a local registered reader or a remote reader per request.

    The empty engine uses the local parser only for file-mode simple formats;
    complex formats, URLs, unknown engines, and explicit non-local engines use
    the supplied remote reader. Explicit ``simple``, ``mineru``,
    ``mineru_cloud``, ``weknoracloud``, and ``paddleocr_vl`` requests stay local and fail when
    their format is unsupported.
    """

    def __init__(
        self,
        remote: Optional[DocReader],
        *,
        parser: Optional[Parser] = None,
    ) -> None:
        self.remote = remote
        self.parser = parser or Parser()

    def read(
        self, request: ReadRequest, *, timeout: Optional[float] = None
    ) -> ReadResult:
        if request is None:
            raise TypeError("request must not be None")

        # Match Go's registry lookup exactly: engine names are identifiers,
        # so whitespace is not silently normalized into a known engine.
        engine = request.parser_engine
        file_type = _request_file_type(request)
        use_local = engine in {
            SIMPLE_ENGINE,
            MINERU_ENGINE,
            MINERU_CLOUD_ENGINE,
            WEKNORA_CLOUD_ENGINE,
            PADDLEOCR_VL_ENGINE,
        } or (
            not engine and not request.url and _is_simple_format(file_type)
        )

        if use_local:
            document = self.parser.parse_file(
                request.file_name,
                file_type,
                request.file_content,
                parser_engine=engine or SIMPLE_ENGINE,
                engine_overrides=request.parser_engine_overrides,
                timeout=timeout,
            )
            return _document_to_result(document)

        if self.remote is None:
            raise DocReaderUnavailableError("docreader service not connected")
        return self.remote.read(request, timeout=timeout)


def create_routed_document_reader(
    remote: Optional[DocReader],
    *,
    parser: Optional[Parser] = None,
) -> RoutedDocumentReader:
    """Build a per-request local/remote reader router."""

    return RoutedDocumentReader(remote, parser=parser)
