"""Parser adapters that expose MinerU readers through the parser facade."""

from __future__ import annotations

import base64
from typing import Any, Mapping, Optional, Type

from docreader.client.domain_reader import ReadRequest, ReadResult
from docreader.models.document import Document

from .base_parser import BaseParser
from .mineru_cloud_reader import MinerUCloudReader
from .mineru_reader import MinerUReader


def reader_result_to_document(result: ReadResult) -> Document:
    """Map the transport-neutral MinerU result to the parser document model."""

    images: dict[str, str] = {}
    for index, image in enumerate(result.image_refs or []):
        key = image.original_ref or image.filename or f"image-{index}"
        if key in images:
            key = f"{key}#{index}"
        images[key] = base64.b64encode(image.image_data).decode("ascii")

    return Document(
        content=result.markdown_content,
        images=images,
        metadata=dict(result.metadata),
        source_blocks=list(result.source_blocks or []),
        is_audio=result.is_audio,
        audio_data=result.audio_data,
    )


class MinerUParser(BaseParser):
    """Adapt the self-hosted MinerU reader to ``Parser.parse_file``."""

    engine_name = "mineru"
    reader_cls: Type[Any] = MinerUReader

    def _read(
        self, content: bytes, *, timeout: Optional[float] = None
    ) -> Document:
        overrides = {str(key): str(value) for key, value in self._overrides.items()}
        reader = self.reader_cls(overrides)
        request = ReadRequest(
            file_content=content,
            file_name=self.file_name,
            file_type=self.file_type,
            parser_engine=self.engine_name,
            parser_engine_overrides=overrides,
        )
        try:
            result = reader.read(request, timeout=timeout)
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
        if result.error:
            raise RuntimeError(result.error)
        return reader_result_to_document(result)

    def __init__(self, file_name: str = "", file_type: Optional[str] = None, **kwargs):
        super().__init__(file_name=file_name, file_type=file_type, **kwargs)
        self._overrides: Mapping[str, object] = kwargs

    def parse_into_text(self, content: bytes) -> Document:
        return self._read(content)

    def parse_with_timeout(self, content: bytes, timeout: Optional[float]) -> Document:
        return self._read(content, timeout=timeout)


class MinerUCloudParser(MinerUParser):
    """Adapt the MinerU Cloud reader to ``Parser.parse_file``."""

    engine_name = "mineru_cloud"
    reader_cls: Type[Any] = MinerUCloudReader


__all__ = ["MinerUCloudParser", "MinerUParser", "reader_result_to_document"]
