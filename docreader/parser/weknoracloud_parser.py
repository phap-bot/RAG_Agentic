"""Parser-facade adapter for the signed WeKnoraCloud reader."""

from __future__ import annotations

from typing import Mapping, Optional

from docreader.client.domain_reader import ReadRequest
from docreader.client.weknoracloud import WeKnoraCloudSignedDocumentReader
from docreader.models.document import Document

from .base_parser import BaseParser
from .mineru_parser import reader_result_to_document


class WeKnoraCloudParser(BaseParser):
    """Adapt the existing signed cloud reader to ``Parser.parse_file``."""

    engine_name = "weknoracloud"
    reader_cls = WeKnoraCloudSignedDocumentReader

    def __init__(self, file_name: str = "", file_type: Optional[str] = None, **kwargs):
        super().__init__(file_name=file_name, file_type=file_type, **kwargs)
        self._overrides: Mapping[str, object] = kwargs

    def _new_reader(self, overrides: Mapping[str, str]):
        app_id = overrides.get("weknoracloud_app_id", "")
        api_key = overrides.get("weknoracloud_api_key") or overrides.get(
            "weknoracloud_app_secret", ""
        )
        return self.reader_cls(app_id, api_key)

    def _read(self, content: bytes, *, timeout: Optional[float] = None) -> Document:
        overrides = {str(key): str(value) for key, value in self._overrides.items()}
        reader = self._new_reader(overrides)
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

    def parse_into_text(self, content: bytes) -> Document:
        return self._read(content)

    def parse_with_timeout(self, content: bytes, timeout: Optional[float]) -> Document:
        return self._read(content, timeout=timeout)


__all__ = ["WeKnoraCloudParser"]
