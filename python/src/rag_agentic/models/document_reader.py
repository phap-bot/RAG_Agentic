"""Transport-neutral request contract for document parsing."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DocumentReadRequest:
    """Input shape shared with the DocReader adapter without importing it."""

    file_content: bytes = b""
    file_name: str = ""
    file_type: str = ""
    url: str = ""
    title: str = ""
    parser_engine: str = ""
    request_id: str = ""
    parser_engine_overrides: dict[str, str] = field(default_factory=dict)


__all__ = ["DocumentReadRequest"]
