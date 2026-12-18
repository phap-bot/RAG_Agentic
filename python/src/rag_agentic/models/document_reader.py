"""Transport-neutral request contract for document parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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


@dataclass
class DocumentReadResult:
    """Read result contract matching the Go document-reader response."""

    markdown_content: str = ""
    image_refs: list[Any] = field(default_factory=list)
    image_dir_path: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    error: str = ""
    is_audio: bool = False
    audio_data: bytes = b""
    source_blocks: list[Any] = field(default_factory=list)


__all__ = ["DocumentReadRequest", "DocumentReadResult"]
