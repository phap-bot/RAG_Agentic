"""Wrap standalone images and audio files as simple-parser results."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

from rag_agentic.application.knowledge_image_resolver import sniff_inline_image_mime
from rag_agentic.models.document_reader import DocumentReadResult


@dataclass(slots=True)
class DocumentImageRef:
    filename: str
    original_ref: str
    mime_type: str
    image_data: bytes
    is_original: bool = True


IMAGE_FORMATS = frozenset({"jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"})
AUDIO_FORMATS = frozenset({"mp3", "wav", "m4a", "flac", "ogg", "aac"})
_PATH_ESCAPE_SAFE = "-._~!$&'+,;=:@"


def image_to_result(file_name: str, data: bytes) -> DocumentReadResult:
    """Return the Go SimpleFormatReader representation for an uploaded image."""
    filename = file_name or "image.png"
    ref_path = "images/" + quote(filename, safe=_PATH_ESCAPE_SAFE)
    alt = (
        filename.replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    mime_type = _detect_content_type(data)
    return DocumentReadResult(
        markdown_content=f"![{alt}]({ref_path})",
        image_refs=[DocumentImageRef(filename, ref_path, mime_type, data)],
    )


def audio_to_result(file_name: str, data: bytes) -> DocumentReadResult:
    """Return an ASR-ready audio result matching Go's placeholder contract."""
    filename = file_name or "audio.mp3"
    return DocumentReadResult(
        markdown_content=f"[Audio file: {filename}]",
        is_audio=True,
        audio_data=data,
    )


def _detect_content_type(data: bytes) -> str:
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    return sniff_inline_image_mime(data) or "application/octet-stream"


__all__ = [
    "AUDIO_FORMATS",
    "IMAGE_FORMATS",
    "DocumentImageRef",
    "audio_to_result",
    "image_to_result",
]
