"""Simple audio reader matching the Go builtin converter contract."""

import logging

from docreader.models.document import Document
from docreader.parser.base_parser import BaseParser

logger = logging.getLogger(__name__)

AUDIO_FORMATS = ("mp3", "wav", "m4a", "flac", "ogg", "aac")


def is_audio_format(file_type: str) -> bool:
    """Return whether ``file_type`` is one of the supported audio formats.

    Go's ``IsAudioFormat`` lowercases the value and removes one optional
    leading dot.  Keep the same normalization here for callers that need to
    classify an extension before selecting a parser.
    """

    normalized = file_type.lower()
    if normalized.startswith("."):
        normalized = normalized[1:]
    return normalized in AUDIO_FORMATS


class AudioParser(BaseParser):
    """Return the Go-compatible audio placeholder and preserve raw bytes.

    Transcription is deliberately not performed here.  The Go knowledge
    service consumes ``AudioData`` and invokes ASR after conversion.
    """

    def parse_into_text(self, content: bytes) -> Document:
        file_name = self.file_name or "audio.mp3"
        logger.info("Parsing audio file=%s, size=%d bytes", file_name, len(content))
        return Document(
            content=f"[Audio file: {file_name}]",
            is_audio=True,
            audio_data=content,
        )
