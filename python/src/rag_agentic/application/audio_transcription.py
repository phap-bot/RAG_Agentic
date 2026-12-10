"""Audio transcription behavior used by knowledge ingestion workflows."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import Protocol

from rag_agentic.models.transcription_contracts import TranscriptionResult
from rag_agentic.models.transcription_runtime import using_transcription_language


@dataclass(frozen=True)
class TimeSourceLocator:
    type: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class SourceBlock:
    start: int
    end: int
    locator: TimeSourceLocator


class Transcriber(Protocol):
    def transcribe(
        self,
        audio: bytes,
        file_name: str,
        *,
        cancellation_event: Event | None = None,
    ) -> TranscriptionResult | None: ...


def transcript_with_segments(
    result: TranscriptionResult | None,
) -> tuple[str, list[SourceBlock] | None]:
    """Render timed segments as lines and map each line back to audio time."""
    if result is None:
        return "", None
    if not result.segments:
        return result.text, None

    lines: list[str] = []
    blocks: list[SourceBlock] = []
    position = 0
    for segment in result.segments:
        text = segment.text.strip()
        if not text:
            continue
        if lines:
            position += 1  # The newline between rendered lines.
        end = position + len(text)
        blocks.append(
            SourceBlock(
                start=position,
                end=end,
                locator=TimeSourceLocator(
                    type="time",
                    start_ms=int(segment.start * 1000),
                    end_ms=int(segment.end * 1000),
                ),
            )
        )
        lines.append(text)
        position = end

    if not blocks:
        return result.text, None
    return "\n".join(lines), blocks


def transcribe_audio_for_knowledge(
    transcriber: Transcriber,
    audio: bytes,
    file_name: str,
    *,
    language: str = "",
    cancellation_event: Event | None = None,
) -> tuple[str, list[SourceBlock] | None]:
    """Transcribe knowledge-base audio, preserving timed-source locators."""
    with using_transcription_language(language):
        result = transcriber.transcribe(
            audio, file_name, cancellation_event=cancellation_event
        )
    text, blocks = transcript_with_segments(result)
    if not text:
        return "[No speech detected in audio file]", None
    return text, blocks
