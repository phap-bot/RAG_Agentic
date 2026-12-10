"""Shared transcription contracts ported from the Go model API."""

from __future__ import annotations

from dataclasses import dataclass, field


class TranscriptionAPI(str):
    OPENAI: TranscriptionAPI
    CHAT_AUDIO: TranscriptionAPI

    def known(self) -> bool:
        return self in {self.OPENAI, self.CHAT_AUDIO}


TranscriptionAPI.OPENAI = TranscriptionAPI("openai-transcriptions")
TranscriptionAPI.CHAT_AUDIO = TranscriptionAPI("openai-chat-audio")

LANGUAGE_FORM = "form"
LANGUAGE_HEADER = "header"
LANGUAGE_ASR_OPTIONS = "asr_options"


@dataclass
class TranscriptionsSettings:
    """Resolved endpoint behavior for one speech recognition model."""

    api: TranscriptionAPI | str = TranscriptionAPI.OPENAI
    path: str = "/audio/transcriptions"
    response_format: str = ""
    language_param: str = ""
    max_file_bytes: int = 0
    max_encoded_bytes: int = 0
    formats: list[str] = field(default_factory=list)
    request_timeout_seconds: int = 300
    unsupported_reason: str = ""


@dataclass(frozen=True)
class TranscriptionSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    text: str
    segments: list[TranscriptionSegment] = field(default_factory=list)
    duration: float = 0.0


class TranscriptionRejectedError(ValueError):
    """A local refusal before an upload that the model cannot accept."""


@dataclass
class TranscriptionRequest:
    audio: bytes
    file_name: str
    language: str = ""
