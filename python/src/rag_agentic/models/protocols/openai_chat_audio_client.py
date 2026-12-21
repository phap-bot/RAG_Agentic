"""OpenAI Chat Completions audio-input speech recognition client."""

from __future__ import annotations

import base64
from pathlib import PurePath
from threading import Event
from typing import Any

from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.transcription_contracts import (
    LANGUAGE_ASR_OPTIONS,
    TranscriptionRejectedError,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionsSettings,
)


_AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
    ".amr": "audio/amr",
}


def _data_uri(audio: bytes, file_name: str) -> str:
    suffix = PurePath(file_name.replace("\\", "/")).suffix.lower()
    media_type = _AUDIO_TYPES.get(suffix)
    if media_type is None:
        raise TranscriptionRejectedError(
            f"cannot tell the audio format of {file_name!r} from its extension"
        )
    return f"data:{media_type};base64,{base64.b64encode(audio).decode('ascii')}"


class OpenAIChatAudioClient:
    """Send one audio file as a data URI in a dedicated recognition message."""

    def __init__(self, endpoint: Endpoint, settings: TranscriptionsSettings):
        self.endpoint = endpoint
        self.settings = settings

    def url(self) -> str:
        if self.endpoint.url:
            return self.endpoint.resolve("")
        path = "/chat/completions"
        if self.endpoint.base_url.rstrip("/").endswith(path):
            path = ""
        return self.endpoint.resolve(path)

    def build_request_body(self, request: TranscriptionRequest) -> dict[str, Any]:
        data_uri = _data_uri(request.audio, request.file_name)
        if self.settings.max_encoded_bytes > 0 and len(data_uri.encode("utf-8")) > self.settings.max_encoded_bytes:
            raise TranscriptionRejectedError(
                "the audio data URI exceeds this model's encoded file-size limit"
            )
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": data_uri}}
                    ],
                }
            ],
        }
        if request.language and self.settings.language_param == LANGUAGE_ASR_OPTIONS:
            body["asr_options"] = {"language": request.language}
        return body

    def transcribe(
        self,
        request: TranscriptionRequest,
        *,
        cancellation_event: Event | None = None,
    ) -> TranscriptionResult:
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            self.build_request_body(request),
            retry=RetryPolicy(max_retries=0),
            label="transcription",
            timeout=self.settings.request_timeout_seconds,
            cancellation_event=cancellation_event,
        )
        if not isinstance(decoded, dict):
            raise ValueError("decode response: JSON response must be an object")
        error = decoded.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
            raise ValueError(f"transcription API error: {error['message']}")
        choices = decoded.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("transcription reply carries no message content")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise ValueError("transcription reply carries no message content")
        usage = decoded.get("usage")
        duration = 0.0
        if isinstance(usage, dict) and usage.get("seconds") is not None:
            seconds = usage["seconds"]
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                raise ValueError("transcription reply has invalid usage.seconds")
            duration = float(seconds)
        return TranscriptionResult(text=text.strip(), duration=duration)
