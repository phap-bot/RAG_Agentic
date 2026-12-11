"""OpenAI multipart speech-to-text protocol client."""

from __future__ import annotations

import math
from dataclasses import replace
from threading import Event
from typing import Any

from rag_agentic.models.endpoint import Endpoint, RetryPolicy, encode_multipart
from rag_agentic.models.transcription_contracts import (
    LANGUAGE_FORM,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionsSettings,
)


class OpenAITranscriptionsClient:
    """Encode multipart audio requests and decode OpenAI transcription replies."""

    def __init__(
        self,
        endpoint: Endpoint,
        settings: TranscriptionsSettings,
        retry: RetryPolicy | None = None,
    ):
        self.endpoint = endpoint
        self.settings = settings
        self.retry = retry if retry is not None else RetryPolicy(max_retries=0)

    def url(self) -> str:
        if self.endpoint.url:
            return self.endpoint.resolve("")
        path = self.settings.path
        if self.endpoint.base_url.rstrip("/").endswith(path):
            path = ""
        return self.endpoint.resolve(path)

    def form_fields(self, request: TranscriptionRequest) -> list[tuple[str, str]]:
        fields = [("model", self.endpoint.model)]
        if self.settings.response_format:
            fields.append(("response_format", self.settings.response_format))
        if request.language and self.settings.language_param == LANGUAGE_FORM:
            fields.append(("language", request.language))
        return fields

    def encode_multipart(self, request: TranscriptionRequest) -> tuple[bytes, str]:
        return encode_multipart(
            self.form_fields(request),
            file_field="file",
            file_name=request.file_name,
            file_data=request.audio,
        )

    def transcribe(
        self,
        request: TranscriptionRequest,
        *,
        cancellation_event: Event | None = None,
    ) -> TranscriptionResult:
        body, content_type = self.encode_multipart(request)
        endpoint = self.endpoint
        if request.language and self.settings.language_param == "header":
            endpoint = replace(
                endpoint,
                headers={**endpoint.headers, "language": request.language},
            )
        decoded = endpoint.post_multipart_with_retry(
            self.url(),
            body,
            content_type,
            retry=self.retry,
            label="transcription",
            timeout=self.settings.request_timeout_seconds,
            cancellation_event=cancellation_event,
        )
        return _decode_transcription(decoded)


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"transcription reply has invalid {field_name}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"transcription reply has invalid {field_name}")
    return number


def _decode_transcription(decoded: dict[str, Any]) -> TranscriptionResult:
    error = decoded.get("error")
    if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
        raise ValueError(f"transcription API error: {error['message']}")
    text = decoded.get("text")
    if not isinstance(text, str):
        detail = decoded.get("detail")
        if detail is not None:
            raise ValueError(f"transcription reply carries no text: {detail}")
        raise ValueError("transcription reply carries no text")
    duration_value = decoded.get("duration", 0)
    duration = _number(duration_value, "duration")
    if duration == 0:
        usage = decoded.get("usage")
        if isinstance(usage, dict) and usage.get("seconds") is not None:
            duration = _number(usage["seconds"], "usage.seconds")
    segments = []
    raw_segments = decoded.get("segments") or []
    if not isinstance(raw_segments, list):
        raise ValueError("transcription reply has invalid segments")
    for segment in raw_segments:
        if not isinstance(segment, dict) or not isinstance(segment.get("text", ""), str):
            raise ValueError("transcription reply has invalid segment")
        segments.append(
            TranscriptionSegment(
                start=_number(segment.get("start", 0), "segment.start"),
                end=_number(segment.get("end", 0), "segment.end"),
                text=segment.get("text", "").strip(),
            )
        )
    return TranscriptionResult(text=text.strip(), segments=segments, duration=duration)
