"""OpenAI multipart speech-to-text protocol client."""

from __future__ import annotations

import json
import math
import posixpath
from dataclasses import replace
from threading import Event
from typing import Any
from uuid import uuid4

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.transcription_contracts import (
    LANGUAGE_FORM,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionsSettings,
)


def _safe_file_name(value: str) -> str:
    return posixpath.basename(value.replace("\\", "/")) or "audio.mp3"


def _quote_disposition(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "")


class OpenAITranscriptionsClient:
    """Encode multipart audio requests and decode OpenAI transcription replies."""

    def __init__(self, endpoint: Endpoint, settings: TranscriptionsSettings):
        self.endpoint = endpoint
        self.settings = settings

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
        boundary = "rag-agentic-" + uuid4().hex
        delimiter = boundary.encode("ascii")
        chunks: list[bytes] = []
        file_name = _safe_file_name(request.file_name)
        chunks.extend(
            (
                b"--" + delimiter + b"\r\n",
                (
                    'Content-Disposition: form-data; name="file"; filename="'
                    + _quote_disposition(file_name)
                    + '"\r\n\r\n'
                ).encode("utf-8"),
                request.audio,
                b"\r\n",
            )
        )
        for name, value in self.form_fields(request):
            chunks.extend(
                (
                    b"--" + delimiter + b"\r\n",
                    (
                        'Content-Disposition: form-data; name="'
                        + _quote_disposition(name)
                        + '"\r\n\r\n'
                        + value
                        + "\r\n"
                    ).encode("utf-8"),
                )
            )
        chunks.append(b"--" + delimiter + b"--\r\n")
        return b"".join(chunks), f"multipart/form-data; boundary={boundary}"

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
        prepared = endpoint.new_encoded_request(self.url(), body, content_type)
        response = endpoint.do(
            prepared,
            timeout=self.settings.request_timeout_seconds,
            cancellation_event=cancellation_event,
        )
        try:
            raw = response.read()
        finally:
            response.close()
        try:
            decoded = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"decode response: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("decode response: JSON response must be an object")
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
