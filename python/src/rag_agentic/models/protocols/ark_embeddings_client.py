"""Volcengine Ark multimodal embedding protocol client.

Ports ``internal/models/api/arkembeddings/client.go`` from Tencent/WeKnora.
Ark fuses every part in a request into one vector, so each request contains
exactly one text or image and the shared adapter performs serial splitting.
"""

from __future__ import annotations

import math
import struct
from threading import Event
from typing import Any, Sequence

from rag_agentic.models.embedding_contracts import (
    EmbeddingImage,
    EmbeddingsSettings,
    EmbedInputType,
    ImageInputLimits,
)
from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient
from rag_agentic.models.usage_observer import observe_embedding_usage


def _float32(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("embedding vector values must be numbers")
    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("embedding vector values must be finite")
        return struct.unpack("!f", struct.pack("!f", number))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("embedding vector value exceeds float32 range") from exc


class ArkEmbeddingsClient:
    """Encode/decode Ark's fused multimodal embedding wire format."""

    def __init__(
        self,
        endpoint: Endpoint,
        settings: EmbeddingsSettings,
        *,
        dimensions: int = 0,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings
        self.dimensions = dimensions
        self.retry = retry or RetryPolicy()
        if self.endpoint.client is None:
            timeout = (
                float(settings.request_timeout_seconds)
                if settings.request_timeout_seconds > 0
                else None
            )
            self.endpoint.client = SSRFHTTPClient(HTTPClientConfig(timeout=timeout))

    def build_request_body(
        self, texts: Sequence[str], _kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body([{"type": "text", "text": text} for text in texts])

    def build_image_request_body(
        self, images: Sequence[EmbeddingImage], _kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body(
            [
                {
                    "type": "image_url",
                    "image_url": {"url": image.data_uri()},
                }
                for image in images
            ]
        )

    def _body(self, content: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.endpoint.model, "input": content}
        if self.settings.send_encoding_format:
            body["encoding_format"] = "float"
        if self.settings.dimensions_field and self.dimensions > 0:
            body[self.settings.dimensions_field] = self.dimensions
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def embed(
        self, text: str, *, cancellation_event: Event | None = None
    ) -> list[float]:
        vectors = self.embed_batch([text], cancellation_event=cancellation_event)
        return vectors[0]

    def batch_embed(
        self,
        texts: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        return self.embed_batch(
            texts, EmbedInputType.DOCUMENT, cancellation_event=cancellation_event
        )

    def embed_batch(
        self,
        texts: Sequence[str],
        kind: EmbedInputType | str,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        self._require_one(len(texts), "text")
        return self._post(
            self.build_request_body(texts, kind), cancellation_event=cancellation_event
        )

    def accepts_images(self) -> bool:
        return True

    def embed_images(
        self,
        images: Sequence[EmbeddingImage],
        kind: EmbedInputType | str,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        self._require_one(len(images), "image")
        return self._post(
            self.build_image_request_body(images, kind),
            cancellation_event=cancellation_event,
        )

    @staticmethod
    def _require_one(count: int, item: str) -> None:
        if count != 1:
            raise ValueError(
                f"ark embedding fuses its input into one vector, so it takes "
                f"one {item} per request, got {count}"
            )

    def image_limits(self) -> ImageInputLimits:
        return ImageInputLimits(
            max_bytes=self.settings.max_image_bytes,
            mime_types=tuple(self.settings.image_mime_types),
        )

    def _post(
        self,
        body: dict[str, Any],
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        decoded = self.endpoint.post_json_with_retry(
            self.endpoint.resolve(self.settings.path),
            body,
            retry=self.retry,
            label="embedding",
            cancellation_event=cancellation_event,
        )
        observe_embedding_usage(decoded.get("usage"))
        error = decoded.get("error")
        if error is not None:
            if not isinstance(error, dict):
                raise ValueError("decode response: Ark error must be an object")
            code, message = error.get("code", ""), error.get("message", "")
            if code is None:
                code = ""
            if message is None:
                message = ""
            if not isinstance(code, str) or not isinstance(message, str):
                raise ValueError(
                    "decode response: Ark error code and message must be strings"
                )
            if message:
                raise ValueError(f"ark embedding error {code}: {message}")

        data = decoded.get("data")
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("decode response: Ark data must be an object")
        object_type = data.get("object")
        if object_type is not None and not isinstance(object_type, str):
            raise ValueError("decode response: Ark data object must be a string")
        embedding = data.get("embedding")
        if embedding is None:
            embedding = []
        if not isinstance(embedding, list):
            raise ValueError("decode response: Ark embedding must be an array")
        vector = [_float32(value) for value in embedding]
        if not vector:
            raise ValueError("ark embedding returned no vector")
        return [vector]

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def get_dimensions(self) -> int:
        return self.dimensions
