"""Native DashScope multimodal embedding protocol client.

Ports ``internal/models/api/dashscopeembeddings/client.go`` from the upstream
WeKnora implementation. DashScope's text embedding endpoint uses its
OpenAI-compatible API; this client is only for catalog entries that declare
the native multimodal protocol.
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
    place_embeddings,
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


class DashScopeEmbeddingsClient:
    """Encode/decode DashScope's native multimodal embeddings wire format."""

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
        return self._body([{"text": text} for text in texts])

    def build_image_request_body(
        self, images: Sequence[EmbeddingImage], _kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body([{"image": image.data_uri()} for image in images])

    def _body(self, contents: list[dict[str, str]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "input": {"contents": contents},
        }
        if self.settings.dimensions_field and self.dimensions > 0:
            body["parameters"] = {self.settings.dimensions_field: self.dimensions}
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def embed(
        self, text: str, *, cancellation_event: Event | None = None
    ) -> list[float]:
        vectors = self.embed_batch([text], cancellation_event=cancellation_event)
        if not vectors:
            raise RuntimeError("failed to embed text: DashScope returned no vectors")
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
        return self._post(
            self.build_request_body(texts, kind),
            len(texts),
            cancellation_event=cancellation_event,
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
        return self._post(
            self.build_image_request_body(images, kind),
            len(images),
            cancellation_event=cancellation_event,
        )

    def image_limits(self) -> ImageInputLimits:
        return ImageInputLimits(
            max_bytes=self.settings.max_image_bytes,
            mime_types=tuple(self.settings.image_mime_types),
        )

    def _post(
        self,
        body: dict[str, Any],
        want: int,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        decoded = self.endpoint.post_json_with_retry(
            self.endpoint.resolve(""),
            body,
            retry=self.retry,
            label="embedding",
            cancellation_event=cancellation_event,
        )
        observe_embedding_usage(decoded.get("usage"))
        code = decoded.get("code")
        message = decoded.get("message")
        if code is None:
            code = ""
        if message is None:
            message = ""
        if not isinstance(code, str):
            raise ValueError("decode response: DashScope code must be a string")
        if not isinstance(message, str):
            raise ValueError("decode response: DashScope message must be a string")
        if code:
            raise ValueError(f"DashScope embedding error {code}: {message}")

        output = decoded.get("output")
        if output is None:
            output = {}
        if not isinstance(output, dict):
            raise ValueError("decode response: DashScope output must be an object")
        embeddings = output.get("embeddings")
        if embeddings is None:
            embeddings = []
        if not isinstance(embeddings, list):
            raise ValueError("decode response: DashScope embeddings must be an array")
        indexed_vectors: list[tuple[int | None, list[float]]] = []
        for item in embeddings:
            if not isinstance(item, dict):
                raise ValueError(
                    "decode response: DashScope embedding item must be an object"
                )
            item_type = item.get("type")
            if item_type is not None and not isinstance(item_type, str):
                raise ValueError("decode response: DashScope embedding type must be a string")
            index = item.get("index", 0)
            if index is None:
                index = 0
            if type(index) is not int or not -(1 << 63) <= index <= (1 << 63) - 1:
                raise ValueError("decode response: DashScope index must be an integer")
            vector = item.get("embedding")
            if vector is None:
                vector = []
            if not isinstance(vector, list):
                raise ValueError("decode response: DashScope vector must be an array")
            indexed_vectors.append((index, [_float32(value) for value in vector]))
        return place_embeddings(want, indexed_vectors)

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def get_dimensions(self) -> int:
        return self.dimensions
