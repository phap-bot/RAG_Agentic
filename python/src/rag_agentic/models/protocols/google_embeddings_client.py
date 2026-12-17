"""Native Gemini ``batchEmbedContents`` embedding protocol client.

Ports ``internal/models/api/googleembeddings/client.go`` from Tencent/
WeKnora. The request carries one content per input and the response is
positional; every request's model is qualified as ``models/{id}``.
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


class GoogleEmbeddingsClient:
    """Encode/decode Gemini native embedding requests and responses."""

    METHOD = ":batchEmbedContents"
    OPENAI_FACADE = "/openai"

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

    def qualified_model(self) -> str:
        return "models/" + self.endpoint.model.removeprefix("models/")

    def url(self) -> str:
        if self.endpoint.url:
            return self.endpoint.resolve("")
        base_url = self.endpoint.base_url.rstrip("/")
        if base_url.endswith(self.OPENAI_FACADE):
            base_url = base_url[: -len(self.OPENAI_FACADE)]
        return base_url + "/" + self.qualified_model() + self.METHOD

    def build_request_body(
        self, texts: Sequence[str], kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body([[{"text": text}] for text in texts], kind)

    def build_image_request_body(
        self, images: Sequence[EmbeddingImage], kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body(
            [
                [
                    {
                        "inlineData": {
                            "mimeType": image.mime_type,
                            "data": image.base64(),
                        }
                    }
                ]
                for image in images
            ],
            kind,
        )

    def _body(
        self, content_parts: list[list[dict[str, Any]]], kind: EmbedInputType | str
    ) -> dict[str, Any]:
        requests = []
        for parts in content_parts:
            request: dict[str, Any] = {
                "model": self.qualified_model(),
                "content": {"parts": parts},
            }
            config: dict[str, Any] = {}
            if self.settings.input_type_field:
                value = self.settings.input_type_value(kind)
                if value:
                    config[self.settings.input_type_field] = value
            if self.settings.dimensions_field and self.dimensions > 0:
                config[self.settings.dimensions_field] = self.dimensions
            if config:
                request["embedContentConfig"] = config
            requests.append(request)
        body: dict[str, Any] = {"requests": requests}
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def embed(
        self, text: str, *, cancellation_event: Event | None = None
    ) -> list[float]:
        vectors = self.embed_batch(
            [text], EmbedInputType.DOCUMENT, cancellation_event=cancellation_event
        )
        if not vectors:
            raise RuntimeError("failed to embed text: Gemini returned no vectors")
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
            self.build_request_body(texts, kind), len(texts), cancellation_event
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
            self.build_image_request_body(images, kind), len(images), cancellation_event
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
        cancellation_event: Event | None,
    ) -> list[list[float]]:
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            body,
            retry=self.retry,
            label="embedding",
            cancellation_event=cancellation_event,
        )
        error = decoded.get("error")
        if error is not None:
            if not isinstance(error, dict):
                raise ValueError("decode response: Gemini error must be an object")
            message = error.get("message", "")
            if not isinstance(message, str):
                raise ValueError(
                    "decode response: Gemini error message must be a string"
                )
            if message:
                raise ValueError(f"gemini embedding error: {message}")

        embeddings = decoded.get("embeddings")
        if embeddings is None:
            embeddings = []
        if not isinstance(embeddings, list):
            raise ValueError("decode response: Gemini embeddings must be an array")
        if len(embeddings) != want:
            raise ValueError(
                f"gemini returned {len(embeddings)} embeddings for {want} inputs"
            )
        indexed_vectors = []
        for index, item in enumerate(embeddings):
            if not isinstance(item, dict):
                raise ValueError("decode response: Gemini embedding must be an object")
            values = item.get("values")
            if values is None:
                values = []
            if not isinstance(values, list):
                raise ValueError("decode response: Gemini values must be an array")
            indexed_vectors.append(
                (index, [_float32(value) for value in values])
            )
        return place_embeddings(want, indexed_vectors)

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def get_dimensions(self) -> int:
        return self.dimensions
