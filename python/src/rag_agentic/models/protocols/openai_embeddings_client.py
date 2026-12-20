"""Client for OpenAI-shaped remote embedding endpoints.

Ports ``internal/models/api/openaiembeddings/client.go`` and uses the shared
endpoint retry contract from Go's ``internal/models/api/retry.go`` (Tencent/
WeKnora; see LICENSE). Optional request fields only follow resolved catalog
settings, since OpenAI-compatible services do not share all capabilities.
"""

from __future__ import annotations

import math
import struct
from threading import Event
from typing import Any, Callable, Sequence

from rag_agentic.models.embedding_contracts import (
    EmbeddingImage,
    EmbeddingsSettings,
    EmbedInputType,
    ImageInputLimits,
    place_embeddings,
)
from rag_agentic.models.embedding_context import current_embed_input_type
from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient
from rag_agentic.models.usage_observer import observe_embedding_usage


def _float32(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("embedding vector values must be numbers")
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("embedding vector values must be finite")
        return struct.unpack("!f", struct.pack("!f", numeric))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("embedding vector value exceeds float32 range") from exc


class OpenAIEmbeddingsClient:
    """Encode/decode the OpenAI embeddings wire format for one endpoint."""

    DEFAULT_PATH = "/embeddings"

    def __init__(
        self,
        endpoint: Endpoint,
        settings: EmbeddingsSettings,
        *,
        dimensions: int = 0,
        retry: RetryPolicy | None = None,
        model_name: str = "",
        reported_dimensions: int | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings
        self.dimensions = dimensions
        self.model_name = model_name or endpoint.model
        self.reported_dimensions = (
            dimensions if reported_dimensions is None else reported_dimensions
        )
        self.retry = retry or RetryPolicy()
        if self.endpoint.client is None:
            timeout = (
                float(settings.request_timeout_seconds)
                if settings.request_timeout_seconds > 0
                else None
            )
            self.endpoint.client = SSRFHTTPClient(HTTPClientConfig(timeout=timeout))

    def url(self) -> str:
        if self.endpoint.url:
            return self.endpoint.resolve("")
        path = self.settings.path or self.DEFAULT_PATH
        if self.endpoint.base_url.rstrip("/").endswith(path):
            path = ""
        return self.endpoint.resolve(path)

    def build_request_body(
        self, texts: Sequence[str], kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body("input", list(texts), kind)

    def build_image_request_body(
        self, images: Sequence[EmbeddingImage], kind: EmbedInputType | str
    ) -> dict[str, Any]:
        if not self.settings.image_field:
            raise ValueError("this embedding endpoint declares no image field")
        inputs = [{self.settings.image_field: image.data_uri()} for image in images]
        return self._body("input", inputs, kind)

    def build_image_message_body(
        self, image: EmbeddingImage, kind: EmbedInputType | str
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image.data_uri()}}
        ]
        if self.settings.image_prompt:
            content.append({"type": "text", "text": self.settings.image_prompt})
        return self._message_body(content, kind)

    def build_text_message_body(
        self, text: str, kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._message_body([{"type": "text", "text": text}], kind)

    def _message_body(
        self, content: list[dict[str, Any]], kind: EmbedInputType | str
    ) -> dict[str, Any]:
        return self._body(
            "messages",
            [{"role": "user", "content": content}],
            kind,
        )

    def _body(
        self, input_key: str, input_value: Any, kind: EmbedInputType | str
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            input_key: input_value,
        }
        if self.settings.send_encoding_format:
            body["encoding_format"] = "float"
        if self.settings.dimensions_field and self.dimensions > 0:
            body[self.settings.dimensions_field] = self.dimensions
        if self.settings.input_type_field:
            input_type = self.settings.input_type_value(kind)
            if input_type:
                body[self.settings.input_type_field] = input_type
        if self.settings.truncate_field:
            if self.settings.truncate_value in ("true", "false"):
                body[self.settings.truncate_field] = (
                    self.settings.truncate_value == "true"
                )
            else:
                body[self.settings.truncate_field] = self.settings.truncate_value
        if (
            self.settings.truncate_prompt_tokens > 0
            and self.settings.accepts_truncate_prompt_tokens
        ):
            body["truncate_prompt_tokens"] = self.settings.truncate_prompt_tokens
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def embed(
        self,
        text: str,
        *,
        cancellation_event: Event | None = None,
    ) -> list[float]:
        try:
            vectors = self.embed_batch([text], cancellation_event=cancellation_event)
        except Exception as exc:
            raise RuntimeError(f"failed to embed text: {exc}") from exc
        if not vectors:
            raise RuntimeError(
                "failed to embed text: OpenAI endpoint returned no vectors"
            )
        return vectors[0]

    def batch_embed(
        self,
        texts: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        return self.embed_batch(
            texts,
            current_embed_input_type(),
            cancellation_event=cancellation_event,
        )

    def embed_batch(
        self,
        texts: Sequence[str],
        kind: EmbedInputType | str | None = None,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        if kind is None:
            kind = current_embed_input_type()
        if self.settings.text_as_messages:
            return self._post_messages(
                len(texts),
                kind,
                lambda index: self.build_text_message_body(texts[index], kind),
                cancellation_event=cancellation_event,
            )
        return self._post(
            self.build_request_body(texts, kind),
            len(texts),
            cancellation_event=cancellation_event,
        )

    def accepts_images(self) -> bool:
        return bool(self.settings.openai_image_format())

    def embed_images(
        self,
        images: Sequence[EmbeddingImage],
        kind: EmbedInputType | str,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        if not self.accepts_images():
            raise ValueError("this embedding endpoint declares no image input")
        image_format = self.settings.openai_image_format()
        if image_format == "object":
            return self._post(
                self.build_image_request_body(images, kind),
                len(images),
                cancellation_event=cancellation_event,
            )
        if image_format == "messages":
            return self._post_messages(
                len(images),
                kind,
                lambda index: self.build_image_message_body(images[index], kind),
                cancellation_event=cancellation_event,
            )
        raise ValueError("this embedding endpoint declares no image input")

    def batch_embed_images(
        self,
        images: Sequence[EmbeddingImage],
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        return self.embed_images(
            images,
            current_embed_input_type(),
            cancellation_event=cancellation_event,
        )

    def _post_messages(
        self,
        count: int,
        kind: EmbedInputType | str,
        make_body: Callable[[int], dict[str, Any]],
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        if count == 0:
            return []
        if self.settings.batch_messages and count > 1:
            conversations = [make_body(i)["messages"] for i in range(count)]
            return self._post(
                self._body("messages", conversations, kind),
                count,
                cancellation_event=cancellation_event,
            )
        output = []
        for index in range(count):
            vectors = self._post(
                make_body(index), 1, cancellation_event=cancellation_event
            )
            output.append(vectors[0])
        return output

    def _post(
        self,
        body: dict[str, Any],
        want: int,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            body,
            retry=self.retry,
            label="embedding",
            cancellation_event=cancellation_event,
        )
        if not isinstance(decoded, dict):
            raise ValueError("decode response: embedding response must be an object")
        observe_embedding_usage(decoded.get("usage"))
        error = decoded.get("error")
        if error is not None:
            if not isinstance(error, dict):
                raise ValueError("decode response: embedding error must be an object")
            message = error.get("message", "")
            if not isinstance(message, str):
                raise ValueError(
                    "decode response: embedding error message must be a string"
                )
            if message:
                raise ValueError(f"embedding API error: {message}")

        data = decoded.get("data")
        if data is None:
            data = []
        if not isinstance(data, list):
            raise ValueError("decode response: embedding data must be an array")
        indexed_vectors: list[tuple[int | None, list[float]]] = []
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(
                    "decode response: embedding data item must be an object"
                )
            index = item.get("index")
            if index is not None and (
                type(index) is not int or not -(1 << 63) <= index <= (1 << 63) - 1
            ):
                raise ValueError("decode response: embedding index must be an integer")
            embedding = item.get("embedding")
            if embedding is None:
                embedding = []
            if not isinstance(embedding, list):
                raise ValueError("decode response: embedding vector must be an array")
            indexed_vectors.append((index, [_float32(value) for value in embedding]))
        return place_embeddings(want, indexed_vectors)

    def get_model_name(self) -> str:
        return self.model_name

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def get_dimensions(self) -> int:
        return self.reported_dimensions

    def image_limits(self) -> ImageInputLimits:
        return ImageInputLimits(
            max_bytes=self.settings.max_image_bytes,
            mime_types=tuple(self.settings.image_mime_types),
        )
