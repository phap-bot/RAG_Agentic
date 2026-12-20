"""Cohere-shaped rerank protocol client.

Ports ``internal/models/api/cohererank/client.go``. The same response shape
is used by Cohere and a number of self-hosted rerank services.
"""

from __future__ import annotations

import math
from threading import Event
from typing import Any, Sequence

from rag_agentic.models.embedding_contracts import EmbeddingImage, ImageInputLimits
from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


class CohereRerankClient:
    """Encode and validate Cohere v2 /rerank requests and responses."""

    DEFAULT_PATH = "/rerank"

    def __init__(
        self,
        endpoint: Endpoint,
        settings: RerankSettings,
        *,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings
        self.retry = retry or RetryPolicy()

    def url(self) -> str:
        if self.endpoint.url:
            return self.endpoint.resolve("")
        path = self.settings.path or self.DEFAULT_PATH
        if self.endpoint.base_url.rstrip("/").endswith(path):
            path = ""
        return self.endpoint.resolve(path)

    def build_request_body(
        self, query: str, documents: Sequence[str]
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "query": query,
            "documents": list(documents),
        }
        if self.settings.accepts_truncate_prompt_tokens:
            if self.settings.truncate_prompt_tokens > 0:
                body["truncate_prompt_tokens"] = self.settings.truncate_prompt_tokens
        if self.settings.send_top_n:
            body["top_n"] = len(documents)
        if self.settings.send_return_documents:
            body["return_documents"] = True
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def build_image_request_body(
        self, query: str, images: Sequence[EmbeddingImage]
    ) -> dict[str, Any]:
        if not self.settings.image_field:
            raise ValueError("this rerank endpoint declares no image documents")
        body = self.build_request_body(query, [])
        body["documents"] = [
            {self.settings.image_field: image.data_uri()} for image in images
        ]
        if self.settings.send_top_n:
            body["top_n"] = len(images)
        if self.settings.send_return_documents:
            body["return_documents"] = False
        return body

    def accepts_images(self) -> bool:
        return bool(self.settings.image_field)

    def image_limits(self) -> ImageInputLimits:
        return ImageInputLimits(
            max_bytes=self.settings.max_image_bytes,
            mime_types=tuple(self.settings.image_mime_types),
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        body = self.build_request_body(query, documents)
        return self._post(body, len(documents), cancellation_event)

    def rerank_images(
        self,
        query: str,
        images: Sequence[EmbeddingImage],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        body = self.build_image_request_body(query, images)
        return self._post(body, len(images), cancellation_event)

    def _post(
        self,
        body: dict[str, Any],
        count: int,
        cancellation_event: Event | None,
    ) -> list[ProtocolRerankResult]:
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            body,
            retry=self.retry,
            label="rerank",
            allow_array_response=True,
            cancellation_event=cancellation_event,
        )
        if isinstance(decoded, list):
            raw_results = decoded
        else:
            if "results" not in decoded or not isinstance(decoded["results"], list):
                raise ValueError("decode response: expected a results array")
            raw_results = decoded["results"]

        results = []
        seen: set[int] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                raise ValueError("decode response: rerank result must be an object")
            index = item.get("index")
            if type(index) is not int:
                raise ValueError("rerank result is missing index")
            if index < 0 or index >= count:
                raise ValueError(
                    f"rerank index {index} out of range for {count} documents"
                )
            if index in seen:
                raise ValueError(f"rerank returned duplicate index {index}")
            seen.add(index)
            score = item.get("relevance_score")
            if score is None:
                score = item.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("rerank result is missing relevance_score or score")
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("rerank score must be finite")
            document = item.get("document", "")
            if document is None:
                # encoding/json accepts null into the Go string-backed
                # DocumentInfo and leaves its text empty.
                text = ""
            elif isinstance(document, dict):
                text = document.get("text", "")
                if not isinstance(text, str):
                    raise ValueError("decode response: document text must be a string")
            elif isinstance(document, str):
                text = document
            else:
                raise ValueError("decode response: document must be a string or object")
            results.append(ProtocolRerankResult(index, score, text))
        return results
