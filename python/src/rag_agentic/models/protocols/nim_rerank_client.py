"""NVIDIA NIM retrieval rerank protocol, including VLM image passages."""

from __future__ import annotations

import math
from threading import Event
from typing import Any, Sequence

from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


class NimRerankClient:
    """Encode NIM query/passages requests and return raw ranking logits."""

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

    def build_request_body(
        self, query: str, documents: Sequence[str]
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "query": {"text": query},
            "passages": [{"text": text} for text in documents],
        }
        if self.settings.truncate:
            body["truncate"] = self.settings.truncate
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def build_image_request_body(
        self, query: str, images: Sequence[EmbeddingImage]
    ) -> dict[str, Any]:
        body = self.build_request_body(query, [])
        body["passages"] = [{"image": image.data_uri()} for image in images]
        return body

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        return self._post(
            self.build_request_body(query, documents),
            len(documents),
            cancellation_event=cancellation_event,
        )

    def accepts_images(self) -> bool:
        return True

    def rerank_images(
        self,
        query: str,
        images: Sequence[EmbeddingImage],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        return self._post(
            self.build_image_request_body(query, images),
            len(images),
            cancellation_event=cancellation_event,
        )

    def _post(
        self,
        body: dict[str, Any],
        count: int,
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        decoded = self.endpoint.post_json_with_retry(
            self.endpoint.resolve(self.settings.path),
            body,
            retry=self.retry,
            label="rerank",
            cancellation_event=cancellation_event,
        )
        rankings = decoded.get("rankings")
        if not isinstance(rankings, list):
            raise ValueError("NIM rerank response has no rankings array")
        results = []
        seen: set[int] = set()
        for item in rankings:
            if not isinstance(item, dict):
                raise ValueError("decode response: NIM ranking must be an object")
            index, logit = item.get("index"), item.get("logit")
            if (
                type(index) is not int
                or isinstance(logit, bool)
                or not isinstance(logit, (int, float))
            ):
                raise ValueError("NIM rerank result is missing index or logit")
            if index < 0 or index >= count:
                raise ValueError(
                    f"rerank index {index} out of range for {count} documents"
                )
            if index in seen:
                raise ValueError(f"NIM rerank returned duplicate index {index}")
            seen.add(index)
            score = float(logit)
            if not math.isfinite(score):
                raise ValueError("NIM rerank logit must be finite")
            results.append(ProtocolRerankResult(index, score))
        return results
