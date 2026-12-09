"""Pinecone Inference standalone rerank protocol client.

Ports ``internal/models/api/pineconerank/client.go``; see the repository
LICENSE and Pinecone's public rerank API guide.
"""

from __future__ import annotations

import math
from threading import Event
from typing import Any, Sequence

from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


DEFAULT_PATH = "/rerank"
API_VERSION = "2026-07"


class PineconeRerankClient:
    """Encode Pinecone's native rerank body and validate indexed results."""

    def __init__(
        self,
        endpoint: Endpoint,
        settings: RerankSettings,
        *,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings
        self.retry = retry or RetryPolicy(max_retries=0)
        self.endpoint.headers = dict(self.endpoint.headers)
        self.endpoint.headers.setdefault("X-Pinecone-Api-Version", API_VERSION)

    def url(self) -> str:
        if self.endpoint.url:
            return self.endpoint.resolve("")
        path = self.settings.path or DEFAULT_PATH
        if self.endpoint.base_url.rstrip("/").endswith(path):
            path = ""
        return self.endpoint.resolve(path)

    def build_request_body(
        self, query: str, documents: Sequence[str]
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "query": query,
            "documents": [{"text": text} for text in documents],
            "top_n": len(documents),
            "rank_fields": ["text"],
            "return_documents": False,
        }
        if self.settings.truncate:
            body["parameters"] = {"truncate": self.settings.truncate}
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        return body

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            self.build_request_body(query, documents),
            retry=self.retry,
            label="rerank",
            cancellation_event=cancellation_event,
        )
        if not isinstance(decoded, dict):
            raise ValueError("decode response: Pinecone response must be an object")
        data = decoded.get("data")
        if not isinstance(data, list):
            raise ValueError("pinecone rerank response has no data array")
        if len(data) != len(documents):
            raise ValueError(
                f"pinecone rerank returned {len(data)} scores for "
                f"{len(documents)} documents"
            )

        results: list[ProtocolRerankResult] = []
        seen: set[int] = set()
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("decode response: Pinecone result must be an object")
            index = item.get("index")
            score = item.get("score")
            if type(index) is not int or isinstance(score, bool) or not isinstance(
                score, (int, float)
            ):
                raise ValueError("pinecone rerank result is missing index or score")
            if not math.isfinite(score):
                raise ValueError("pinecone rerank score must be finite")
            if index < 0 or index >= len(documents):
                raise ValueError(
                    f"rerank index {index} out of range for {len(documents)} documents"
                )
            if index in seen:
                raise ValueError(f"pinecone rerank returned duplicate index {index}")
            seen.add(index)
            results.append(ProtocolRerankResult(index, float(score), documents[index]))
        return results
