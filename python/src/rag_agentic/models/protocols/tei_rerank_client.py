"""Native Text Embeddings Inference rerank protocol client.

Ports wire behavior from ``internal/models/api/teirank/client.go``;
Tencent/WeKnora attribution is retained under the repository LICENSE.
"""

from __future__ import annotations

import math
from threading import Event
from typing import Any, Sequence

from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


class TeiRerankClient:
    """Encode TEI's ``{query, texts}`` request and validate its bare array."""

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
            "query": query,
            "texts": list(documents),
            "raw_scores": False,
        }
        for key, value in self.settings.extra_body.items():
            body.setdefault(key, value)
        body.setdefault("truncate", True)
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
            allow_array_response=True,
            cancellation_event=cancellation_event,
        )
        if not isinstance(decoded, list):
            raise ValueError("decode response: expected a bare rerank array")
        if len(decoded) != len(documents):
            raise ValueError(
                f"TEI returned {len(decoded)} ranks for {len(documents)} documents"
            )

        results: list[ProtocolRerankResult] = []
        seen: set[int] = set()
        for item in decoded:
            if not isinstance(item, dict):
                raise ValueError("decode response: TEI result must be an object")
            index = item.get("index")
            if type(index) is not int or index < 0 or index >= len(documents):
                raise ValueError(
                    "TEI rerank index is missing or out of range for "
                    f"{len(documents)} documents"
                )
            if index in seen:
                raise ValueError(f"TEI returned duplicate rerank index {index}")
            score = item.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"TEI rerank score is missing for index {index}")
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("TEI rerank score must be finite")
            # encoding/json leaves Go string fields empty when the response
            # explicitly supplies null.
            text = item.get("text", "")
            text = "" if text is None else text
            if not isinstance(text, str):
                raise ValueError("decode response: TEI text must be a string")
            seen.add(index)
            results.append(ProtocolRerankResult(index, score, text))
        return results
