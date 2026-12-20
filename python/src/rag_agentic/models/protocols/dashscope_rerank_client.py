"""Native Alibaba Model Studio / DashScope rerank protocol client."""

from __future__ import annotations

import math
from threading import Event
from typing import Any, Sequence

from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


class DashScopeRerankClient:
    """Encode/decode DashScope's native input/parameters rerank shape."""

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
            "input": {"query": query, "documents": list(documents)},
            "parameters": {
                "return_documents": self.settings.send_return_documents,
                "top_n": len(documents),
            },
        }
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
            self.endpoint.resolve(self.settings.path),
            self.build_request_body(query, documents),
            retry=self.retry,
            label="rerank",
            cancellation_event=cancellation_event,
        )
        # Go's encoding/json leaves string fields at their zero value for
        # null, so treat null like an omitted code or message.
        code, message = decoded.get("code", ""), decoded.get("message", "")
        code = "" if code is None else code
        message = "" if message is None else message
        if not isinstance(code, str) or not isinstance(message, str):
            raise ValueError("decode response: DashScope code/message must be strings")
        if code:
            raise ValueError(f"DashScope rerank error {code}: {message}")
        output = decoded.get("output")
        if not isinstance(output, dict) or not isinstance(output.get("results"), list):
            raise ValueError("DashScope rerank response is missing a results array")

        results = []
        seen: set[int] = set()
        for item in output["results"]:
            if not isinstance(item, dict):
                raise ValueError("decode response: DashScope result must be an object")
            index = item.get("index")
            score = item.get("relevance_score")
            if (
                type(index) is not int
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
            ):
                raise ValueError(
                    "DashScope rerank result is missing index or relevance_score"
                )
            if index < 0 or index >= len(documents):
                raise ValueError(
                    f"rerank index {index} out of range for {len(documents)} documents"
                )
            if index in seen:
                raise ValueError(f"DashScope rerank returned duplicate index {index}")
            seen.add(index)
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("DashScope rerank score must be finite")
            document = item.get("document", {})
            if document is None:
                # A null Go struct field remains its zero value.
                text = ""
            elif not isinstance(document, dict):
                raise ValueError(
                    "decode response: DashScope document must be an object"
                )
            else:
                text = document.get("text", "")
                text = "" if text is None else text
            if not isinstance(text, str):
                raise ValueError(
                    "decode response: DashScope document text must be a string"
                )
            results.append(ProtocolRerankResult(index, score, text))
        return results
