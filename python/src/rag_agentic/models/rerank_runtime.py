"""Model-row mapping and shared rerank runtime adapter."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from rag_agentic.models.embedding_contracts import split_batches
from rag_agentic.models.endpoint import RetryPolicy
from rag_agentic.models.protocols.cohere_rerank_client import CohereRerankClient
from rag_agentic.models.protocols.dashscope_rerank_client import DashScopeRerankClient
from rag_agentic.models.rerank_contracts import (
    DocumentInfo,
    ProtocolRerankResult,
    RankResult,
    RerankSettings,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.security import validate_url_for_ssrf


@dataclass
class RerankConfig:
    source: str = ""
    base_url: str = ""
    model_name: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    provider: str = ""
    spec: Mapping[str, Any] | None = None
    extra_config: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict, repr=False)


class UnsupportedPythonRerankProtocol(NotImplementedError):
    """Raised while a configured rerank protocol remains on the Go path."""


class ProtocolReranker:
    """Split vendor-limited inputs and normalize/sort their results."""

    def __init__(
        self,
        client: CohereRerankClient | DashScopeRerankClient,
        settings: RerankSettings,
        *,
        model_name: str,
        model_id: str,
    ) -> None:
        self.inner = client
        self.settings = settings
        self._model_name = model_name
        self._model_id = model_id

    def rerank(self, query: str, documents: list[str]) -> list[RankResult]:
        if not documents:
            return []
        query_length = len(query)
        if (
            self.settings.max_query_chars > 0
            and query_length > self.settings.max_query_chars
        ):
            raise ValueError(
                f"{self._model_name} rerank: query is {query_length} characters; "
                f"the limit is {self.settings.max_query_chars}"
            )
        try:
            batches = split_batches(
                documents,
                fixed_runes=query_length,
                limits=self.settings.batch_limits(),
            )
        except ValueError as exc:
            raise ValueError(f"{self._model_name} rerank: {exc}") from exc

        concurrency = self.settings.max_concurrency or 4
        scored: dict[int, list[ProtocolRerankResult]] = {}
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(self.inner.rerank, query, batch.items): (
                    index,
                    batch.start,
                )
                for index, batch in enumerate(batches)
            }
            try:
                for future in as_completed(futures):
                    batch_index, offset = futures[future]
                    results = future.result()
                    scored[batch_index] = [
                        ProtocolRerankResult(item.index + offset, item.score, item.text)
                        for item in results
                    ]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

        output = []
        for batch_index in range(len(batches)):
            for item in scored[batch_index]:
                if item.index < 0 or item.index >= len(documents):
                    raise ValueError(
                        f"{self._model_name} rerank: index {item.index} out of range "
                        f"for {len(documents)} documents"
                    )
                text = item.text or documents[item.index]
                output.append(
                    RankResult(
                        index=item.index,
                        document=DocumentInfo(text),
                        relevance_score=self._normalize_score(
                            item.score, self.settings.score_scale
                        ),
                    )
                )
        output.sort(key=lambda result: result.relevance_score, reverse=True)
        return output

    def get_model_name(self) -> str:
        return self._model_name

    def get_model_id(self) -> str:
        return self._model_id

    def max_passage_runes(self, query: str) -> int:
        limit = self.settings.max_document_chars
        if self.settings.max_request_chars > 0:
            room = max(self.settings.max_request_chars - len(query), 1)
            if limit <= 0 or room < limit:
                limit = room
        return max(limit, 0)

    @staticmethod
    def _normalize_score(score: float, scale: str) -> float:
        if scale != "logit":
            return score
        if score >= 0:
            return 1.0 / (1.0 + math.exp(-score))
        exp_score = math.exp(score)
        return exp_score / (1.0 + exp_score)


def create_remote_reranker(
    config: RerankConfig,
    *,
    runtime: ModelRuntime | None = None,
    retry: RetryPolicy | None = None,
) -> ProtocolReranker:
    """Create the Python implementation for a supported rerank model row."""
    if config.source.lower() != "remote":
        raise ValueError(f"unsupported reranker source: {config.source}")
    if not config.model_name.strip():
        raise ValueError("model name is required")
    runtime = runtime or ModelRuntime()
    resolved = runtime.resolve_rerank(
        ModelRef(
            provider=config.provider,
            model=config.model_name,
            base_url=config.base_url,
            api_key=config.api_key,
            model_id=config.model_id,
            extra=config.extra_config,
            custom_headers=config.custom_headers,
            override=config.spec,
        )
    )
    if resolved.protocol not in ("cohere-rerank", "dashscope-rerank"):
        raise UnsupportedPythonRerankProtocol(resolved.protocol)
    try:
        validate_url_for_ssrf(resolved.base_url)
    except ValueError as exc:
        raise ValueError(f"base URL SSRF check failed: {exc}") from exc
    if resolved.protocol == "dashscope-rerank":
        client = DashScopeRerankClient(
            resolved.endpoint, resolved.settings, retry=retry
        )
    else:
        client = CohereRerankClient(resolved.endpoint, resolved.settings, retry=retry)
    return ProtocolReranker(
        client,
        resolved.settings,
        model_name=config.model_name,
        model_id=config.model_id,
    )
