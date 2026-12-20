"""Model-row mapping and shared rerank runtime adapter."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextvars import copy_context
from dataclasses import dataclass, field
import json
import logging
import math
from threading import Event, Lock, Thread
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from rag_agentic.models.embedding_contracts import (
    EmbeddingImage,
    ImageInputLimits,
    split_batches,
)
from rag_agentic.models.endpoint import RetryPolicy
from rag_agentic.models.protocols.cohere_rerank_client import CohereRerankClient
from rag_agentic.models.protocols.dashscope_rerank_client import DashScopeRerankClient
from rag_agentic.models.protocols.nim_rerank_client import NimRerankClient
from rag_agentic.models.protocols.pinecone_rerank_client import PineconeRerankClient
from rag_agentic.models.protocols.tei_rerank_client import TeiRerankClient
from rag_agentic.models.protocols.tencent_lkeap_rerank_client import (
    DEFAULT_MODEL as LKEAP_DEFAULT_MODEL,
    DEFAULT_REGION as LKEAP_DEFAULT_REGION,
    LkeapRerankClient,
    TencentCloudTC3Auth,
)
from rag_agentic.models.protocols.volcengine_rerank_client import (
    DEFAULT_INSTRUCTION as VOLCENGINE_DEFAULT_INSTRUCTION,
    DEFAULT_REGION as VOLCENGINE_DEFAULT_REGION,
    VolcengineKnowledgeIAMAuth,
    VolcengineKnowledgeRerankClient,
)
from rag_agentic.models.rerank_contracts import (
    DocumentInfo,
    ProtocolRerankResult,
    RankResult,
    RerankSettings,
)
from rag_agentic.models.rerank_transport import new_rerank_http_client
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.security import validate_url_for_ssrf
from rag_agentic.models.usage_observer import run_metered_batch


_request_logger = logging.getLogger(__name__)


def _compact_for_log(value: str, max_chars: int = 120) -> str:
    normalized = " ".join(value.strip().split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars] + "...(truncated)"


def _run_cancellable_batches(
    batches: list[Any],
    max_concurrency: int,
    cancellation_event: Event | None,
    run_batch: Callable[[Any, Event], Any],
) -> list[Any]:
    """Run independent provider batches with Go errgroup cancellation semantics."""
    if cancellation_event is not None and cancellation_event.is_set():
        raise RerankCancelledError("rerank canceled")

    canceled = Event()
    failure_lock = Lock()
    first_batch_failure: BaseException | None = None
    stop_watcher = Event()
    watcher = None
    if cancellation_event is not None:
        watcher = Thread(
            target=_forward_cancellation,
            args=(cancellation_event, canceled, stop_watcher),
            daemon=True,
        )
        watcher.start()

    def execute(batch):
        nonlocal first_batch_failure
        if canceled.is_set():
            raise RerankCancelledError("rerank canceled")
        try:
            return run_batch(batch, canceled)
        except BaseException as exc:
            with failure_lock:
                if first_batch_failure is None:
                    first_batch_failure = exc
                canceled.set()
            raise

    futures = {}
    results: dict[int, Any] = {}
    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        try:
            futures = {
                executor.submit(copy_context().run, execute, batch): index
                for index, batch in enumerate(batches)
            }
            for future in as_completed(futures):
                batch_index = futures[future]
                try:
                    results[batch_index] = future.result()
                except BaseException as exc:
                    with failure_lock:
                        failure = first_batch_failure or exc
                    first_error = (
                        RerankCancelledError("rerank canceled")
                        if cancellation_event is not None
                        and cancellation_event.is_set()
                        else failure
                    )
                    canceled.set()
                    for sibling in futures:
                        sibling.cancel()
                    break

            if first_error is not None:
                wait(futures)
                raise first_error
            if cancellation_event is not None and cancellation_event.is_set():
                canceled.set()
                raise RerankCancelledError("rerank canceled")
        except BaseException:
            canceled.set()
            for future in futures:
                future.cancel()
            wait(futures)
            raise
        finally:
            canceled.set()
            stop_watcher.set()
            if watcher is not None:
                watcher.join()

    return [results[index] for index in range(len(batches))]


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
    app_id: str = ""
    app_secret: str = field(default="", repr=False)


class UnsupportedPythonRerankProtocol(NotImplementedError):
    """Raised while a configured rerank protocol remains on the Go path."""


class RerankCancelledError(RuntimeError):
    """Raised when a caller cancels reranking or a sibling batch fails."""


class ProtocolReranker:
    """Split vendor-limited inputs and normalize/sort their results."""

    def __init__(
        self,
        client: (
            CohereRerankClient
            | DashScopeRerankClient
            | NimRerankClient
            | TeiRerankClient
            | VolcengineKnowledgeRerankClient
            | LkeapRerankClient
            | PineconeRerankClient
        ),
        settings: RerankSettings,
        *,
        model_name: str,
        model_id: str,
        model_accepts_images: bool = False,
    ) -> None:
        self.inner = client
        self.settings = settings
        self._model_name = model_name
        self._model_id = model_id
        accepts_images = getattr(client, "accepts_images", None)
        self._accepts_images = (
            model_accepts_images
            and callable(accepts_images)
            and accepts_images()
            and callable(getattr(client, "rerank_images", None))
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[RankResult]:
        if not documents:
            return []
        if _request_logger.isEnabledFor(logging.DEBUG):
            endpoint = getattr(self.inner, "endpoint", None)
            endpoint_url = getattr(endpoint, "url", "") or getattr(
                endpoint, "base_url", ""
            )
            preview_docs = [
                _compact_for_log(document) for document in documents[:3]
            ]
            _request_logger.debug(
                "rerank request endpoint=%s model=%s query_preview=%r "
                "query_runes=%d documents=%d preview_docs=%s",
                endpoint_url,
                self._model_name,
                _compact_for_log(query),
                len(query),
                len(documents),
                json.dumps(
                    preview_docs, ensure_ascii=False, separators=(",", ":")
                ),
            )
        if cancellation_event is not None and cancellation_event.is_set():
            raise RerankCancelledError("rerank canceled")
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

        concurrency = (
            self.settings.max_concurrency
            if self.settings.max_concurrency > 0
            else 4
        )
        scored = _run_cancellable_batches(
            batches,
            concurrency,
            cancellation_event,
            lambda batch, canceled: run_metered_batch(
                query,
                batch.items,
                0,
                lambda: self.inner.rerank(
                    query, batch.items, cancellation_event=canceled
                ),
            ),
        )

        output = []
        for batch_index in range(len(batches)):
            offset = batches[batch_index].start
            for result in scored[batch_index]:
                item = ProtocolRerankResult(
                    result.index + offset, result.score, result.text
                )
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

    def accepts_images(self) -> bool:
        return self._accepts_images

    def image_limits(self) -> ImageInputLimits:
        return ImageInputLimits(
            max_bytes=self.settings.max_image_bytes,
            mime_types=tuple(self.settings.image_mime_types),
        )

    def rerank_images(
        self,
        query: str,
        images: list[EmbeddingImage],
        *,
        cancellation_event: Event | None = None,
    ) -> list[RankResult]:
        if not self.accepts_images():
            raise ValueError(f"{self._model_name}: rerank model does not accept images")
        if not images:
            return []
        limits = self.image_limits()
        for index, image in enumerate(images):
            try:
                limits.check(image)
            except ValueError as exc:
                raise ValueError(
                    f"{self._model_name} rerank: image {index}: {exc}"
                ) from exc
        batch_size = (
            self.settings.max_image_batch_size
            if self.settings.max_image_batch_size > 0
            else 1
        )
        batches = [
            (start, images[start : start + batch_size])
            for start in range(0, len(images), batch_size)
        ]
        concurrency = (
            self.settings.max_concurrency
            if self.settings.max_concurrency > 0
            else 4
        )
        scored = _run_cancellable_batches(
            batches,
            concurrency,
            cancellation_event,
            lambda batch, canceled: run_metered_batch(
                query,
                (),
                len(batch[1]),
                lambda: self.inner.rerank_images(
                    query, batch[1], cancellation_event=canceled
                ),
            ),
        )

        output = []
        for batch_index in range(len(batches)):
            start = batches[batch_index][0]
            for result in scored[batch_index]:
                item = ProtocolRerankResult(
                    result.index + start, result.score, result.text
                )
                if item.index < 0 or item.index >= len(images):
                    raise ValueError(
                        f"{self._model_name} rerank: index {item.index} out of range "
                        f"for {len(images)} images"
                    )
                output.append(
                    RankResult(
                        index=item.index,
                        document=DocumentInfo(""),
                        relevance_score=self._normalize_score(
                            item.score, self.settings.score_scale
                        ),
                    )
                )
        output.sort(key=lambda result: result.relevance_score, reverse=True)
        return output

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


def _forward_cancellation(source: Event, target: Event, stop: Event) -> None:
    while not stop.is_set():
        if source.wait(0.01):
            target.set()
            return


def create_remote_reranker(
    config: RerankConfig,
    *,
    runtime: ModelRuntime | None = None,
    retry: RetryPolicy | None = None,
) -> Any:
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
            app_id=config.app_id,
            app_secret=config.app_secret,
        )
    )
    if resolved.protocol not in (
        "cohere-rerank",
        "dashscope-rerank",
        "nim-rerank",
        "tei-rerank",
        "volcengine-knowledge-rerank",
        "tencent-lkeap-rerank",
        "pinecone-rerank",
    ):
        raise UnsupportedPythonRerankProtocol(resolved.protocol)
    try:
        validate_url_for_ssrf(resolved.base_url)
    except ValueError as exc:
        raise ValueError(f"base URL SSRF check failed: {exc}") from exc
    resolved.endpoint.client = new_rerank_http_client(
        resolved.settings.request_timeout_seconds
    )
    if resolved.protocol == "volcengine-knowledge-rerank":
        secret_key = config.app_secret.strip() or config.extra_config.get(
            "secret_key", ""
        ).strip()
        if not config.api_key.strip() or not secret_key:
            raise ValueError(
                "access key and secret key are required for Volcengine rerank"
            )
        host = urlsplit(resolved.base_url).netloc.rsplit("@", 1)[-1]
        resolved.endpoint.auth = VolcengineKnowledgeIAMAuth(
            access_key=config.api_key,
            secret_key=secret_key,
            host=host,
            region=(
                config.extra_config.get("region", "").strip()
                or VOLCENGINE_DEFAULT_REGION
            ),
        )
        client = VolcengineKnowledgeRerankClient(
            resolved.endpoint,
            resolved.settings,
            instruction=(
                config.extra_config.get("instruction", "").strip()
                or VOLCENGINE_DEFAULT_INSTRUCTION
            ),
            retry=retry,
        )
    elif resolved.protocol == "tencent-lkeap-rerank":
        secret_key = config.app_secret.strip() or config.extra_config.get(
            "secret_key", ""
        ).strip()
        if not config.api_key.strip() or not secret_key:
            raise ValueError(
                "secret_id and secret_key are required for LKEAP rerank "
                "(set API Key and Secret Key)"
            )
        host = urlsplit(resolved.base_url).netloc.rsplit("@", 1)[-1]
        resolved.endpoint.auth = TencentCloudTC3Auth(
            secret_id=config.api_key,
            secret_key=secret_key,
            host=host,
            region=(
                config.extra_config.get("region", "").strip()
                or LKEAP_DEFAULT_REGION
            ),
        )
        resolved.endpoint.model = (
            resolved.endpoint.model.strip() or LKEAP_DEFAULT_MODEL
        )
        client = LkeapRerankClient(
            resolved.endpoint, resolved.settings, retry=retry
        )
    elif resolved.protocol == "pinecone-rerank":
        client = PineconeRerankClient(
            resolved.endpoint, resolved.settings, retry=retry
        )
    elif resolved.protocol == "dashscope-rerank":
        client = DashScopeRerankClient(
            resolved.endpoint, resolved.settings, retry=retry
        )
    elif resolved.protocol == "nim-rerank":
        client = NimRerankClient(resolved.endpoint, resolved.settings, retry=retry)
    elif resolved.protocol == "tei-rerank":
        client = TeiRerankClient(resolved.endpoint, resolved.settings, retry=retry)
    else:
        client = CohereRerankClient(resolved.endpoint, resolved.settings, retry=retry)
    reranker = ProtocolReranker(
        client,
        resolved.settings,
        model_name=config.model_name,
        model_id=config.model_id,
        model_accepts_images=resolved.accepts_images,
    )
    from rag_agentic.models.chat_debug import get_default_llm_debug_logger

    debug_logger = get_default_llm_debug_logger()
    if debug_logger.enabled:
        from rag_agentic.models.rerank_debug import RerankDebugClient

        reranker = RerankDebugClient(reranker, debug_logger)
    from rag_agentic.models.rerank_langfuse import wrap_langfuse_reranker

    return wrap_langfuse_reranker(reranker)
