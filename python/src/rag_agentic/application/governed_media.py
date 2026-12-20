"""Meter VLM calls against the tenant model governance policy.

Ports the ``modelgov.vision`` boundary from the Go backend. The provider
adapter remains responsible for image transport; this wrapper handles
admission, retry receipts, usage settlement, and output estimation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
import logging
import math
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.application.model_governance import (
    ModelBudgetExceededError,
    ModelGovernancePolicy,
    ModelUnpricedBudgetError,
    ModelUsageEstimate,
    Price,
)
from rag_agentic.models.api import TokenUsage
from rag_agentic.models.chat_langfuse import (
    current_llm_call_metadata,
    current_llm_usage_attribution,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.transcription_contracts import TranscriptionResult
from rag_agentic.models.usage_observer import (
    UsageObserver,
    observe_model_batches,
    observe_model_usage,
)


_logger = logging.getLogger(__name__)


class MediaGovernanceRepository(Protocol):
    """Atomic operations needed to meter a non-chat model invocation."""

    def get_policy(self, tenant_id: int) -> ModelGovernancePolicy: ...

    def reserve_attempt_atomic(self, **kwargs) -> tuple[dict[str, object], str | None]: ...

    def settle_attempt_atomic(self, **kwargs) -> bool: ...


class GovernedVLM:
    """Transparent VLM decorator with one governance receipt per invocation."""

    def __init__(
        self,
        inner: Any,
        repository: MediaGovernanceRepository,
        tenant_id: int,
        model: Mapping[str, Any],
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._inner = inner
        self._repository = repository
        self._tenant_id = tenant_id
        self._model = dict(model)
        self._now = now or (lambda: datetime.now(timezone.utc))

    def get_model_name(self) -> str:
        method = getattr(self._inner, "get_model_name", None)
        return method() if callable(method) else str(self._model.get("name", ""))

    def get_model_id(self) -> str:
        method = getattr(self._inner, "get_model_id", None)
        return method() if callable(method) else str(self._model.get("id", ""))

    def predict(
        self,
        image_bytes: list[bytes],
        prompt: str,
        options: Any = None,
        *,
        cancellation_event=None,
    ) -> str:
        return self.predict_with_options(
            image_bytes,
            prompt,
            options,
            cancellation_event=cancellation_event,
        )

    def predict_with_options(
        self,
        image_bytes: list[bytes],
        prompt: str,
        options: Any = None,
        *,
        cancellation_event=None,
    ) -> str:
        input_tokens = _text_tokens(prompt) + 1024 * len(image_bytes)
        from rag_agentic.models.vlm_runtime import vlm_output_limit

        output_budget = vlm_output_limit(self._inner, options)

        def invoke():
            return self._inner.predict_with_options(
                image_bytes,
                prompt,
                options,
                cancellation_event=cancellation_event,
            )

        return _measure_media(
            self._repository,
            self._tenant_id,
            self._model,
            "vlm",
            input_tokens,
            output_budget,
            invoke,
            _estimated_vlm_usage,
            self._now,
        )


class GovernedASR:
    """Transparent speech transcriber decorator with audio-time settlement."""

    def __init__(
        self,
        inner: Any,
        repository: MediaGovernanceRepository,
        tenant_id: int,
        model: Mapping[str, Any],
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._inner = inner
        self._repository = repository
        self._tenant_id = tenant_id
        self._model = dict(model)
        self._now = now or (lambda: datetime.now(timezone.utc))

    def get_model_name(self) -> str:
        method = getattr(self._inner, "get_model_name", None)
        return method() if callable(method) else str(self._model.get("name", ""))

    def get_model_id(self) -> str:
        method = getattr(self._inner, "get_model_id", None)
        return method() if callable(method) else str(self._model.get("id", ""))

    def transcribe(
        self,
        audio: bytes,
        file_name: str,
        *,
        cancellation_event=None,
    ) -> TranscriptionResult | None:
        def invoke():
            return self._inner.transcribe(
                audio, file_name, cancellation_event=cancellation_event
            )

        return _measure_media(
            self._repository,
            self._tenant_id,
            self._model,
            "asr",
            0,
            0,
            invoke,
            _reported_audio_usage,
            self._now,
        )


class GovernedEmbedder:
    """Meter embedding provider requests after provider batch limits apply."""

    def __init__(self, inner, repository, tenant_id, model, *, now=None):
        self._inner = inner
        self._repository = repository
        self._tenant_id = tenant_id
        self._model = dict(model)
        self._now = now or (lambda: datetime.now(timezone.utc))

    def _meter(self, query, texts, images, send):
        return _measure_media(
            self._repository,
            self._tenant_id,
            self._model,
            "embedding",
            _text_tokens(query, *texts) + 1024 * images,
            0,
            send,
            _estimated_input_usage,
            self._now,
        )

    def embed(self, text, *, cancellation_event=None):
        with observe_model_batches(self._meter):
            return self._inner.embed(text, cancellation_event=cancellation_event)

    def batch_embed(self, texts, *, cancellation_event=None):
        with observe_model_batches(self._meter):
            return self._inner.batch_embed(texts, cancellation_event=cancellation_event)

    def batch_embed_with_pool(self, texts, *, cancellation_event=None, model=None):
        method = getattr(self._inner, "batch_embed_with_pool", None)
        if not callable(method):
            return self.batch_embed(texts, cancellation_event=cancellation_event)
        with observe_model_batches(self._meter):
            return method(texts, cancellation_event=cancellation_event)

    def batch_embed_images(self, images, *, cancellation_event=None):
        method = getattr(self._inner, "batch_embed_images", None)
        if not callable(method):
            raise NotImplementedError("embedding model does not support image inputs")
        with observe_model_batches(self._meter):
            return method(images, cancellation_event=cancellation_event)

    def accepts_images(self):
        method = getattr(self._inner, "accepts_images", None)
        return bool(method()) if callable(method) else False

    def image_limits(self):
        method = getattr(self._inner, "image_limits", None)
        return method() if callable(method) else None

    def get_model_name(self):
        method = getattr(self._inner, "get_model_name", None)
        return method() if callable(method) else str(self._model.get("name", ""))

    def get_model_id(self):
        method = getattr(self._inner, "get_model_id", None)
        return method() if callable(method) else str(self._model.get("id", ""))

    def get_dimensions(self):
        method = getattr(self._inner, "get_dimensions", None)
        return method() if callable(method) else 0

    def __getattr__(self, name):
        return getattr(self._inner, name)


class GovernedReranker:
    """Meter each text or image request issued by a reranker batch worker."""

    def __init__(self, inner, repository, tenant_id, model, *, now=None):
        self._inner = inner
        self._repository = repository
        self._tenant_id = tenant_id
        self._model = dict(model)
        self._now = now or (lambda: datetime.now(timezone.utc))

    def _meter(self, query, texts, images, send):
        return _measure_media(
            self._repository,
            self._tenant_id,
            self._model,
            "rerank",
            _text_tokens(query, *texts) + 1024 * images,
            0,
            send,
            _estimated_input_usage,
            self._now,
        )

    def rerank(self, query, documents, *, cancellation_event=None):
        with observe_model_batches(self._meter):
            return self._inner.rerank(
                query, documents, cancellation_event=cancellation_event
            )

    def rerank_images(self, query, images, *, cancellation_event=None):
        method = getattr(self._inner, "rerank_images", None)
        if not callable(method):
            raise NotImplementedError("rerank model does not support image inputs")
        with observe_model_batches(self._meter):
            return method(query, images, cancellation_event=cancellation_event)

    def accepts_images(self):
        method = getattr(self._inner, "accepts_images", None)
        return bool(method()) if callable(method) else False

    def image_limits(self):
        method = getattr(self._inner, "image_limits", None)
        return method() if callable(method) else None

    def max_passage_runes(self, query):
        method = getattr(self._inner, "max_passage_runes", None)
        return method(query) if callable(method) else 0

    def get_model_name(self):
        method = getattr(self._inner, "get_model_name", None)
        return method() if callable(method) else str(self._model.get("name", ""))

    def get_model_id(self):
        method = getattr(self._inner, "get_model_id", None)
        return method() if callable(method) else str(self._model.get("id", ""))

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _measure_media(
    repository: MediaGovernanceRepository,
    tenant_id: int,
    record: Mapping[str, Any],
    kind: str,
    input_tokens: int,
    output_budget: int,
    invoke: Callable[[], Any],
    fallback_usage: Callable[[Any, int], tuple[ModelUsageEstimate, int, str]],
    clock: Callable[[], datetime],
) -> Any:
    policy = repository.get_policy(tenant_id)
    model_id = str(record.get("id", ""))
    provider = _provider(record)
    price = policy.prices.get(model_id)
    if price is None:
        price = _catalog_price(record, provider, kind)
    reserve_usage = ModelUsageEstimate(
        input_tokens=input_tokens,
        output_tokens=output_budget,
        total_tokens=input_tokens + output_budget,
    )
    reserved_tokens = reserve_usage.total_tokens
    reserved_micros = price.cost_micros(reserve_usage, reserve=True)
    call_id = str(uuid4())
    dimensions = {"kind": kind, "model": model_id, "source": str(record.get("source", ""))}
    started = clock().astimezone(timezone.utc)
    session_id, principal_type, principal_id = current_llm_usage_attribution()
    purpose, _ = current_llm_call_metadata()
    event_base = {
        "tenant_id": tenant_id,
        "call_id": call_id,
        "started_ms": int(started.timestamp() * 1000),
        "day": started.date().isoformat(),
        "model_id": model_id,
        "primary_id": model_id,
        "model_name": str(record.get("name", "")),
        "provider": provider,
        "kind": kind,
        "trigger_reason": "",
        "source": str(record.get("source", "")),
        "purpose": purpose,
        "principal": f"{principal_type}:{principal_id}" if principal_type and principal_id else "",
        "api_key_id": "",
        "channel_id": "",
        "agent_id": "",
        "session_id": session_id,
        "kb_id": "",
        "document_id": "",
        "data_source_id": "",
        "task_id": "",
        "automation_id": "",
        "currency": price.currency,
        "price": json.dumps(price.to_dict(), separators=(",", ":")),
    }

    class AttemptObserver(UsageObserver):
        def __init__(self) -> None:
            self.attempt = 0
            self.measured = TokenUsage()
            self.current: dict[str, object] | None = None
            self.started_at = started
            self._reserve("", initial=True)

        def observe(self, usage: TokenUsage) -> None:
            self.measured.accumulate(usage)

        def retry(self, error: BaseException) -> None:
            if self.current is None:
                raise error
            self._settle(error)
            self.measured = TokenUsage()
            self._reserve(_failure_reason(error), initial=False)

        def _reserve(self, reason: str, *, initial: bool) -> None:
            self.attempt += 1
            now = clock().astimezone(timezone.utc)
            event = {
                **event_base,
                "id": str(uuid4()),
                "started_ms": int(now.timestamp() * 1000),
                "day": now.date().isoformat(),
                "duration_ms": 0,
                "attempt": self.attempt,
                "trigger_reason": "" if initial else reason,
                "status": "pending",
                "reason": "",
                "quality": "unknown",
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cache_read": 0,
                "cache_write": 0,
                "cost_micros": 0,
                "audio_ms": 0,
                "reserved_tokens": 0,
                "reserved_micros": 0,
            }
            admitted, rejection = repository.reserve_attempt_atomic(
                event=event,
                dimensions=dimensions,
                reserved_tokens=reserved_tokens,
                reserved_micros=reserved_micros,
            )
            if rejection:
                if rejection == "unpriced":
                    raise ModelUnpricedBudgetError(
                        "model price unavailable for enforced budget"
                    )
                raise ModelBudgetExceededError("model budget exceeded")
            self.current = admitted
            self.started_at = now

        def _settle(self, failure: BaseException | None, result: Any = None) -> None:
            if self.current is None:
                return
            usage = self.measured
            in_tokens = min((1 << 31) - 1, max(0, usage.prompt_tokens))
            out_tokens = min((1 << 31) - 1, max(0, usage.completion_tokens))
            total = max(in_tokens + out_tokens, min((1 << 31) - 1, max(0, usage.total_tokens)))
            quality = "reported" if total > 0 else "unknown"
            audio_ms = 0
            if quality == "unknown" and failure is None:
                estimated, audio_ms, quality = fallback_usage(result, input_tokens)
                in_tokens = estimated.input_tokens
                out_tokens = estimated.output_tokens
                total = estimated.total_tokens
            measured = ModelUsageEstimate(
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                total_tokens=total,
                cache_read_tokens=min(in_tokens, max(0, usage.cache_read_tokens, usage.cached_tokens)),
                cache_write_tokens=min(max(0, in_tokens - usage.cache_read_tokens), max(0, usage.cache_write_tokens)),
            )
            cost_micros = price.cost_micros(measured) if quality != "unknown" else 0
            reason = _failure_reason(failure) if failure is not None else ""
            settled_tokens = total
            settled_micros = cost_micros
            if quality == "unknown" and reason not in {"rate_limit", "http", "server"}:
                settled_tokens, settled_micros = reserved_tokens, reserved_micros
            finished = clock().astimezone(timezone.utc)
            try:
                repository.settle_attempt_atomic(
                    tenant_id=tenant_id,
                    event_id=str(self.current["id"]),
                    updates={
                        "status": "success" if failure is None else "failed",
                        "reason": reason,
                        "duration_ms": max(0, int((finished - self.started_at).total_seconds() * 1000)),
                        "quality": quality,
                        "input_tokens": in_tokens,
                        "output_tokens": out_tokens,
                        "total_tokens": total,
                        "cache_read": measured.cache_read_tokens,
                        "cache_write": measured.cache_write_tokens,
                        "cost_micros": cost_micros,
                        "audio_ms": audio_ms,
                    },
                    day=str(self.current["day"]),
                    currency=price.currency,
                    dimensions=dimensions,
                    token_delta=settled_tokens - reserved_tokens,
                    micros_delta=settled_micros - reserved_micros,
                    started_ms=int(self.current["started_ms"]),
                    now_ms=int(finished.timestamp() * 1000),
                )
            except Exception:
                _logger.exception("VLM model usage settlement failed event_id=%s", self.current["id"])
            self.current = None

    observer = AttemptObserver()
    try:
        with observe_model_usage(observer):
            result = invoke()
        observer._settle(None, result)
        return result
    except BaseException as exc:
        observer._settle(exc)
        raise


def _estimated_vlm_usage(result: Any, input_tokens: int) -> tuple[ModelUsageEstimate, int, str]:
    output_tokens = _text_tokens(str(result))
    return (
        ModelUsageEstimate(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
        0,
        "estimated",
    )


def _estimated_input_usage(
    _result: Any, input_tokens: int
) -> tuple[ModelUsageEstimate, int, str]:
    return ModelUsageEstimate(input_tokens=input_tokens, total_tokens=input_tokens), 0, "estimated"


def _reported_audio_usage(
    result: TranscriptionResult | None, _input_tokens: int
) -> tuple[ModelUsageEstimate, int, str]:
    if result is None:
        return ModelUsageEstimate(), 0, "unknown"
    seconds = result.duration
    if seconds <= 0 and result.segments:
        seconds = result.segments[-1].end
    if seconds <= 0 or math.isnan(seconds) or math.isinf(seconds):
        return ModelUsageEstimate(), 0, "unknown"
    return ModelUsageEstimate(), math.floor(seconds * 1000 + 0.5), "reported"


def _catalog_price(record: Mapping[str, Any], provider: str, kind: str) -> Price:
    if str(record.get("source", "")).casefold() == "local":
        return Price(currency="")
    parameters = record.get("parameters")
    if not isinstance(parameters, Mapping):
        return Price(currency="")
    try:
        runtime = ModelRuntime()
        if kind in {"embedding", "rerank"}:
            cost = runtime.find_model_cost(
                provider,
                str(record.get("name", "")),
                str(record.get("type", "")),
            )
        else:
            cost = runtime.resolve(
                ModelRef(
                    provider=provider,
                    model=str(record.get("name", "")),
                    base_url=str(parameters.get("base_url", "")),
                    model_type=str(record.get("type", "VLLM")),
                    extra=parameters.get("extra_config") or {},
                    override=parameters.get("spec"),
                )
            ).cost
    except Exception:
        return Price(currency="")
    if cost is None or not (cost.input > 0 or cost.output > 0):
        return Price(currency="")
    return Price(
        currency=cost.currency.upper() or "USD",
        input=cost.input,
        output=cost.output,
        cache_read=cost.cache_read,
        cache_write=cost.cache_write,
    )


def _provider(record: Mapping[str, Any]) -> str:
    parameters = record.get("parameters")
    value = parameters.get("provider", "") if isinstance(parameters, Mapping) else ""
    return "local" if str(record.get("source", "")).casefold() == "local" else str(value)


def _text_tokens(*values: str) -> int:
    return sum((len(value.encode("utf-8")) + len(value) + 6) // 7 for value in values)


def _failure_reason(error: BaseException | None) -> str:
    if error is None:
        return ""
    from concurrent.futures import CancelledError

    from rag_agentic.models.endpoint import HTTPError, TransportError

    if isinstance(error, CancelledError):
        return "cancelled"
    if isinstance(error, HTTPError):
        if error.status == 429:
            return "rate_limit"
        if error.status == 408:
            return "timeout"
        if 500 <= error.status < 600:
            return "server"
        return "http"
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, TransportError):
        return "transport"
    if isinstance(error, EOFError):
        return "early_eof"
    if isinstance(error, OSError):
        return "transport"
    return "error"


__all__ = [
    "GovernedASR",
    "GovernedEmbedder",
    "GovernedReranker",
    "GovernedVLM",
    "MediaGovernanceRepository",
]
