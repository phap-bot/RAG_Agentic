"""Execute one non-streaming knowledge chat completion.

This ports Tencent/WeKnora's Go model-call boundary from
``PluginChatCompletion`` and ``prepareChatModel`` (see the repository
LICENSE). Prompt construction remains in ``chat_prompt`` and retrieval
citation expansion remains with the retrieval pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from threading import Event, Timer
from typing import Any, Callable, Protocol
from uuid import uuid4

from rag_agentic.models.api import (
    ChatResponse,
    Message,
    Options,
    TokenUsage,
    sanitize_reasoning_effort,
)
from rag_agentic.models.chat_langfuse import llm_call_metadata, llm_usage_attribution
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.models.http_transport import HTTPError
from rag_agentic.models.endpoint import TransportError
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.usage_observer import observe_model_usage
from rag_agentic.application.model_governance import (
    ModelBudgetExceededError,
    ModelCircuitOpenError,
    ModelGovernancePolicy,
    ModelPolicyRevisionConflictError,
    ModelRouteConflictError,
    ModelUnpricedBudgetError,
    ModelUsageEstimate,
    Price,
    Route,
    can_retry_chat_route,
    chat_model_fits_context,
    select_chat_route,
)


_logger = logging.getLogger(__name__)
_KNOWLEDGE_QA_PURPOSE = "knowledge_qa"


class ChatClient(Protocol):
    """Synchronous protocol-neutral chat client used by the application."""

    def chat(
        self,
        messages: Sequence[Message],
        options: Options,
        *,
        cancellation_event: Event | None = None,
    ) -> ChatResponse: ...


class ChatModelService(Protocol):
    """Application boundary that resolves a tenant-scoped chat model."""

    def get_chat_model(self, tenant_id: int, model_id: str) -> ChatClient: ...


class ModelGovernanceAttemptRepository(Protocol):
    """Atomic policy and usage ledger operations required by governed chat."""

    def get_policy(self, tenant_id: int) -> ModelGovernancePolicy: ...

    def reserve_attempt_atomic(self, **kwargs) -> tuple[dict[str, object], str | None]: ...

    def settle_attempt_atomic(self, **kwargs) -> bool: ...


@dataclass(frozen=True, slots=True)
class ChatCompletionConfig:
    """The SummaryConfig fields consumed by Go's chat model preparation."""

    temperature: float = 0.0
    top_p: float = 0.0
    seed: int = 0
    max_tokens: int = 0
    max_completion_tokens: int = 0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    thinking: bool | None = None
    reasoning_effort: str = ""


@dataclass(frozen=True, slots=True)
class ChatRouteRequestProfile:
    """Request facts that govern chat backup eligibility and token holds."""

    estimated_input_tokens: int
    has_images: bool
    opaque_provider_state: bool


def _estimated_text_tokens(*values: str) -> int:
    """Use Go model governance's UTF-8 plus rune-count approximation."""
    return sum(
        (len(value.encode("utf-8")) + len(value) + 6) // 7 for value in values
    )


def _raw_format_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def profile_chat_route_request(
    messages: Sequence[Message], options: Options | None
) -> ChatRouteRequestProfile:
    """Port Go's request token, image and opaque-state scan for route planning."""
    input_tokens = 0
    has_images = False
    opaque = False
    for message in messages:
        input_tokens += 4 + _estimated_text_tokens(
            message.content,
            message.reasoning_content,
            message.name,
            message.tool_call_id,
        )
        input_tokens += 1024 * len(message.images)
        has_images = has_images or bool(message.images)
        opaque = opaque or bool(message.reasoning_signature or message.reasoning_metadata)
        for part in message.multi_content:
            input_tokens += _estimated_text_tokens(part.text)
            if part.image_url is not None or part.type == "image_url":
                has_images = True
                input_tokens += 1024
        for call in message.tool_calls:
            opaque = opaque or bool(call.provider_metadata)
            input_tokens += _estimated_text_tokens(
                call.function.arguments,
                call.function.name,
            )

    if options is not None:
        input_tokens += _estimated_text_tokens(
            options.runtime_notice,
            _raw_format_text(options.format),
        )
        for tool in options.tools:
            input_tokens += _estimated_text_tokens(
                tool.function.name,
                tool.function.description,
                _raw_format_text(tool.function.parameters),
            )
    return ChatRouteRequestProfile(input_tokens, has_images, opaque)


@dataclass(frozen=True, slots=True)
class _ChatTarget:
    record: Mapping[str, Any]
    provider: str
    accepts_images: bool
    context_window: int
    max_output_tokens: int
    price: Price
    replay_key: str


def _model_parameters(record: Mapping[str, Any]) -> Mapping[str, Any]:
    value = record.get("parameters")
    return value if isinstance(value, Mapping) else {}


def _model_replay_key(tenant_id: int, record: Mapping[str, Any]) -> str:
    """Match Go's stable issuer key without including credentials or URL secrets."""
    parameters = _model_parameters(record)
    model_id = str(record.get("id", ""))
    identity = [
        tenant_id,
        model_id,
        str(record.get("name", "")),
        str(record.get("source", "")),
        str(parameters.get("provider", "")),
        str(parameters.get("base_url", "")),
    ]
    payload = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
    payload = (
        payload.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest() + ":" + model_id


def chat_replay_route(
    policy: ModelGovernancePolicy,
    *,
    tenant_id: int,
    primary_record: Mapping[str, Any],
    primary_model_id: str,
    messages: Sequence[Message],
    shared_model: bool,
    fixed_model: bool,
) -> tuple[Route | None, tuple[str, ...], int, str, str]:
    """Pin opaque continuation state to its issuer's ordered route backup."""
    source = "shared" if shared_model else "chat"
    route = select_chat_route(
        policy, primary_model_id, source=source, fixed_model=fixed_model
    )
    primary_key = _model_replay_key(tenant_id, primary_record)
    issuer = ""
    for message in messages:
        opaque = bool(message.reasoning_signature or message.reasoning_metadata)
        opaque = opaque or any(call.provider_metadata for call in message.tool_calls)
        if not opaque:
            continue
        key = message.replay_model_key or primary_key
        if issuer and issuer != key:
            raise ModelRouteConflictError("model route changed")
        issuer = key
    if not issuer or issuer == primary_key:
        return route, route.backups if route is not None else (), 0, "", ""
    if route is None:
        raise ModelRouteConflictError("model route changed")
    _, separator, model_id = issuer.partition(":")
    if not separator or not model_id:
        raise ModelRouteConflictError("model route changed")
    try:
        backup_index = route.backups.index(model_id)
    except ValueError as exc:
        raise ModelRouteConflictError("model route changed") from exc
    return (
        route,
        route.backups[: backup_index + 1],
        backup_index + 1,
        "continuation",
        issuer,
    )


def _positive_int(value: object) -> int:
    return value if type(value) is int and value > 0 else 0


def _resolve_chat_target(
    record: Mapping[str, Any],
    policy: ModelGovernancePolicy,
    runtime: ModelRuntime,
    tenant_id: int,
) -> _ChatTarget:
    model_id = str(record.get("id", ""))
    parameters = _model_parameters(record)
    provider = str(parameters.get("provider", "")).casefold()
    context_window = _positive_int(parameters.get("context_window"))
    max_output = _positive_int(parameters.get("max_output_tokens"))
    accepts_images = parameters.get("supports_vision") is True
    catalog_price = Price(currency="")
    if str(record.get("source", "")).casefold() != "local":
        try:
            resolved = runtime.resolve(
                ModelRef(
                    provider=provider,
                    model=str(record.get("name", "")),
                    base_url=str(parameters.get("base_url", "")),
                    api_key=str(parameters.get("api_key", "")),
                    model_id=model_id,
                    extra=parameters.get("extra_config", {})
                    if isinstance(parameters.get("extra_config", {}), Mapping)
                    else {},
                    custom_headers=parameters.get("custom_headers", {})
                    if isinstance(parameters.get("custom_headers", {}), Mapping)
                    else {},
                    override=parameters.get("spec")
                    if isinstance(parameters.get("spec"), Mapping)
                    else None,
                    model_type=str(record.get("type", "")),
                    app_id=str(parameters.get("app_id", "")),
                    app_secret=str(parameters.get("app_secret", "")),
                )
            )
        except Exception:
            resolved = None
        if resolved is not None:
            provider = resolved.provider
            context_window = context_window or resolved.context_window
            max_output = max_output or resolved.max_output_tokens
            accepts_images = accepts_images or "image" in resolved.input
            if resolved.cost is not None:
                currency = resolved.cost.currency.upper() or "USD"
                catalog_price = Price(
                    currency=currency,
                    input=resolved.cost.input,
                    output=resolved.cost.output,
                    cache_read=resolved.cost.cache_read,
                    cache_write=resolved.cost.cache_write,
                )
    return _ChatTarget(
        record=record,
        provider=provider or ("local" if str(record.get("source", "")).casefold() == "local" else ""),
        accepts_images=accepts_images,
        context_window=context_window,
        max_output_tokens=max_output,
        price=policy.prices.get(model_id, catalog_price),
        replay_key=_model_replay_key(tenant_id, record),
    )


def _has_provider_state(response: ChatResponse) -> bool:
    return bool(response.reasoning_signature or response.reasoning_metadata) or any(
        call.provider_metadata for call in response.tool_calls
    )


def _request_output_budget(options: Options, target: _ChatTarget) -> int:
    return options.completion_budget() or target.max_output_tokens or 4096


def _chat_failure_reason(error: BaseException) -> str:
    if isinstance(error, CancelledError):
        return "cancelled"
    if isinstance(error, ModelCircuitOpenError):
        return "circuit"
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


def _reported_chat_usage(response: ChatResponse, input_tokens: int) -> tuple[str, int, int, int, int, int]:
    raw = response.usage
    limit = (1 << 31) - 1
    input_count = min(limit, max(0, raw.prompt_tokens))
    output_count = min(limit, max(0, raw.completion_tokens))
    cache_read = min(input_count, max(0, raw.cache_read_tokens, raw.cached_tokens))
    cache_write = min(input_count - cache_read, max(0, raw.cache_write_tokens))
    total = max(input_count + output_count, min(limit, max(0, raw.total_tokens)))
    if total > 0:
        return "reported", input_count, output_count, total, cache_read, cache_write
    output = _estimated_text_tokens(response.content, response.reasoning_content)
    output += sum(
        _estimated_text_tokens(call.function.name, call.function.arguments)
        for call in response.tool_calls
    )
    return "estimated", input_tokens, output, input_tokens + output, 0, 0


def _usage_event(
    *,
    event_id: str,
    call_id: str,
    tenant_id: int,
    primary_id: str,
    target: _ChatTarget,
    purpose: str,
    session_id: str,
    source: str,
    attempt: int,
    trigger_reason: str,
    now: datetime,
) -> dict[str, object]:
    record = target.record
    return {
        "id": event_id,
        "tenant_id": tenant_id,
        "call_id": call_id,
        "started_ms": int(now.timestamp() * 1000),
        "day": now.date().isoformat(),
        "duration_ms": 0,
        "model_id": str(record.get("id", "")),
        "primary_id": primary_id,
        "model_name": str(record.get("name", "")),
        "provider": target.provider,
        "kind": "chat",
        "attempt": attempt,
        "trigger_reason": trigger_reason,
        "status": "pending",
        "reason": "",
        "source": source,
        "purpose": purpose,
        "principal": "",
        "api_key_id": "",
        "channel_id": "",
        "agent_id": "",
        "session_id": session_id,
        "kb_id": "",
        "document_id": "",
        "data_source_id": "",
        "task_id": "",
        "automation_id": "",
        "quality": "unknown",
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cache_read": 0,
        "cache_write": 0,
        "cost_micros": 0,
        "audio_ms": 0,
        "currency": target.price.currency,
        "price": json.dumps(target.price.to_dict(), separators=(",", ":")),
        "reserved_tokens": 0,
        "reserved_micros": 0,
    }


def _settle_governed_chat_attempt(
    repository: ModelGovernanceAttemptRepository,
    *,
    tenant_id: int,
    event: Mapping[str, object],
    target: _ChatTarget,
    dimensions: Mapping[str, str],
    reserved_tokens: int,
    reserved_micros: int,
    started: datetime,
    route: Route | None,
    input_tokens: int,
    response: ChatResponse | None,
    failure: BaseException | None,
    observed_usage: TokenUsage | None,
    clock: Callable[[], datetime],
) -> None:
    """Settle one provider attempt, including attempts ended by an inner retry."""
    usage_response = response
    if (
        usage_response is None
        and observed_usage is not None
        and max(0, observed_usage.prompt_tokens)
        + max(0, observed_usage.completion_tokens, observed_usage.total_tokens)
        > 0
    ):
        usage_response = ChatResponse(usage=observed_usage)

    if usage_response is None:
        quality = "unknown"
        input_count = output_count = total = cache_read = cache_write = cost_micros = 0
    else:
        quality, input_count, output_count, total, cache_read, cache_write = (
            _reported_chat_usage(usage_response, input_tokens)
        )
        cost_micros = (
            target.price.cost_micros(
                ModelUsageEstimate(
                    input_tokens=input_count,
                    output_tokens=output_count,
                    total_tokens=total,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                )
            )
            if quality != "unknown" or (response is not None and target.price.per_call > 0)
            else 0
        )
    reason = _chat_failure_reason(failure) if failure is not None else ""
    settled_tokens, settled_micros = total, cost_micros
    if quality == "unknown" and reason not in {"rate_limit", "http", "server"}:
        settled_tokens, settled_micros = reserved_tokens, reserved_micros
    finished = clock().astimezone(timezone.utc)
    try:
        repository.settle_attempt_atomic(
            tenant_id=tenant_id,
            event_id=str(event["id"]),
            updates={
                "status": "success" if failure is None else "failed",
                "reason": reason,
                "duration_ms": max(0, int((finished - started).total_seconds() * 1000)),
                "quality": quality,
                "input_tokens": input_count,
                "output_tokens": output_count,
                "total_tokens": total,
                "cache_read": cache_read,
                "cache_write": cache_write,
                "cost_micros": cost_micros,
                "audio_ms": 0,
            },
            day=str(event["day"]),
            currency=target.price.currency,
            dimensions=dimensions,
            token_delta=settled_tokens - reserved_tokens,
            micros_delta=settled_micros - reserved_micros,
            started_ms=int(event["started_ms"]),
            circuit_threshold=route.threshold if route is not None else 0,
            circuit_cooldown=route.cooldown if route is not None else 0,
            now_ms=int(finished.timestamp() * 1000),
        )
    except Exception:
        _logger.exception("model usage settlement failed event_id=%s", event["id"])


def build_chat_options(config: ChatCompletionConfig, session_id: str) -> Options:
    """Map persisted chat settings onto the provider-neutral request contract."""
    return Options(
        temperature=config.temperature,
        top_p=config.top_p,
        seed=config.seed,
        max_tokens=config.max_tokens,
        max_completion_tokens=config.max_completion_tokens,
        frequency_penalty=config.frequency_penalty,
        presence_penalty=config.presence_penalty,
        thinking=config.thinking,
        reasoning_effort=sanitize_reasoning_effort(
            config.reasoning_effort, "session summary config"
        ),
        prompt_cache_key=session_id,
    )


def prompt_prefix_fingerprint(messages: Sequence[Message], options: Options) -> str:
    """Hash leading system messages and tool schema, excluding turn content.

    The serialized shape and NUL-delimited SHA-256 prefix match Go's
    ``PromptPrefixFingerprint`` / ``FingerprintPromptPrefix`` contract.
    """
    system: list[dict] = []
    for message in messages:
        if message.role != "system":
            break
        system.append(message.to_wire())
    stable_prefix: dict[str, object] = {}
    if system:
        stable_prefix["system"] = system
    if options.tools:
        stable_prefix["tools"] = [tool.to_wire() for tool in options.tools]
    payload = json.dumps(
        stable_prefix,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # encoding/json escapes these characters even when HTML escaping is not
    # semantically required. Keep hashes stable for ordinary prompt text.
    payload = (
        payload.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    return hashlib.sha256((payload + "\0").encode("utf-8")).hexdigest()[:16]


def _with_model_context_protocol(
    messages: Sequence[Message], registry: ModelContextRegistry
) -> list[Message]:
    prepared = deepcopy(list(messages))
    if (
        prepared
        and prepared[0].role == "system"
        and "## Source handling protocol (system-owned)" not in prepared[0].content
    ):
        prepared[0].content = (
            prepared[0].content.rstrip(" \t\r\n") + registry.protocol_prompt()
        )
    return prepared


def encode_model_messages(
    messages: Sequence[Message], registry: ModelContextRegistry
) -> list[Message]:
    """Prepare and encode a model-facing message copy for one request."""
    encoded = registry.encode_messages(_with_model_context_protocol(messages, registry))
    for leak in registry.leaked_identifiers(encoded):
        _logger.warning(
            "model context identifier survived encoding role=%s field=%s registered=%s unregistered=%s",
            leak.role,
            leak.field,
            leak.registered,
            leak.unregistered,
        )
    return encoded


def _invoke_chat(
    model: ChatClient,
    messages: Sequence[Message],
    options: Options,
    *,
    registry: ModelContextRegistry,
    purpose: str,
    cancellation_event: Event | None = None,
) -> ChatResponse:
    encoded_messages = encode_model_messages(messages, registry)
    fingerprint = prompt_prefix_fingerprint(encoded_messages, options)
    with llm_call_metadata(purpose, fingerprint):
        if cancellation_event is None:
            return model.chat(encoded_messages, options)
        return model.chat(
            encoded_messages,
            options,
            cancellation_event=cancellation_event,
        )


def _decode_chat_response(
    response: ChatResponse, registry: ModelContextRegistry
) -> ChatResponse:
    registry.decode_response(response)
    orphans = registry.orphan_resource_handles(response.content)
    if orphans:
        _logger.warning("model returned orphan resource handles: %s", orphans)
    return response


def complete_chat(
    model: ChatClient,
    messages: Sequence[Message],
    options: Options,
    *,
    model_context: ModelContextRegistry | None = None,
    purpose: str = _KNOWLEDGE_QA_PURPOSE,
    cancellation_event: Event | None = None,
) -> ChatResponse:
    """Encode, call, and decode one non-streaming model completion.

    Provider errors are allowed to propagate to the application boundary, as
    they do through Go's ``ErrModelCall.WithError`` wrapper. The input message
    list is never mutated; model-facing handles are resolved before return.
    """
    registry = model_context or ModelContextRegistry()
    response = _invoke_chat(
        model,
        messages,
        options,
        registry=registry,
        purpose=purpose,
        cancellation_event=cancellation_event,
    )
    return _decode_chat_response(response, registry)


def complete_governed_chat(
    model_service: ChatModelService,
    governance_repository: ModelGovernanceAttemptRepository,
    tenant_id: int,
    primary_model_id: str,
    session_id: str,
    messages: Sequence[Message],
    options: Options,
    *,
    model_context: ModelContextRegistry | None = None,
    purpose: str = _KNOWLEDGE_QA_PURPOSE,
    now: Callable[[], datetime] | None = None,
    shared_model: bool = False,
    fixed_model: bool = False,
) -> ChatResponse:
    """Reserve, call, settle and fail over one synchronous governed chat turn."""
    clock = now or (lambda: datetime.now(timezone.utc))
    policy = governance_repository.get_policy(tenant_id)
    runtime = ModelRuntime()
    primary_loader = getattr(model_service, "get_model_by_id", None)
    if callable(primary_loader):
        primary_record = primary_loader(tenant_id, primary_model_id)
    else:
        primary_record = {"id": primary_model_id, "name": primary_model_id}
    primary_target = _resolve_chat_target(
        primary_record, policy, runtime, tenant_id
    )
    route, backup_ids, start_index, trigger_reason, pinned_replay_key = chat_replay_route(
        policy,
        tenant_id=tenant_id,
        primary_record=primary_record,
        primary_model_id=primary_model_id,
        messages=messages,
        shared_model=shared_model,
        fixed_model=fixed_model,
    )
    profile = profile_chat_route_request(messages, options)
    registry = model_context or ModelContextRegistry()
    call_id = str(uuid4())
    trigger_reason = ""
    last_error: Exception | None = None
    attempt_number = 1

    attribution_session = "" if shared_model else session_id
    with llm_usage_attribution(session_id=attribution_session):
        model_ids = (primary_model_id, *backup_ids)
        for index in range(start_index, len(model_ids)):
            model_id = model_ids[index]
            if index == 0:
                record = primary_record
            else:
                if not callable(primary_loader):
                    last_error = RuntimeError("model service cannot resolve backup models")
                    continue
                try:
                    record = primary_loader(tenant_id, model_id)
                except Exception as exc:
                    last_error = exc
                    continue
                if (
                    record.get("type") != "KnowledgeQA"
                    or record.get("status") != "active"
                ):
                    last_error = RuntimeError("no active backup chat model")
                    continue

            target = (
                primary_target
                if index == 0
                else _resolve_chat_target(record, policy, runtime, tenant_id)
            )
            if index == start_index and pinned_replay_key and target.replay_key != pinned_replay_key:
                raise ModelRouteConflictError("model route changed")
            output_budget = _request_output_budget(options, target)
            if index > 0 and (
                (profile.has_images and not target.accepts_images)
                or not chat_model_fits_context(
                    profile.estimated_input_tokens,
                    output_budget,
                    context_window=target.context_window,
                    max_output_tokens=target.max_output_tokens,
                )
            ):
                last_error = RuntimeError("no compatible backup chat model")
                continue

            try:
                model = model_service.get_chat_model(tenant_id, model_id)
            except Exception as exc:
                if index == 0:
                    raise
                last_error = exc
                continue

            reserved_tokens = profile.estimated_input_tokens + output_budget
            reserved_micros = target.price.cost_micros(
                ModelUsageEstimate(
                    input_tokens=profile.estimated_input_tokens,
                    output_tokens=output_budget,
                    total_tokens=reserved_tokens,
                ),
                reserve=True,
            )
            def release_chat_slot() -> None:
                return None

            acquire_for_call = getattr(model, "acquire_for_call", None)
            if callable(acquire_for_call):
                model, release_chat_slot = acquire_for_call()
            try:
                started = clock().astimezone(timezone.utc)
                event = _usage_event(
                    event_id=str(uuid4()),
                    call_id=call_id,
                    tenant_id=tenant_id,
                    primary_id=primary_model_id,
                    target=target,
                    purpose=purpose,
                    session_id=attribution_session,
                    source="shared" if shared_model else "chat",
                    attempt=attempt_number,
                    trigger_reason=trigger_reason,
                    now=started,
                )
            except Exception:
                release_chat_slot()
                raise
            dimensions = {
                "source": "shared" if shared_model else "chat",
                "model": model_id,
                "purpose": purpose,
                "kind": "chat",
            }
            try:
                _reserved, rejection = governance_repository.reserve_attempt_atomic(
                    event=event,
                    dimensions=dimensions,
                    reserved_tokens=reserved_tokens,
                    reserved_micros=reserved_micros,
                    circuit_threshold=route.threshold if route is not None else 0,
                    expected_revision=policy.revision,
                )
                attempt_number += 1
            except ModelPolicyRevisionConflictError as exc:
                release_chat_slot()
                raise ModelRouteConflictError("model route changed") from exc
            except Exception:
                release_chat_slot()
                raise
            if rejection is not None:
                release_chat_slot()
                if rejection == "budget":
                    raise ModelBudgetExceededError("model budget exceeded")
                if rejection == "unpriced":
                    raise ModelUnpricedBudgetError(
                        "model price unavailable for enforced budget"
                    )
                if rejection == "circuit":
                    last_error = ModelCircuitOpenError("model circuit is open")
                    trigger_reason = "circuit"
                    if can_retry_chat_route(
                        "circuit",
                        opaque_provider_state=profile.opaque_provider_state,
                        remaining_backups=len(backup_ids) - index,
                    ):
                        continue
                raise RuntimeError(f"model attempt blocked: {rejection}")

            attempt_state: dict[str, Any] = {
                "event": event,
                "started": started,
                "usage": None,
            }

            class AttemptObserver:
                def observe(self, usage: TokenUsage) -> None:
                    attempt_state["usage"] = usage

                def retry(self, previous_error: BaseException) -> None:
                    nonlocal attempt_number
                    previous_event = attempt_state.get("event")
                    if previous_event is None:
                        raise RuntimeError("provider retry has no active model attempt")
                    previous_started = attempt_state["started"]
                    _settle_governed_chat_attempt(
                        governance_repository,
                        tenant_id=tenant_id,
                        event=previous_event,
                        target=target,
                        dimensions=dimensions,
                        reserved_tokens=reserved_tokens,
                        reserved_micros=reserved_micros,
                        started=previous_started,
                        route=route,
                        input_tokens=profile.estimated_input_tokens,
                        response=None,
                        failure=previous_error,
                        observed_usage=attempt_state["usage"],
                        clock=clock,
                    )
                    attempt_state["event"] = None
                    reason = _chat_failure_reason(previous_error) or "error"
                    retry_started = clock().astimezone(timezone.utc)
                    retry_event = _usage_event(
                        event_id=str(uuid4()),
                        call_id=call_id,
                        tenant_id=tenant_id,
                        primary_id=primary_model_id,
                        target=target,
                        purpose=purpose,
                        session_id=attribution_session,
                        source="shared" if shared_model else "chat",
                        attempt=attempt_number,
                        trigger_reason=reason,
                        now=retry_started,
                    )
                    try:
                        _reserved_retry, retry_rejection = (
                            governance_repository.reserve_attempt_atomic(
                                event=retry_event,
                                dimensions=dimensions,
                                reserved_tokens=reserved_tokens,
                                reserved_micros=reserved_micros,
                                circuit_threshold=route.threshold if route is not None else 0,
                                expected_revision=policy.revision,
                            )
                        )
                        attempt_number += 1
                    except ModelPolicyRevisionConflictError as exc:
                        raise ModelRouteConflictError("model route changed") from exc
                    if retry_rejection == "budget":
                        raise ModelBudgetExceededError("model budget exceeded")
                    if retry_rejection == "unpriced":
                        raise ModelUnpricedBudgetError(
                            "model price unavailable for enforced budget"
                        )
                    if retry_rejection == "circuit":
                        raise ModelCircuitOpenError("model circuit is open")
                    if retry_rejection is not None:
                        raise RuntimeError(
                            f"model attempt blocked: {retry_rejection}"
                        )
                    attempt_state.update(
                        event=retry_event,
                        started=retry_started,
                        usage=None,
                    )

            response: ChatResponse | None = None
            failure: Exception | None = None
            call_cancellation = Event() if route is not None and route.timeout > 0 else None
            timeout_timer = (
                Timer(route.timeout, call_cancellation.set)
                if call_cancellation is not None and route is not None
                else None
            )
            try:
                if timeout_timer is not None:
                    timeout_timer.start()
                observer = AttemptObserver()
                with observe_model_usage(observer):
                    response = _invoke_chat(
                        model,
                        messages,
                        options,
                        registry=registry,
                        purpose=purpose,
                        cancellation_event=call_cancellation,
                    )
            except Exception as exc:
                failure = exc
            finally:
                if timeout_timer is not None:
                    timeout_timer.cancel()
                release_chat_slot()
            reason = _chat_failure_reason(failure) if failure is not None else ""
            current_event = attempt_state.get("event")
            if current_event is not None:
                _settle_governed_chat_attempt(
                    governance_repository,
                    tenant_id=tenant_id,
                    event=current_event,
                    target=target,
                    dimensions=dimensions,
                    reserved_tokens=reserved_tokens,
                    reserved_micros=reserved_micros,
                    started=attempt_state["started"],
                    route=route,
                    input_tokens=profile.estimated_input_tokens,
                    response=response,
                    failure=failure,
                    observed_usage=attempt_state["usage"],
                    clock=clock,
                )
                attempt_state["event"] = None

            if response is not None:
                decoded = _decode_chat_response(response, registry)
                if index > 0 and _has_provider_state(decoded):
                    decoded.replay_model_key = target.replay_key
                return decoded
            last_error = failure
            reason = reason or "error"
            if not can_retry_chat_route(
                reason,
                opaque_provider_state=profile.opaque_provider_state,
                remaining_backups=len(backup_ids) - index,
            ):
                raise failure or RuntimeError("model chat failed")
            trigger_reason = reason

    raise last_error or RuntimeError("no active backup chat model")


def complete_knowledge_chat(
    model_service: ChatModelService,
    tenant_id: int,
    model_id: str,
    session_id: str,
    config: ChatCompletionConfig,
    messages: Sequence[Message],
    *,
    model_context: ModelContextRegistry | None = None,
    governance_repository: ModelGovernanceAttemptRepository | None = None,
    now: Callable[[], datetime] | None = None,
    shared_model: bool = False,
    fixed_model: bool = False,
) -> ChatResponse:
    """Resolve and execute a knowledge chat, optionally with governed routing."""
    if governance_repository is not None:
        return complete_governed_chat(
            model_service,
            governance_repository,
            tenant_id,
            model_id,
            session_id,
            messages,
            build_chat_options(config, session_id),
            model_context=model_context,
            now=now,
            shared_model=shared_model,
            fixed_model=fixed_model,
        )
    model = model_service.get_chat_model(tenant_id, model_id)
    options = build_chat_options(config, session_id)
    with llm_usage_attribution(session_id=session_id):
        return complete_chat(model, messages, options, model_context=model_context)


__all__ = [
    "ChatCompletionConfig",
    "ChatRouteRequestProfile",
    "ChatClient",
    "ChatModelService",
    "build_chat_options",
    "complete_chat",
    "complete_governed_chat",
    "complete_knowledge_chat",
    "encode_model_messages",
    "prompt_prefix_fingerprint",
    "profile_chat_route_request",
]
