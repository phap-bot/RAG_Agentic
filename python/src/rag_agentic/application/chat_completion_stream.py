"""Turn provider chat chunks into request-scoped knowledge-chat events.

Ports Tencent/WeKnora's ``PluginChatCompletionStream`` consumer loop (see the
repository LICENSE). Provider protocol framing stays in ``models.stream``;
this layer handles model-context decoding, event boundaries, truncation,
usage trailers, and cancellation.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import CancelledError
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from time import monotonic
from threading import Event, Timer
from typing import Any, Callable, Mapping, Protocol
from uuid import uuid4

from rag_agentic.application.chat_completion import (
    ChatCompletionConfig,
    ModelGovernanceAttemptRepository,
    _chat_failure_reason,
    _estimated_text_tokens,
    _request_output_budget,
    _resolve_chat_target,
    _usage_event,
    build_chat_options,
    chat_replay_route,
    encode_model_messages,
    prompt_prefix_fingerprint,
    profile_chat_route_request,
)
from rag_agentic.application.model_governance import (
    ModelBudgetExceededError,
    ModelCircuitOpenError,
    ModelPolicyRevisionConflictError,
    ModelRouteConflictError,
    ModelUnpricedBudgetError,
    ModelUsageEstimate,
    can_retry_chat_route,
)
from rag_agentic.models.api import Message, Options, TokenUsage
from rag_agentic.models.chat_langfuse import llm_call_metadata, llm_usage_attribution
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.models.runtime import ModelRuntime
from rag_agentic.models.stream import FinishReasonIncomplete, ResponseType, StreamResponse
from rag_agentic.models.usage_observer import UsageObserver, observe_model_usage


EMPTY_TRUNCATED_ANSWER_FALLBACK = (
    "Sorry, this answer hit the model's per-response output limit "
    "before any text was produced. Try narrowing the question, or raise max_completion_tokens."
)
STREAM_ENDED_EARLY_ERROR = (
    "the model's response ended before it finished (connection interrupted)"
)
_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ChatCompletionStreamEvent:
    """One thought, answer, or error event yielded by a knowledge chat turn."""

    id: str
    type: str
    session_id: str
    content: str = ""
    done: bool = False
    truncated: bool = False
    usage: TokenUsage | None = None
    data: Mapping[str, Any] = field(default_factory=dict)
    replay_model_key: str = field(default="", repr=False, compare=False)


class StreamingChatClient(Protocol):
    def chat_stream(
        self,
        messages: Sequence[Message],
        options: Options,
        *,
        cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse] | None: ...


class StreamingChatModelService(Protocol):
    def get_chat_model(self, tenant_id: int, model_id: str) -> StreamingChatClient: ...


def is_length_finish_reason(reason: str) -> bool:
    """Match Go's chat-pipeline length-stop vocabulary exactly."""
    return reason.strip().lower() in {"length", "max_tokens", "max_output_tokens"}


def start_knowledge_chat_stream(
    model_service: StreamingChatModelService,
    tenant_id: int,
    model_id: str,
    session_id: str,
    config: ChatCompletionConfig,
    messages: Sequence[Message],
    *,
    model_context: ModelContextRegistry | None = None,
    cancellation_event: Event | None = None,
    governance_repository: ModelGovernanceAttemptRepository | None = None,
    shared_model: bool = False,
    fixed_model: bool = False,
    now: Callable[[], datetime] | None = None,
) -> Iterator[ChatCompletionStreamEvent]:
    """Resolve/start the model call immediately, then yield decoded events.

    Errors while resolving the model or starting its stream are raised to the
    caller. Provider errors emitted as stream chunks become ``error`` events.
    Closing the returned iterator closes the provider iterator when supported.
    """
    if governance_repository is not None:
        return _start_governed_knowledge_chat_stream(
            model_service,
            governance_repository,
            tenant_id,
            model_id,
            session_id,
            config,
            messages,
            model_context=model_context,
            cancellation_event=cancellation_event,
            shared_model=shared_model,
            fixed_model=fixed_model,
            now=now,
        )
    registry = model_context or ModelContextRegistry()
    model = model_service.get_chat_model(tenant_id, model_id)
    options = build_chat_options(config, session_id)
    encoded = encode_model_messages(messages, registry)
    fingerprint = prompt_prefix_fingerprint(encoded, options)
    with llm_call_metadata("knowledge_qa", fingerprint):
        stream = model.chat_stream(
            encoded,
            options,
            cancellation_event=cancellation_event,
        )
    if stream is None:
        raise RuntimeError("chat stream returned nil channel")
    return _consume_stream(
        _with_call_metadata(stream, "knowledge_qa", fingerprint, session_id),
        session_id=session_id,
        registry=registry,
        cancellation_event=cancellation_event,
    )


@dataclass(slots=True)
class _GovernedStreamAttempt:
    model_id: str
    stream: Iterator[StreamResponse]
    target: Any
    event: dict[str, object]
    dimensions: dict[str, str]
    reserved_tokens: int
    reserved_micros: int
    started: datetime
    cancellation: Event
    timeout: Event
    timer: Timer | None
    observer: UsageObserver | None = None
    active: bool = True


class _StreamCancellation:
    """Expose request cancellation and route timeout as one provider signal."""

    def __init__(self, request: Event | None, timeout: Event) -> None:
        self._request = request
        self._timeout = timeout

    def is_set(self) -> bool:
        return self._timeout.is_set() or (
            self._request is not None and self._request.is_set()
        )

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else monotonic() + max(0.0, timeout)
        while not self.is_set():
            remaining = None if deadline is None else deadline - monotonic()
            if remaining is not None and remaining <= 0:
                return False
            interval = 0.05 if remaining is None else min(0.05, remaining)
            if self._request is not None:
                self._request.wait(interval)
            else:
                self._timeout.wait(interval)
        return True


def _stream_tool_tokens(frame: StreamResponse) -> int:
    total = 0
    for call in frame.tool_calls or ():
        function = getattr(call, "function", None)
        if function is not None:
            total += _estimated_text_tokens(
                str(getattr(function, "name", "")),
                str(getattr(function, "arguments", "")),
            )
    return total


def _stream_has_provider_state(frame: StreamResponse) -> bool:
    data = frame.data or {}
    if data.get("reasoning_signature") or data.get("reasoning_metadata"):
        return True
    return any(call.provider_metadata for call in frame.tool_calls or ())


def _stream_failure_message(error: BaseException) -> str:
    if isinstance(
        error,
        (ModelBudgetExceededError, ModelUnpricedBudgetError, ModelRouteConflictError),
    ):
        return str(error)
    return STREAM_ENDED_EARLY_ERROR


def _with_usage_observer(
    stream: Iterator[StreamResponse], observer: UsageObserver | None
) -> Iterator[StreamResponse]:
    if observer is None:
        yield from stream
        return
    with observe_model_usage(observer):
        yield from stream


def _start_governed_knowledge_chat_stream(
    model_service: StreamingChatModelService,
    governance_repository: ModelGovernanceAttemptRepository,
    tenant_id: int,
    primary_model_id: str,
    session_id: str,
    config: ChatCompletionConfig,
    messages: Sequence[Message],
    *,
    model_context: ModelContextRegistry | None,
    cancellation_event: Event | None,
    shared_model: bool,
    fixed_model: bool,
    now: Callable[[], datetime] | None,
) -> Iterator[ChatCompletionStreamEvent]:
    """Reserve and route a stream; retry only until its first visible frame."""
    clock = now or (lambda: datetime.now(timezone.utc))
    policy = governance_repository.get_policy(tenant_id)
    runtime = ModelRuntime()
    primary_loader = getattr(model_service, "get_model_by_id", None)
    primary_record = (
        primary_loader(tenant_id, primary_model_id)
        if callable(primary_loader)
        else {"id": primary_model_id, "name": primary_model_id}
    )
    options = build_chat_options(config, session_id)
    registry = model_context or ModelContextRegistry()
    encoded = encode_model_messages(messages, registry)
    fingerprint = prompt_prefix_fingerprint(encoded, options)
    profile = profile_chat_route_request(messages, options)
    primary_target = _resolve_chat_target(
        primary_record, policy, runtime, tenant_id
    )
    route, backup_ids, start_index, start_reason, pinned_replay_key = chat_replay_route(
        policy,
        tenant_id=tenant_id,
        primary_record=primary_record,
        primary_model_id=primary_model_id,
        messages=messages,
        shared_model=shared_model,
        fixed_model=fixed_model,
    )
    call_id = str(uuid4())
    attribution_session = "" if shared_model else session_id
    attempt_number = 1

    def settle(
        attempt: _GovernedStreamAttempt,
        failure: BaseException | None,
        latest_usage: TokenUsage | None,
        text_size: int,
        tool_tokens: int,
        done: bool,
        *,
        stop_timer: bool = True,
    ) -> None:
        if stop_timer and attempt.timer is not None:
            attempt.timer.cancel()
        reason = _chat_failure_reason(failure) if failure is not None else ""
        input_count = output_count = total = cache_read = cache_write = cost_micros = 0
        quality = "unknown"
        if latest_usage is not None and max(
            0, latest_usage.prompt_tokens
        ) + max(0, latest_usage.completion_tokens, latest_usage.total_tokens) > 0:
            limit = (1 << 31) - 1
            input_count = min(limit, max(0, latest_usage.prompt_tokens))
            output_count = min(limit, max(0, latest_usage.completion_tokens))
            cache_read = min(
                input_count,
                max(0, latest_usage.cache_read_tokens, latest_usage.cached_tokens),
            )
            cache_write = min(
                input_count - cache_read, max(0, latest_usage.cache_write_tokens)
            )
            total = max(
                input_count + output_count,
                min(limit, max(0, latest_usage.total_tokens)),
            )
            quality = "reported"
        elif done and failure is None:
            input_count = profile.estimated_input_tokens
            output_count = (text_size + 6) // 7 + tool_tokens
            total = input_count + output_count
            quality = "estimated"

        if quality != "unknown" or attempt.target.price.per_call > 0:
            cost_micros = attempt.target.price.cost_micros(
                ModelUsageEstimate(
                    input_tokens=input_count,
                    output_tokens=output_count,
                    total_tokens=total,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                )
            )
        settled_tokens, settled_micros = total, cost_micros
        if quality == "unknown" and reason not in {"rate_limit", "http", "server"}:
            settled_tokens = attempt.reserved_tokens
            settled_micros = attempt.reserved_micros
        finished = clock().astimezone(timezone.utc)
        try:
            governance_repository.settle_attempt_atomic(
                tenant_id=tenant_id,
                event_id=str(attempt.event["id"]),
                updates={
                    "status": "success" if failure is None else "failed",
                    "reason": reason,
                    "duration_ms": max(
                        0, int((finished - attempt.started).total_seconds() * 1000)
                    ),
                    "quality": quality,
                    "input_tokens": input_count,
                    "output_tokens": output_count,
                    "total_tokens": total,
                    "cache_read": cache_read,
                    "cache_write": cache_write,
                    "cost_micros": cost_micros,
                    "audio_ms": 0,
                },
                day=str(attempt.event["day"]),
                currency=attempt.target.price.currency,
                dimensions=attempt.dimensions,
                token_delta=settled_tokens - attempt.reserved_tokens,
                micros_delta=settled_micros - attempt.reserved_micros,
                started_ms=int(attempt.event["started_ms"]),
                circuit_threshold=route.threshold if route is not None else 0,
                circuit_cooldown=route.cooldown if route is not None else 0,
                now_ms=int(finished.timestamp() * 1000),
            )
        except Exception:
            _logger.exception(
                "model usage settlement failed event_id=%s", attempt.event["id"]
            )

    def open_next(index: int, trigger_reason: str) -> tuple[_GovernedStreamAttempt, int]:
        nonlocal attempt_number
        last_error: BaseException | None = None
        while index <= len(backup_ids):
            if cancellation_event is not None and cancellation_event.is_set():
                raise RuntimeError("chat stream cancelled")
            current_id = primary_model_id if index == 0 else backup_ids[index - 1]
            if index == 0:
                record = primary_record
            else:
                if not callable(primary_loader):
                    raise RuntimeError("model service cannot resolve backup models")
                try:
                    record = primary_loader(tenant_id, current_id)
                except Exception as exc:
                    last_error = exc
                    index += 1
                    continue
                if record.get("type") != "KnowledgeQA" or record.get("status") != "active":
                    index += 1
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
                or not (target.context_window <= 0 or profile.estimated_input_tokens <= target.context_window - output_budget)
                or not (target.max_output_tokens <= 0 or output_budget <= target.max_output_tokens)
            ):
                last_error = RuntimeError("no compatible backup chat model")
                index += 1
                continue
            try:
                model = model_service.get_chat_model(tenant_id, current_id)
            except Exception as exc:
                if index == 0:
                    raise
                last_error = exc
                index += 1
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
                model, release_chat_slot = acquire_for_call(
                    cancellation_event=cancellation_event
                )
            try:
                started = clock().astimezone(timezone.utc)
                event = _usage_event(
                    event_id=str(uuid4()),
                    call_id=call_id,
                    tenant_id=tenant_id,
                    primary_id=primary_model_id,
                    target=target,
                    purpose="knowledge_qa",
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
                "model": current_id,
                "purpose": "knowledge_qa",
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
            except ModelPolicyRevisionConflictError as exc:
                release_chat_slot()
                raise ModelRouteConflictError("model route changed") from exc
            except Exception:
                release_chat_slot()
                raise
            attempt_number += 1
            if rejection is not None:
                release_chat_slot()
                if rejection == "budget":
                    raise ModelBudgetExceededError("model budget exceeded")
                if rejection == "unpriced":
                    raise ModelUnpricedBudgetError(
                        "model price unavailable for enforced budget"
                    )
                if rejection == "circuit" and can_retry_chat_route(
                    "circuit",
                    opaque_provider_state=profile.opaque_provider_state,
                    remaining_backups=len(backup_ids) - index,
                ):
                    last_error = ModelCircuitOpenError("model circuit is open")
                    trigger_reason = "circuit"
                    index += 1
                    continue
                raise RuntimeError(f"model attempt blocked: {rejection}")

            timeout_event = Event()
            call_cancel = _StreamCancellation(cancellation_event, timeout_event)
            timer = (
                Timer(route.timeout, timeout_event.set)
                if route is not None and route.timeout > 0
                else None
            )
            if timer is not None:
                timer.start()

            attempt = _GovernedStreamAttempt(
                current_id,
                iter(()),
                target,
                event,
                dimensions,
                reserved_tokens,
                reserved_micros,
                started,
                call_cancel,
                timeout_event,
                timer,
            )

            class StreamAttemptObserver:
                latest_usage: TokenUsage | None = None

                def observe(self, usage: TokenUsage) -> None:
                    if (
                        usage.total_tokens > 0
                        or usage.prompt_tokens > 0
                        or usage.completion_tokens > 0
                    ):
                        self.latest_usage = usage

                def retry(self, previous_error: BaseException) -> None:
                    nonlocal attempt_number
                    if not attempt.active:
                        raise RuntimeError("provider retry has no active model attempt")
                    if call_cancel.is_set():
                        if timeout_event.is_set():
                            raise TimeoutError("model route timed out")
                        raise CancelledError("chat stream cancelled")
                    settle(
                        attempt,
                        previous_error,
                        self.latest_usage,
                        0,
                        0,
                        False,
                        stop_timer=False,
                    )
                    attempt.active = False
                    reason = _chat_failure_reason(previous_error) or "error"
                    retry_started = clock().astimezone(timezone.utc)
                    retry_event = _usage_event(
                        event_id=str(uuid4()),
                        call_id=call_id,
                        tenant_id=tenant_id,
                        primary_id=primary_model_id,
                        target=target,
                        purpose="knowledge_qa",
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
                                circuit_threshold=(
                                    route.threshold if route is not None else 0
                                ),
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
                    attempt.event = retry_event
                    attempt.started = retry_started
                    attempt.active = True
                    self.latest_usage = None

            observer = StreamAttemptObserver()
            attempt.observer = observer
            try:
                with observe_model_usage(observer):
                    with llm_call_metadata("knowledge_qa", fingerprint):
                        stream = model.chat_stream(
                            encoded, options, cancellation_event=call_cancel
                        )
                if stream is None:
                    raise EOFError("chat stream returned nil channel")
                attempt.stream = iter(stream)
            except Exception as error:
                release_chat_slot()
                failure = (
                    TimeoutError("model route timed out")
                    if timeout_event.is_set()
                    else error
                )
                if timer is not None:
                    timer.cancel()
                if attempt.active:
                    settle(attempt, failure, observer.latest_usage, 0, 0, False)
                    attempt.active = False
                reason = _chat_failure_reason(failure)
                if can_retry_chat_route(
                    reason,
                    opaque_provider_state=profile.opaque_provider_state,
                    remaining_backups=len(backup_ids) - index,
                ):
                    last_error = failure
                    trigger_reason = reason
                    index += 1
                    continue
                raise failure
            return attempt, index
        raise last_error or RuntimeError("no active backup chat model")

    initial, initial_index = open_next(start_index, start_reason)

    def governed_frames() -> Iterator[StreamResponse]:
        attempt, index = initial, initial_index
        trigger = ""
        while True:
            source = iter(
                _with_call_metadata(
                    _with_usage_observer(attempt.stream, attempt.observer),
                    "knowledge_qa",
                    fingerprint,
                    session_id,
                )
            )
            sent = False
            done = False
            latest_usage: TokenUsage | None = None
            text_size = 0
            tool_size = 0
            failure: BaseException | None = None
            retry = False
            settled = False
            try:
                while cancellation_event is None or not cancellation_event.is_set():
                    try:
                        frame = next(source)
                    except StopIteration:
                        break
                    except Exception as exc:
                        failure = (
                            TimeoutError("model route timed out")
                            if attempt.timeout.is_set()
                            else exc
                        )
                        retry = not sent and can_retry_chat_route(
                            _chat_failure_reason(failure),
                            opaque_provider_state=profile.opaque_provider_state,
                            remaining_backups=len(backup_ids) - index,
                        )
                        break
                    if not sent and attempt.timer is not None:
                        attempt.timer.cancel()
                    if attempt.cancellation.is_set():
                        failure = (
                            TimeoutError("model route timed out")
                            if attempt.timeout.is_set()
                            else CancelledError("chat stream cancelled")
                        )
                        break
                    text_size += len(frame.content.encode("utf-8")) + len(frame.content)
                    tool_size = max(tool_size, _stream_tool_tokens(frame))
                    if frame.usage is not None and (
                        frame.usage.total_tokens > 0
                        or frame.usage.prompt_tokens > 0
                        or frame.usage.completion_tokens > 0
                    ):
                        if attempt.observer is not None:
                            attempt.observer.observe(frame.usage)
                    frame_type = (
                        frame.response_type.value
                        if isinstance(frame.response_type, ResponseType)
                        else frame.response_type
                    )
                    if route is not None and route.threshold > 0:
                        frame.no_replay = True
                    if index > 0 and _stream_has_provider_state(frame):
                        frame.replay_model_key = attempt.target.replay_key
                    frame_failure: BaseException | None = None
                    retryable_frame = False
                    if frame_type == ResponseType.ERROR.value:
                        frame_failure = frame.stream_cause or RuntimeError(
                            frame.content or STREAM_ENDED_EARLY_ERROR
                        )
                        retryable_frame = not frame.tool_calls and not frame.data
                    elif frame.finish_reason == FinishReasonIncomplete:
                        frame_failure = EOFError(STREAM_ENDED_EARLY_ERROR)
                        retryable_frame = (
                            not frame.content and not frame.tool_calls and not frame.data
                        )
                    if frame_failure is not None:
                        can_retry = (
                            not sent
                            and retryable_frame
                            and can_retry_chat_route(
                                _chat_failure_reason(frame_failure),
                                opaque_provider_state=profile.opaque_provider_state,
                                remaining_backups=len(backup_ids) - index,
                            )
                        )
                        if can_retry:
                            failure = frame_failure
                            retry = True
                            break
                        failure = frame_failure
                        sent = True
                        yield frame
                        break
                    done = done or (
                        frame.done and frame_type != ResponseType.THINKING.value
                    )
                    sent = True
                    yield frame
                if cancellation_event is not None and cancellation_event.is_set():
                    failure = CancelledError("chat stream cancelled")
                elif attempt.timeout.is_set() and not sent:
                    failure = TimeoutError("model route timed out")
                    retry = can_retry_chat_route(
                        "timeout",
                        opaque_provider_state=profile.opaque_provider_state,
                        remaining_backups=len(backup_ids) - index,
                    )
                elif failure is None and not done:
                    failure = EOFError(STREAM_ENDED_EARLY_ERROR)
                    retry = not sent and can_retry_chat_route(
                        "early_eof",
                        opaque_provider_state=profile.opaque_provider_state,
                        remaining_backups=len(backup_ids) - index,
                    )
                    if sent:
                        yield StreamResponse(
                            response_type=ResponseType.ERROR,
                            content=STREAM_ENDED_EARLY_ERROR,
                        )
                if attempt.active:
                    settle(
                        attempt,
                        failure,
                        getattr(attempt.observer, "latest_usage", latest_usage),
                        text_size,
                        tool_size,
                        done,
                    )
                    attempt.active = False
                settled = True
            finally:
                if attempt.timer is not None:
                    attempt.timer.cancel()
                close = getattr(source, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        _logger.debug("provider stream close failed", exc_info=True)
                if not settled and attempt.active:
                    interrupted = CancelledError("chat stream consumer interrupted")
                    settle(
                        attempt,
                        interrupted,
                        getattr(attempt.observer, "latest_usage", latest_usage),
                        text_size,
                        tool_size,
                        done,
                    )
                    attempt.active = False

            if failure is None:
                return
            if cancellation_event is not None and cancellation_event.is_set():
                return
            if not retry:
                if isinstance(
                    failure,
                    (
                        ModelBudgetExceededError,
                        ModelUnpricedBudgetError,
                        ModelRouteConflictError,
                    ),
                ):
                    yield StreamResponse(
                        response_type=ResponseType.ERROR,
                        content=_stream_failure_message(failure),
                        done=True,
                        finish_reason=FinishReasonIncomplete,
                        no_replay=bool(backup_ids),
                    )
                return
            trigger = _chat_failure_reason(failure) or "error"
            try:
                attempt, index = open_next(index + 1, trigger)
            except Exception as exc:
                yield StreamResponse(
                    response_type=ResponseType.ERROR,
                    content=_stream_failure_message(exc),
                    done=True,
                    finish_reason=FinishReasonIncomplete,
                    no_replay=bool(backup_ids),
                )
                return

    return _consume_stream(
        _with_call_metadata(
            governed_frames(), "knowledge_qa", fingerprint, session_id
        ),
        session_id=session_id,
        registry=registry,
        cancellation_event=cancellation_event,
    )


def _with_call_metadata(stream, purpose: str, fingerprint: str, session_id: str):
    """Keep provider metadata on the stream without leaking it to its consumer."""

    def source():
        with llm_call_metadata(purpose, fingerprint), llm_usage_attribution(
            session_id=session_id
        ):
            yield from stream

    iterator = iter(source())
    context = copy_context()
    try:
        while True:
            try:
                item = context.run(next, iterator)
            except StopIteration:
                return
            yield item
    finally:
        context.run(iterator.close)


def _consume_stream(
    stream: Iterator[StreamResponse],
    *,
    session_id: str,
    registry: ModelContextRegistry,
    cancellation_event: Event | None,
) -> Iterator[ChatCompletionStreamEvent]:
    answer_decoder = registry.stream_decoder()
    thinking_decoder = registry.stream_decoder()
    event_prefix = uuid4().hex[:8]
    answer_id = f"{event_prefix}-answer"
    thinking_id = f"{event_prefix}-thinking"
    thinking_open = False
    answer_completed = False
    answer_produced = False
    terminal_error = False
    no_replay = False
    replay_model_key = ""
    turn_usage: TokenUsage | None = None
    pending_close: ChatCompletionStreamEvent | None = None

    def close_thinking() -> ChatCompletionStreamEvent | None:
        nonlocal thinking_open
        if not thinking_open:
            return None
        thinking_open = False
        return ChatCompletionStreamEvent(
            id=thinking_id,
            type="thought",
            session_id=session_id,
            done=True,
            data={"no_replay": True} if no_replay else {},
            replay_model_key=replay_model_key,
        )

    def flush_decoders() -> list[ChatCompletionStreamEvent]:
        events: list[ChatCompletionStreamEvent] = []
        thinking_tail = thinking_decoder.flush()
        if thinking_tail:
            events.append(
                ChatCompletionStreamEvent(
                    id=thinking_id,
                    type="thought",
                    session_id=session_id,
                    content=thinking_tail,
                    data={"no_replay": True} if no_replay else {},
                    replay_model_key=replay_model_key,
                )
            )
        answer_tail = answer_decoder.flush()
        if answer_tail:
            events.append(
                ChatCompletionStreamEvent(
                    id=answer_id,
                    type="final_answer",
                    session_id=session_id,
                    content=answer_tail,
                    data={"no_replay": True} if no_replay else {},
                    replay_model_key=replay_model_key,
                )
            )
        return events

    def error_event(message: str) -> ChatCompletionStreamEvent:
        data: dict[str, Any] = {
            "error": message,
            "stage": "chat_completion_stream",
            "session_id": session_id,
        }
        if no_replay:
            data["no_replay"] = True
        return ChatCompletionStreamEvent(
            id=f"{uuid4().hex[:8]}-error",
            type="error",
            session_id=session_id,
            data=data,
        )

    try:
        source = iter(stream)
        while cancellation_event is None or not cancellation_event.is_set():
            try:
                response = next(source)
            except StopIteration:
                break
            except Exception as exc:
                terminal_error = True
                if cancellation_event is None or not cancellation_event.is_set():
                    yield error_event(str(exc))
                break

            response_type = (
                response.response_type.value
                if isinstance(response.response_type, ResponseType)
                else response.response_type
            )
            no_replay = no_replay or response.no_replay
            replay_model_key = response.replay_model_key or replay_model_key
            if response_type == ResponseType.ANSWER.value and response.done and (
                response.finish_reason == FinishReasonIncomplete
            ):
                terminal_error = True
                yield error_event(STREAM_ENDED_EARLY_ERROR)
                # Match the Go event forwarder: report the malformed terminal
                # frame, then continue draining the provider channel. This also
                # prevents a second synthetic EOF error when the channel closes.
                continue
            if response_type == ResponseType.ERROR.value:
                terminal_error = True
                yield error_event(response.content)
                continue

            if response_type == ResponseType.THINKING.value:
                content = thinking_decoder.feed(response.content)
                if response.done:
                    content += thinking_decoder.flush()
                if content:
                    thinking_open = True
                    yield ChatCompletionStreamEvent(
                        id=thinking_id,
                        type="thought",
                        session_id=session_id,
                        content=content,
                        data={"no_replay": True} if no_replay else {},
                        replay_model_key=replay_model_key,
                    )
                if response.done:
                    closed = close_thinking()
                    if closed is not None:
                        yield closed
                continue

            if response_type != ResponseType.ANSWER.value:
                continue

            if response.usage is not None:
                turn_usage = response.usage
            if answer_completed:
                continue

            content = answer_decoder.feed(response.content)
            if response.done:
                content += answer_decoder.flush()
            if content.strip():
                answer_produced = True

            if not response.done:
                closed = close_thinking()
                if closed is not None:
                    yield closed
                yield ChatCompletionStreamEvent(
                    id=answer_id,
                    type="final_answer",
                    session_id=session_id,
                    content=content,
                    data={"no_replay": True} if no_replay else {},
                    replay_model_key=replay_model_key,
                )
                continue

            answer_completed = True
            truncated = is_length_finish_reason(response.finish_reason)
            if truncated and not answer_produced:
                content = EMPTY_TRUNCATED_ANSWER_FALLBACK
                answer_produced = True
            closed = close_thinking()
            if closed is not None:
                yield closed
            pending_close = ChatCompletionStreamEvent(
                id=answer_id,
                type="final_answer",
                session_id=session_id,
                content=content,
                done=True,
                truncated=truncated,
            )

        # A provider channel closing without an answer terminal frame is an
        # early EOF, even when it yielded reasoning or partial answer text.
        # Cancellation is different: the caller intentionally stopped the turn.
        if (
            not answer_completed
            and not terminal_error
            and (cancellation_event is None or not cancellation_event.is_set())
        ):
            yield error_event(STREAM_ENDED_EARLY_ERROR)

        for event in flush_decoders():
            yield event
        closed = close_thinking()
        if closed is not None:
            yield closed
        if pending_close is not None:
            yield ChatCompletionStreamEvent(
                id=pending_close.id,
                type=pending_close.type,
                session_id=pending_close.session_id,
                content=pending_close.content,
                done=True,
                truncated=pending_close.truncated,
                usage=turn_usage,
                data={"no_replay": True} if no_replay else {},
                replay_model_key=replay_model_key,
            )
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()


__all__ = [
    "EMPTY_TRUNCATED_ANSWER_FALLBACK",
    "STREAM_ENDED_EARLY_ERROR",
    "ChatCompletionStreamEvent",
    "StreamingChatClient",
    "StreamingChatModelService",
    "is_length_finish_reason",
    "start_knowledge_chat_stream",
]
