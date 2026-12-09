"""Langfuse v3 OTLP tracing, ported from the Go backend contract.

The integration stays opt-in. Its public handles are safe no-ops when disabled,
and all structured Langfuse fields are compact JSON span attributes.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from opentelemetry import trace
from opentelemetry.context import Context, create_key, get_value, set_value
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import (
    Span,
    TracerProvider,
)
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import SpanKind, Status, StatusCode

logger = logging.getLogger(__name__)
_TRACE_KEY = create_key("rag_agentic.langfuse.trace")
_PROPAGATOR = TraceContextTextMapPropagator()
_SCOPE_NAME = "langfuse-sdk"
_SCOPE_VERSION = "4.0.0"
_ATTR_TYPE = "langfuse.observation.type"
_ATTR_INPUT = "langfuse.observation.input"
_ATTR_OUTPUT = "langfuse.observation.output"
_ATTR_METADATA = "langfuse.observation.metadata"


@dataclass(slots=True)
class LangfuseConfig:
    enabled: bool = False
    host: str = "https://cloud.langfuse.com"
    public_key: str = ""
    secret_key: str = ""
    flush_at: int = 15
    flush_interval: float = 3.0
    queue_size: int = 2048
    request_timeout: float = 10.0
    release: str = ""
    environment: str = ""
    sample_rate: float = 1.0
    debug: bool = False
    _test_exporter: SpanExporter | None = field(default=None, repr=False, compare=False)

    def validate(self) -> None:
        if not self.enabled:
            return
        if not self.host.strip():
            raise ValueError("langfuse: host is required when enabled")
        if not self.public_key.strip() or not self.secret_key.strip():
            raise ValueError(
                "langfuse: public_key and secret_key are required when enabled"
            )


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _duration(value: str) -> float | None:
    value = value.strip()
    if value.isdigit():
        return float(value)
    factors = {
        "ns": 1e-9,
        "us": 1e-6,
        "µs": 1e-6,
        "ms": 1e-3,
        "s": 1,
        "m": 60,
        "h": 3600,
    }
    position, seconds = 0, 0.0
    for match in re.finditer(r"(\d+(?:\.\d+)?)(ns|us|µs|ms|s|m|h)", value):
        if match.start() != position:
            return None
        seconds += float(match.group(1)) * factors[match.group(2)]
        position = match.end()
    return seconds if position == len(value) and position > 0 else None


def load_config_from_env(environ: Mapping[str, str] | None = None) -> LangfuseConfig:
    env = os.environ if environ is None else environ
    public_key = env.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = env.get("LANGFUSE_SECRET_KEY", "").strip()
    enabled_value = env.get("LANGFUSE_ENABLED", "").strip()
    cfg = LangfuseConfig(
        enabled=_parse_bool(enabled_value)
        if enabled_value
        else bool(public_key and secret_key),
        host=env.get("LANGFUSE_HOST", "").strip() or "https://cloud.langfuse.com",
        public_key=public_key,
        secret_key=secret_key,
        release=env.get("LANGFUSE_RELEASE", "").strip(),
        environment=env.get("LANGFUSE_ENVIRONMENT", "").strip(),
        debug=_parse_bool(env.get("LANGFUSE_DEBUG", "")),
    )
    for key, attr in (
        ("LANGFUSE_FLUSH_AT", "flush_at"),
        ("LANGFUSE_QUEUE_SIZE", "queue_size"),
    ):
        try:
            number = int(env.get(key, ""))
            if number > 0:
                setattr(cfg, attr, number)
        except ValueError:
            pass
    for key, attr in (
        ("LANGFUSE_FLUSH_INTERVAL", "flush_interval"),
        ("LANGFUSE_REQUEST_TIMEOUT", "request_timeout"),
    ):
        parsed = _duration(env.get(key, ""))
        if parsed is not None and parsed > 0:
            setattr(cfg, attr, parsed)
    try:
        rate = float(env.get("LANGFUSE_SAMPLE_RATE", ""))
        if 0 <= rate <= 1:
            cfg.sample_rate = rate or 1.0
    except ValueError:
        pass
    return cfg


def _json(value: Any) -> str | None:
    if value is None:
        return None
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        logger.warning("[Langfuse] failed to serialize span attribute", exc_info=True)
        return None
    return None if encoded == "null" else encoded


def _attrs(**values: Any) -> dict[str, Any]:
    return {
        key: value for key, item in values.items() if (value := _json(item)) is not None
    }


def _merge(
    start: Mapping[str, Any] | None, finish: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    if not start and not finish:
        return None
    return {**(start or {}), **(finish or {})}


@dataclass(slots=True)
class TokenUsage:
    input: int = 0
    output: int = 0
    total: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_miss_input_tokens: int = 0
    unit: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "input": self.input,
                "output": self.output,
                "total": self.total,
                "cache_read_input_tokens": self.cache_read_input_tokens,
                "cache_creation_input_tokens": self.cache_creation_input_tokens,
                "cache_miss_input_tokens": self.cache_miss_input_tokens,
                "unit": self.unit,
            }.items()
            if v not in (0, "")
        }


@dataclass(slots=True)
class TraceOptions:
    name: str = ""
    user_id: str = ""
    session_id: str = ""
    input: Any = None
    metadata: Mapping[str, Any] | None = None
    tags: list[str] | None = None
    environment: str = ""
    release: str = ""


@dataclass(slots=True)
class GenerationOptions:
    name: str = ""
    model: str = ""
    input: Any = None
    metadata: Mapping[str, Any] | None = None
    model_parameters: Mapping[str, Any] | None = None


@dataclass(slots=True)
class SpanOptions:
    name: str = ""
    input: Any = None
    metadata: Mapping[str, Any] | None = None


class Trace:
    def __init__(
        self,
        manager: Manager,
        span: Span | None = None,
        metadata: Mapping[str, Any] | None = None,
        trace_id: str = "",
    ):
        self.manager, self.span, self.metadata = manager, span, metadata
        self.id = trace_id or (
            f"{span.get_span_context().trace_id:032x}" if span else ""
        )

    def finish(
        self, output: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> None:
        if not self.manager.enabled or self.span is None:
            return
        values = _attrs(**{"langfuse.trace.output": output})
        merged = _merge(self.metadata, metadata)
        if merged is not None:
            values["langfuse.trace.metadata"] = _json(merged)
        self.span.set_attributes(values)
        self.span.end()


class SpanHandle:
    def __init__(
        self,
        manager: Manager,
        span: Span | None = None,
        name: str = "",
        metadata: Mapping[str, Any] | None = None,
        auto_trace: Trace | None = None,
    ):
        self.manager, self.span, self.name, self.metadata, self.auto_trace = (
            manager,
            span,
            name,
            metadata,
            auto_trace,
        )
        self.id = f"{span.get_span_context().span_id:016x}" if span else ""

    def finish(
        self,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        if not self.manager.enabled or self.span is None:
            return
        values = _attrs(**{_ATTR_OUTPUT: output})
        merged = _merge(self.metadata, metadata)
        if merged is not None:
            values[_ATTR_METADATA] = _json(merged)
        self.span.set_attributes(values)
        if error is not None:
            self.span.record_exception(error)
            self.span.set_status(Status(StatusCode.ERROR, str(error)))
        self.span.end()
        if self.auto_trace:
            self.auto_trace.finish()


class Generation(SpanHandle):
    def __init__(
        self,
        manager: Manager,
        span: Span | None = None,
        name: str = "",
        model: str = "",
        auto_trace: Trace | None = None,
    ):
        super().__init__(manager, span, name, auto_trace=auto_trace)
        self.model = model

    def mark_completion_start(self, when: datetime) -> None:
        if self.manager.enabled and self.span is not None:
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            value = (
                when.astimezone(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
            self.span.set_attribute("langfuse.observation.completion_start_time", value)

    def finish(
        self,
        output: Any = None,
        usage: TokenUsage | Mapping[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        if not self.manager.enabled or self.span is None:
            return
        values = _attrs(**{_ATTR_OUTPUT: output})
        if usage is not None:
            values["langfuse.observation.usage_details"] = _json(
                usage.to_dict() if isinstance(usage, TokenUsage) else usage
            )
        self.span.set_attributes(values)
        if error is not None:
            self.span.record_exception(error)
            self.span.set_status(Status(StatusCode.ERROR, str(error)))
        self.span.end()
        if self.auto_trace:
            self.auto_trace.finish()


class Manager:
    def __init__(self, config: LangfuseConfig, provider: TracerProvider | None = None):
        self.config, self.provider = config, provider
        self._closed = False
        self._lock = threading.Lock()
        self.tracer = (
            provider.get_tracer(_SCOPE_NAME, _SCOPE_VERSION)
            if provider
            else trace.get_tracer(_SCOPE_NAME)
        )

    @property
    def enabled(self) -> bool:
        return bool(
            self.config.enabled and self.provider is not None and not self._closed
        )

    def start_trace(
        self, ctx: Context | None, options: TraceOptions
    ) -> tuple[Context, Trace]:
        ctx = ctx or Context()
        if not self.enabled:
            return ctx, Trace(self)
        env = options.environment or self.config.environment
        release = options.release or self.config.release
        attrs: dict[str, Any] = {_ATTR_TYPE: "trace"}
        if options.name:
            attrs["langfuse.trace.name"] = options.name
        if options.user_id:
            attrs["user.id"] = options.user_id
        if options.session_id:
            attrs["session.id"] = options.session_id
        if env:
            attrs["langfuse.environment"] = env
        if release:
            attrs["langfuse.release"] = release
        attrs.update(
            _attrs(
                **{
                    "langfuse.trace.input": options.input,
                    "langfuse.trace.metadata": options.metadata,
                    "langfuse.trace.tags": options.tags if options.tags else None,
                }
            )
        )
        span = self.tracer.start_span(
            options.name, context=ctx, attributes=attrs, kind=SpanKind.INTERNAL
        )
        child_ctx = trace.set_span_in_context(span, ctx)
        handle = Trace(self, span, options.metadata)
        return set_value(_TRACE_KEY, handle, child_ctx), handle

    def start_span(
        self, ctx: Context | None, options: SpanOptions
    ) -> tuple[Context, SpanHandle]:
        return self._start_span(ctx, options, create_trace=True)

    def start_child_span(
        self, ctx: Context | None, options: SpanOptions
    ) -> tuple[Context, SpanHandle]:
        ctx = ctx or Context()
        if (
            not self.enabled
            or not trace.get_current_span(ctx).get_span_context().is_valid
        ):
            return ctx, SpanHandle(self)
        return self._start_span(ctx, options, create_trace=False)

    def _start_span(
        self, ctx: Context | None, options: SpanOptions, create_trace: bool
    ) -> tuple[Context, SpanHandle]:
        ctx = ctx or Context()
        if not self.enabled:
            return ctx, SpanHandle(self)
        auto = None
        if get_value(_TRACE_KEY, ctx) is None and create_trace:
            ctx, auto = self.start_trace(ctx, TraceOptions(name=options.name))
        attrs = {
            _ATTR_TYPE: "span",
            **_attrs(**{_ATTR_INPUT: options.input, _ATTR_METADATA: options.metadata}),
        }
        span = self.tracer.start_span(options.name, context=ctx, attributes=attrs)
        return trace.set_span_in_context(span, ctx), SpanHandle(
            self, span, options.name, options.metadata, auto
        )

    def start_generation(
        self, ctx: Context | None, options: GenerationOptions
    ) -> tuple[Context, Generation]:
        ctx = ctx or Context()
        if not self.enabled:
            return ctx, Generation(self, name=options.name, model=options.model)
        auto = None
        if get_value(_TRACE_KEY, ctx) is None:
            ctx, auto = self.start_trace(ctx, TraceOptions(name=options.name))
        attrs = {
            _ATTR_TYPE: "generation",
            "langfuse.observation.model.name": options.model,
            **_attrs(
                **{
                    _ATTR_INPUT: options.input,
                    _ATTR_METADATA: options.metadata,
                    "langfuse.observation.model.parameters": options.model_parameters,
                }
            ),
        }
        span = self.tracer.start_span(options.name, context=ctx, attributes=attrs)
        return trace.set_span_in_context(span, ctx), Generation(
            self, span, options.name, options.model, auto
        )

    def resume_trace(
        self, ctx: Context | None, trace_id: str, parent_span_id: str = ""
    ) -> tuple[Context, Trace | None]:
        ctx = ctx or Context()
        if not self.enabled or not trace_id:
            return ctx, None
        carrier = {
            "traceparent": f"00-{trace_id}-{parent_span_id or '0000000000000001'}-01"
        }
        resumed = _PROPAGATOR.extract(carrier=carrier, context=ctx)
        if not trace.get_current_span(resumed).get_span_context().is_valid:
            return ctx, None
        handle = Trace(self, trace_id=trace_id)
        return set_value(_TRACE_KEY, handle, resumed), handle

    def shutdown(self, timeout_millis: int = 30000) -> None:
        with self._lock:
            if self._closed or self.provider is None:
                return
            self._closed = True
        self.provider.shutdown()


_manager_lock = threading.RLock()
_manager: Manager | None = None


def init(config: LangfuseConfig) -> tuple[Manager | None, Exception | None]:
    global _manager
    try:
        config.validate()
        provider = None
        if config.enabled:
            endpoint = config.host.rstrip("/") + "/api/public/otel/v1/traces"
            auth = base64.b64encode(
                f"{config.public_key}:{config.secret_key}".encode()
            ).decode()
            headers = {
                "Authorization": f"Basic {auth}",
                "x-langfuse-ingestion-version": "4",
                "x-langfuse-sdk-name": "python",
                "x-langfuse-sdk-version": _SCOPE_VERSION,
            }
            resource = Resource.create(
                {
                    "service.name": "rag_agentic",
                    "langfuse.public.key": config.public_key,
                }
            )
            if config.environment:
                resource = resource.merge(
                    Resource.create({"langfuse.environment": config.environment})
                )
            if config.release:
                resource = resource.merge(
                    Resource.create({"langfuse.release": config.release})
                )
            provider = TracerProvider(
                resource=resource,
                sampler=ParentBased(TraceIdRatioBased(config.sample_rate)),
            )
            if config._test_exporter is not None:
                provider.add_span_processor(SimpleSpanProcessor(config._test_exporter))
            else:
                exporter = OTLPSpanExporter(
                    endpoint=endpoint, headers=headers, timeout=config.request_timeout
                )
                provider.add_span_processor(
                    BatchSpanProcessor(
                        exporter,
                        max_queue_size=config.queue_size,
                        schedule_delay_millis=int(config.flush_interval * 1000),
                        max_export_batch_size=config.flush_at,
                    )
                )
        manager = Manager(config, provider)
        with _manager_lock:
            _manager = manager
        return manager, None
    except Exception as exc:
        return None, exc


def get_manager() -> Manager | None:
    with _manager_lock:
        return _manager


def traceparent_from_context(
    ctx: Context | None, manager: Manager | None = None
) -> str:
    manager = manager or get_manager()
    if ctx is None or manager is None or not manager.enabled:
        return ""
    carrier: dict[str, str] = {}
    _PROPAGATOR.inject(carrier=carrier, context=ctx)
    return carrier.get("traceparent", "")


def attach_traceparent(
    ctx: Context | None, traceparent: str, manager: Manager | None = None
) -> Context | None:
    ctx = ctx or Context()
    manager = manager or get_manager()
    if (
        not traceparent
        or manager is None
        or not manager.enabled
        or get_value(_TRACE_KEY, ctx) is not None
    ):
        return ctx
    resumed = _PROPAGATOR.extract(carrier={"traceparent": traceparent}, context=ctx)
    span_context = trace.get_current_span(resumed).get_span_context()
    if span_context.is_valid:
        resumed = set_value(
            _TRACE_KEY,
            Trace(manager, trace_id=f"{span_context.trace_id:032x}"),
            resumed,
        )
    return resumed


def trace_from_context(ctx: Context | None) -> Trace | None:
    return get_value(_TRACE_KEY, ctx or Context())
