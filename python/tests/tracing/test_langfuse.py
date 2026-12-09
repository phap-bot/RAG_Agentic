import json
from datetime import datetime, timezone

from opentelemetry import context as otel_context
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag_agentic.tracing.langfuse import (
    GenerationOptions,
    LangfuseConfig,
    SpanOptions,
    TokenUsage,
    TraceOptions,
    attach_traceparent,
    load_config_from_env,
    traceparent_from_context,
    init,
)


def test_config_defaults_and_env_duration(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", " pk ")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", " sk ")
    monkeypatch.setenv("LANGFUSE_FLUSH_INTERVAL", "500ms")
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0")
    config = load_config_from_env()
    assert config.enabled is True
    assert config.host == "https://cloud.langfuse.com"
    assert config.flush_interval == 0.5
    assert config.sample_rate == 1.0
    assert config.public_key == "pk"
    monkeypatch.setenv("LANGFUSE_FLUSH_INTERVAL", "1m30.5s")
    assert load_config_from_env().flush_interval == 90.5


def test_disabled_manager_is_safe_noop():
    manager, error = init(LangfuseConfig(enabled=False))
    assert error is None
    ctx, trace = manager.start_trace(
        otel_context.Context(), TraceOptions(name="ignored")
    )
    trace.finish({"ok": True})
    _, generation = manager.start_generation(
        ctx, GenerationOptions(name="llm", model="m")
    )
    generation.finish("out")
    assert manager.shutdown() is None


def test_trace_generation_hierarchy_metadata_usage_and_completion_time():
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    ctx, trace = manager.start_trace(
        otel_context.Context(),
        TraceOptions(name="request", metadata={"request_id": "r1"}, input={"q": "hi"}),
    )
    ctx, span = manager.start_span(
        ctx, SpanOptions(name="agent", metadata={"stage": "plan"})
    )
    _, generation = manager.start_generation(
        ctx,
        GenerationOptions(
            name="chat", model="gpt-test", input=[{"role": "user", "content": "hi"}]
        ),
    )
    generation.mark_completion_start(
        datetime(2025, 1, 2, 3, 4, 5, 6000, tzinfo=timezone.utc)
    )
    generation.finish("hello", TokenUsage(input=3, output=4, total=7))
    span.finish("done", metadata={"outcome": "ok"})
    trace.finish("hello", metadata={"status": 200})

    spans = {span.name: span for span in exporter.get_finished_spans()}
    root, agent, chat = spans["request"], spans["agent"], spans["chat"]
    assert root.context.trace_id == agent.context.trace_id == chat.context.trace_id
    assert agent.parent.span_id == root.context.span_id
    assert chat.parent.span_id == agent.context.span_id
    assert (
        root.attributes["langfuse.trace.metadata"] == '{"request_id":"r1","status":200}'
    )
    assert (
        agent.attributes["langfuse.observation.metadata"]
        == '{"stage":"plan","outcome":"ok"}'
    )
    assert json.loads(chat.attributes["langfuse.observation.usage_details"]) == {
        "input": 3,
        "output": 4,
        "total": 7,
    }
    assert (
        chat.attributes["langfuse.observation.completion_start_time"]
        == "2025-01-02T03:04:05.006Z"
    )
    manager.shutdown()


def test_generation_without_trace_creates_and_finishes_root():
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    _, generation = manager.start_generation(
        otel_context.Context(), GenerationOptions(name="llm", model="m")
    )
    generation.finish("answer")
    spans = exporter.get_finished_spans()
    assert {span.attributes["langfuse.observation.type"] for span in spans} == {
        "trace",
        "generation",
    }
    root = next(
        s for s in spans if s.attributes["langfuse.observation.type"] == "trace"
    )
    child = next(
        s for s in spans if s.attributes["langfuse.observation.type"] == "generation"
    )
    assert child.parent.span_id == root.context.span_id
    assert len({s.context.trace_id for s in spans}) == 1
    manager.shutdown()


def test_attach_and_export_traceparent_preserves_trace_identity():
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    ctx, trace = manager.start_trace(otel_context.Context(), TraceOptions(name="root"))
    header = traceparent_from_context(ctx, manager)
    assert header.startswith("00-")
    trace.finish()
    resumed = attach_traceparent(otel_context.Context(), header, manager)
    _, span = manager.start_span(resumed, SpanOptions(name="follow-up"))
    span.finish()
    follow = next(s for s in exporter.get_finished_spans() if s.name == "follow-up")
    assert f"{follow.context.trace_id:032x}" == header.split("-")[1]
    manager.shutdown()


def test_config_validation_requires_credentials_when_enabled():
    manager, error = init(LangfuseConfig(enabled=True, host="https://example.com"))
    assert manager is None
    assert "public_key and secret_key" in str(error)


def test_generation_error_sets_otel_error_status():
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    _, generation = manager.start_generation(
        otel_context.Context(), GenerationOptions(name="llm", model="m")
    )
    generation.finish(error=RuntimeError("provider failed"))
    failed = next(s for s in exporter.get_finished_spans() if s.name == "llm")
    assert failed.status.status_code.name == "ERROR"
    assert failed.status.description == "provider failed"
    manager.shutdown()


def test_start_child_span_does_not_create_untraced_root():
    exporter = InMemorySpanExporter()
    manager, error = init(
        LangfuseConfig(
            enabled=True,
            host="http://localhost",
            public_key="pk",
            secret_key="sk",
            _test_exporter=exporter,
        )
    )
    assert error is None
    ctx, child = manager.start_child_span(
        otel_context.Context(), SpanOptions(name="poll")
    )
    child.finish()
    assert ctx == otel_context.Context()
    assert exporter.get_finished_spans() == ()
    manager.shutdown()


def test_otlp_exporter_uses_langfuse_endpoint_auth_and_version_headers(monkeypatch):
    import rag_agentic.tracing.langfuse as langfuse

    captured = {}

    class FakeExporter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def export(self, spans):
            return None

        def shutdown(self):
            pass

        def force_flush(self, timeout_millis=30000):
            return True

    monkeypatch.setattr(langfuse, "OTLPSpanExporter", FakeExporter)
    manager, error = langfuse.init(
        LangfuseConfig(
            enabled=True,
            host="https://trace.example/",
            public_key="public",
            secret_key="secret",
            request_timeout=4,
        )
    )
    assert error is None
    assert captured["endpoint"] == "https://trace.example/api/public/otel/v1/traces"
    headers = captured["headers"]
    assert (
        headers["Authorization"]
        == "Basic " + __import__("base64").b64encode(b"public:secret").decode()
    )
    assert headers["x-langfuse-ingestion-version"] == "4"
    assert headers["x-langfuse-sdk-name"] == "python"
    assert headers["x-langfuse-sdk-version"] == "4.0.0"
    assert captured["timeout"] == 4
    manager.shutdown()
