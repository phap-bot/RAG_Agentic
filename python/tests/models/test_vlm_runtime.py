import base64
import hashlib
import json
from threading import Event
from urllib.parse import quote

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from PIL import Image

from rag_agentic.models.api import ChatResponse
from rag_agentic.models.endpoint import ResponseTooLargeError
from rag_agentic.models.runtime import ModelRuntime
from rag_agentic.models.vlm_runtime import (
    ConcurrencyVLM,
    DebugVLM,
    LangfuseVLM,
    OllamaVLM,
    PredictOptions,
    RemoteAPIVLM,
    VLMConfig,
    VLMTruncatedCompletion,
    WeKnoraCloudVLM,
    create_vlm,
    prepare_vlm_image,
    sign_weknora_cloud_request,
)
from rag_agentic.tracing.langfuse import LangfuseConfig, init


class FakeChat:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.call = None

    def chat(self, messages, options=None, *, cancellation_event=None):
        self.call = (messages, options, cancellation_event)
        if self.error:
            raise self.error
        return self.response


class FakeVLM:
    def __init__(self, result="caption text", error=None):
        self.result, self.error, self.call = result, error, None

    def get_model_name(self):
        return "vision-model"

    def get_model_id(self):
        return "vision-9"

    def predict(self, image_bytes, prompt, options=None):
        self.call = (image_bytes, prompt, options)
        if self.error:
            raise self.error
        return self.result


def manager_and_exporter():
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
    return manager, exporter


def png_bytes(mode="RGB"):
    from io import BytesIO

    image = Image.new(mode, (8, 8), color=0 if mode == "L" else (1, 2, 3))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_langfuse_vlm_records_prompt_image_sizes_usage_and_options():
    manager, exporter = manager_and_exporter()
    image = b"private-image-bytes"
    options = PredictOptions(thinking=False, reject_truncated=True)
    inner = FakeVLM()
    vlm = LangfuseVLM(inner, manager)
    result = vlm.predict_with_options([image, b"x"], "describe 🖼", options)
    span = next(s for s in exporter.get_finished_spans() if s.name == "vlm.predict")
    assert inner.call == ([image, b"x"], "describe 🖼", options)
    assert json.loads(span.attributes["langfuse.observation.input"]) == {
        "prompt": "describe 🖼", "image_count": 2,
    }
    assert json.loads(span.attributes["langfuse.observation.metadata"]) == {
        "model_id": "vision-9", "image_count": 2, "image_bytes_total": len(image) + 1,
    }
    assert "private-image-bytes" not in span.attributes["langfuse.observation.input"]
    assert span.attributes["langfuse.observation.output"] == json.dumps(result)
    usage = json.loads(span.attributes["langfuse.observation.usage_details"])
    assert usage == {
        "input": len("describe 🖼") // 4 + 1,
        "output": len(result) // 4,
        "total": len("describe 🖼") // 4 + 1 + len(result) // 4,
        "unit": "TOKENS",
    }
    manager.shutdown()


def test_langfuse_vlm_records_errors_and_ends_generation():
    manager, exporter = manager_and_exporter()
    inner = FakeVLM(error=RuntimeError("vision endpoint failed"))
    vlm = LangfuseVLM(inner, manager)
    with pytest.raises(RuntimeError, match="vision endpoint failed"):
        vlm.predict([], "prompt")
    span = next(s for s in exporter.get_finished_spans() if s.name == "vlm.predict")
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == "vision endpoint failed"
    assert span.attributes["langfuse.observation.output"] == json.dumps("")
    manager.shutdown()


def test_debug_vlm_records_image_summary_prompt_response_and_error():
    class RecordingLogger:
        enabled = True

        def __init__(self):
            self.records = []

        def log(self, record):
            self.records.append(record)

    logger = RecordingLogger()
    vlm = DebugVLM(FakeVLM(), logger)
    assert vlm.predict([b"one", b"two"], "describe") == "caption text"

    record = logger.records[0]
    assert record.call_type == "VLM"
    assert record.model == "vision-model"
    assert record.duration_seconds >= 0
    assert record.sections[0].title == "Input"
    assert record.sections[0].content == (
        "Images: count=2, total_size=6 bytes\n\n[prompt]\ndescribe\n"
    )
    assert record.sections[1].title == "Response"
    assert record.sections[1].content == "caption text"
    assert record.error == ""

    failing = DebugVLM(FakeVLM(error=RuntimeError("provider failed")), logger)
    with pytest.raises(RuntimeError, match="provider failed"):
        failing.predict([b"image"], "read")
    assert logger.records[-1].error == "provider failed"
    assert not any(section.title == "Response" for section in logger.records[-1].sections)


def test_remote_vlm_builds_multimodal_chat_request_and_honors_options(monkeypatch):
    image = png_bytes()
    chat = FakeChat(ChatResponse(content="recognized", finish_reason="stop"))
    vlm = RemoteAPIVLM(
        chat,
        model_name="vision-model",
        model_id="vision-1",
        temperature=0.1,
        max_tokens=321,
        timeout_seconds=180,
    )
    monkeypatch.setenv("VLM_MAX_TOKENS", "1234")
    result = vlm.predict_with_options([image, b"", b"raw"], "read this", PredictOptions(thinking=False))
    messages, options, _ = chat.call
    assert result == "recognized"
    assert messages[0].role == "user"
    assert messages[0].multi_content[0].text == "read this"
    assert len(messages[0].multi_content) == 3
    assert messages[0].multi_content[1].image_url.url.startswith("data:image/png;base64,")
    assert base64.b64decode(messages[0].multi_content[1].image_url.url.split(",", 1)[1]) == image
    assert messages[0].multi_content[2].image_url.url.startswith("data:image/png;base64,")
    assert options.temperature == 0.1
    assert options.max_tokens == 1234
    assert options.thinking is False
    assert options.require_image_input is True


def test_remote_vlm_rejects_nonempty_image_list_without_image_bytes():
    chat = FakeChat(ChatResponse(content="caption", finish_reason="stop"))
    vlm = RemoteAPIVLM(chat, model_name="vision", model_id="vision-1")

    with pytest.raises(ValueError, match="VLM request requires a non-empty image"):
        vlm.predict([b"", b""], "describe")

    assert chat.call is None


def test_remote_vlm_rejects_truncated_results(monkeypatch):
    chat = FakeChat(ChatResponse(content="partial", finish_reason="length"))
    vlm = RemoteAPIVLM(chat, model_name="vision", model_id="v", temperature=0.1, max_tokens=5000, timeout_seconds=20)
    with pytest.raises(RuntimeError, match="VLM completion truncated"):
        vlm.predict([], "prompt")
    chat.response.finish_reason = "incomplete"
    with pytest.raises(RuntimeError, match="VLM completion truncated"):
        vlm.predict_with_options([], "prompt", PredictOptions(reject_truncated=True))


def test_remote_vlm_enforces_per_call_deadline_and_forwards_caller_cancellation():
    class WaitingChat(FakeChat):
        def chat(self, messages, options=None, *, cancellation_event=None):
            self.call = (messages, options, cancellation_event)
            assert cancellation_event is not None
            assert cancellation_event.wait(timeout=1)
            raise TimeoutError("request cancelled")

    chat = WaitingChat()
    vlm = RemoteAPIVLM(
        chat, model_name="vision", model_id="v", timeout_seconds=0.02
    )
    with pytest.raises(RuntimeError, match="VLM request: request cancelled"):
        vlm.predict([], "prompt")
    deadline = chat.call[2]
    assert deadline.is_set()
    assert deadline._parent is None

    caller_cancellation = Event()
    caller_cancellation.set()
    with pytest.raises(RuntimeError, match="VLM request: request cancelled"):
        vlm.predict([], "prompt", cancellation_event=caller_cancellation)
    assert chat.call[2].is_set()
    assert chat.call[2]._parent is caller_cancellation


def test_vlm_output_limit_uses_chat_protocol_budget_through_wrappers(monkeypatch):
    monkeypatch.setenv("VLM_MAX_TOKENS", "2000")

    class BudgetChat(FakeChat):
        def output_limit(self, options):
            self.output_options = options
            return 18_384 if options.thinking else 0

    chat = BudgetChat(ChatResponse(content="recognized", finish_reason="stop"))
    vlm = RemoteAPIVLM(chat, model_name="vision", model_id="vision-1")
    wrapped = ConcurrencyVLM(LangfuseVLM(vlm), limit=2)

    assert wrapped.output_limit(PredictOptions(thinking=True)) == 18_384
    assert chat.output_options.max_tokens == 2000
    assert chat.output_options.thinking is True
    assert wrapped.output_limit(PredictOptions(thinking=False)) == 2000


def test_vlm_output_limit_falls_back_to_configured_max_tokens(monkeypatch):
    monkeypatch.setenv("VLM_MAX_TOKENS", "7000")
    vlm = RemoteAPIVLM(
        FakeChat(ChatResponse(content="ok", finish_reason="stop")),
        model_name="vision",
        model_id="vision-1",
    )

    assert vlm.output_limit(PredictOptions(thinking=True)) == 7000


def test_prepare_vlm_image_converts_grayscale_to_rgb_channels():
    image = png_bytes("L")
    prepared = prepare_vlm_image(image)
    assert prepared != image
    with Image.open(__import__("io").BytesIO(prepared)) as decoded:
        assert decoded.mode in ("RGBA", "RGB")


def test_weknora_cloud_request_signature_matches_canonical_parameters():
    body = '{"model":"vision","stream":false}'
    headers = sign_weknora_cloud_request(
        "app", "secret", "request-1", body,
        timestamp=1700000000, nonce="abcdefghijklmnop",
    )
    parameters = {
        "x-appid": "app", "x-api-key": "secret", "x-request-id": "request-1",
        "x-timestamp": "1700000000", "x-nonce": "abcdefghijklmnop",
        "body": hashlib.md5(body.encode()).hexdigest(),
    }
    canonical = "&".join(
        f"{quote(key, safe='-_.~')}={quote(value, safe='-_.~')}"
        for key, value in sorted(parameters.items())
    )
    assert headers["X-Signature"] == hashlib.md5(canonical.encode()).hexdigest()
    assert headers["X-APPID"] == "app"
    assert headers["X-API-Key"] == "secret"


def test_remote_vlm_factory_uses_catalog_resolved_chat_protocol(monkeypatch):
    import rag_agentic.models.vlm_runtime as vlm_runtime

    monkeypatch.setattr(vlm_runtime, "validate_url_for_ssrf", lambda _url: None)
    config = VLMConfig(
        source="remote",
        base_url="http://127.0.0.1:8000/v1",
        model_name="vision-model",
        model_id="vision-1",
        provider="generic",
        api_key="secret",
    )
    vlm = create_vlm(config, runtime=ModelRuntime())
    assert vlm.get_model_name() == "vision-model"
    assert vlm.get_model_id() == "vision-1"


def test_vlm_factory_installs_debug_wrapper_before_optional_tracing(monkeypatch):
    import rag_agentic.models.vlm_runtime as vlm_runtime

    class RecordingLogger:
        enabled = True

    class DisabledManager:
        enabled = False

    logger = RecordingLogger()
    monkeypatch.setattr(vlm_runtime, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(
        "rag_agentic.models.chat_debug.get_default_llm_debug_logger",
        lambda: logger,
    )
    vlm = create_vlm(
        VLMConfig(
            source="remote",
            base_url="http://127.0.0.1:8000/v1",
            model_name="vision-model",
            provider="generic",
            api_key="secret",
        ),
        runtime=ModelRuntime(),
        manager=DisabledManager(),
    )

    assert isinstance(vlm, ConcurrencyVLM)
    assert isinstance(vlm._inner, DebugVLM)


def test_remote_vlm_factory_uses_vllm_provider_default_url(monkeypatch):
    import rag_agentic.models.vlm_runtime as vlm_runtime

    monkeypatch.setattr(vlm_runtime, "validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "openai": {
                    "base_urls": {"VLLM": "https://vision-gateway.example/v1"}
                }
            }
        }
    )
    config = VLMConfig(
        source="remote",
        model_name="gpt-5.6",
        model_id="vision-1",
        provider="openai",
        api_key="secret",
    )

    vlm = create_vlm(config, runtime=runtime)

    assert vlm._inner.chat.endpoint.base_url == "https://vision-gateway.example/v1"


def test_ollama_vlm_uses_native_images_and_explicit_thinking():
    service = type("Service", (), {"base_url": "http://localhost:11434"})()
    vlm = OllamaVLM(
        VLMConfig(source="local", model_name="llava", model_id="local-1"),
        service,
    )
    captured = {}

    def chat(messages, options=None, *, cancellation_event=None):
        captured.update(messages=messages, options=options)
        return ChatResponse(content="caption", finish_reason="stop")

    vlm.client.chat = chat
    assert vlm.predict_with_options(
        [b"image", b""], "describe", PredictOptions(thinking=False)
    ) == "caption"
    assert captured["messages"][0].content == "describe"
    assert len(captured["messages"][0].images) == 1
    assert captured["options"].temperature == 0.1
    assert captured["options"].thinking is False


def test_weknora_cloud_vlm_signs_exact_json_and_parses_result(monkeypatch):
    vlm = WeKnoraCloudVLM(
        VLMConfig(
            provider="weknoracloud",
            base_url="https://weknora.weixin.qq.com",
            model_name="vision",
            model_id="cloud-1",
            app_id="app",
            app_secret="secret",
            extra={"remote_model_name": "remote-vision"},
        )
    )
    captured = {}

    class Response:
        status = 200

        def read(self, size=-1):
            return b'{"choices":[{"message":{"content":"cloud caption"},"finish_reason":"stop"}]}'

        def close(self):
            pass

    def do(request, **kwargs):
        captured["request"] = request
        captured["kwargs"] = kwargs
        return Response()

    monkeypatch.setattr(vlm.endpoint, "do", do)
    assert vlm.predict([b"img"], "describe") == "cloud caption"
    request = captured["request"]
    body = json.loads(request.body)
    assert body["model"] == "remote-vision"
    assert body["max_tokens"] == 5000
    assert body["temperature"] == 0.1
    assert body["stream"] is False
    expected = sign_weknora_cloud_request(
        "app", "secret", request.headers["X-Request-ID"],
        request.body.decode("utf-8"),
        timestamp=int(request.headers["X-Timestamp"]),
        nonce=request.headers["X-Nonce"],
    )
    assert request.headers["X-Signature"] == expected["X-Signature"]
    assert captured["kwargs"]["timeout"] == 180


def test_weknora_cloud_vlm_rejects_oversized_success_response(monkeypatch):
    import rag_agentic.models.vlm_runtime as vlm_runtime

    monkeypatch.setattr(vlm_runtime, "MAX_RESPONSE_BYTES", 64)
    vlm = WeKnoraCloudVLM(
        VLMConfig(base_url="https://weknora.weixin.qq.com", model_name="vision",
                  app_id="app", app_secret="secret")
    )

    class Response:
        status = 200

        def read(self, size=-1):
            body = b'{"choices":[{"message":{"content":"ok"}}]}' + b" " * 100
            return body[:size]

        def close(self):
            pass

    monkeypatch.setattr(vlm.endpoint, "do", lambda *_args, **_kwargs: Response())
    with pytest.raises(ResponseTooLargeError, match="response exceeds maximum size"):
        vlm.predict([], "describe")


def test_weknora_cloud_vlm_bounds_error_preview_and_keeps_utf8_valid(monkeypatch):
    import rag_agentic.models.vlm_runtime as vlm_runtime

    monkeypatch.setattr(vlm_runtime, "MAX_CLOUD_ERROR_PREVIEW_BYTES", 8)
    vlm = WeKnoraCloudVLM(
        VLMConfig(base_url="https://weknora.weixin.qq.com", model_name="vision",
                  app_id="app", app_secret="secret")
    )

    class Response:
        status = 502

        def read(self, size=-1):
            return ("错" * 100).encode("utf-8")[:size]

        def close(self):
            pass

    monkeypatch.setattr(vlm.endpoint, "do", lambda *_args, **_kwargs: Response())
    with pytest.raises(RuntimeError, match="status 502") as raised:
        vlm.predict([], "describe")
    assert "�" not in str(raised.value)
    assert len(str(raised.value)) < 80


def test_weknora_cloud_vlm_rejects_truncated_completion(monkeypatch):
    vlm = WeKnoraCloudVLM(
        VLMConfig(base_url="https://weknora.weixin.qq.com", model_name="vision",
                  app_id="app", app_secret="secret")
    )

    class Response:
        status = 200

        def read(self, size=-1):
            return (
                b'{"choices":[{"message":{"content":"partial"},'
                b'"finish_reason":"length"}]}'
            )[:size]

        def close(self):
            pass

    monkeypatch.setattr(vlm.endpoint, "do", lambda *_args, **_kwargs: Response())
    with pytest.raises(VLMTruncatedCompletion, match="finish_reason=length"):
        vlm.predict([], "describe")


def test_create_weknora_cloud_vlm_uses_deployment_vllm_url_when_row_url_is_empty(monkeypatch):
    monkeypatch.setattr("rag_agentic.models.vlm_runtime.validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.reload_overlay({
        "providers": {
            "weknoracloud": {
                "base_urls": {"VLLM": "https://cloud-deployment.example"},
            }
        }
    })

    vlm = create_vlm(
        VLMConfig(
            provider="weknoracloud",
            model_name="vision",
            app_id="app",
            app_secret="secret",
        ),
        runtime=runtime,
    )

    assert vlm._inner.base_url == "https://cloud-deployment.example"


def test_create_weknora_cloud_vlm_row_url_overrides_deployment_vllm_url(monkeypatch):
    monkeypatch.setattr("rag_agentic.models.vlm_runtime.validate_url_for_ssrf", lambda _url: None)
    runtime = ModelRuntime()
    runtime.reload_overlay({
        "providers": {
            "weknoracloud": {
                "base_urls": {"VLLM": "https://cloud-deployment.example"},
            }
        }
    })

    vlm = create_vlm(
        VLMConfig(
            provider="weknoracloud",
            base_url="https://model-row.example",
            model_name="vision",
            app_id="app",
            app_secret="secret",
        ),
        runtime=runtime,
    )

    assert vlm._inner.base_url == "https://model-row.example"


def test_create_weknora_cloud_vlm_uses_builtin_provider_url(monkeypatch):
    monkeypatch.setattr("rag_agentic.models.vlm_runtime.validate_url_for_ssrf", lambda _url: None)

    vlm = create_vlm(
        VLMConfig(
            provider="weknora-cloud",
            model_name="vision",
            app_id="app",
            app_secret="secret",
        ),
        runtime=ModelRuntime(),
    )

    assert vlm._inner.base_url == "https://weknora.weixin.qq.com"


def test_create_azure_openai_vlm_uses_resolved_deployment_endpoint():
    vlm = create_vlm(
        VLMConfig(
            provider="azure_openai",
            base_url="https://resource.openai.azure.com",
            model_name="vision-deployment",
            api_key="azure-secret",
            extra={"api_version": "2025-01-01-preview"},
        ),
        runtime=ModelRuntime(),
    )

    assert isinstance(vlm._inner, RemoteAPIVLM)
    assert vlm._inner.chat.endpoint.url == (
        "https://resource.openai.azure.com/openai/deployments/"
        "vision-deployment/chat/completions"
    )
    assert vlm._inner.chat.endpoint.query == {"api-version": "2025-01-01-preview"}


def test_vlm_concurrency_wrapper_passes_options_once():
    inner = FakeVLM()
    wrapped = ConcurrencyVLM(inner)
    options = PredictOptions(thinking=True)
    assert wrapped.predict_with_options([b"x"], "p", options) == "caption text"
    assert inner.call == ([b"x"], "p", options)
