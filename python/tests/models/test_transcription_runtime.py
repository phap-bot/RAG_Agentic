import json
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.openai_chat_audio_client import OpenAIChatAudioClient
from rag_agentic.models.runtime import ModelRuntime, ModelRef
from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.models.transcription_contracts import (
    TranscriptionRejectedError,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionsSettings,
)
from rag_agentic.models.transcription_langfuse import LangfuseTranscriber
from rag_agentic.models.transcription_runtime import (
    TranscriptionConfig,
    config_from_model,
    create_remote_transcriber,
    using_transcription_language,
)


class LocalAPI:
    def __init__(self, handler):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        set_ssrf_whitelist_from_raw("127.0.0.1")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def test_catalog_asr_rows_resolve_their_catalog_protocols():
    runtime = ModelRuntime()
    catalog = runtime._providers
    count = 0
    for provider, models in catalog.items():
        for model in models:
            if str(model.get("type", "")).casefold() != "asr":
                continue
            name = model.get("id") or str(model.get("match", "")).replace("*", "snapshot")
            if "unsupported_reason" in (model.get("compat") or {}):
                with pytest.raises(ValueError, match="public file URL"):
                    runtime.resolve_transcription(
                        ModelRef(
                            provider=provider,
                            model=name,
                            base_url="https://asr.example.test/v1",
                            api_key="test-key",
                        )
                    )
                continue
            resolved = runtime.resolve_transcription(
                ModelRef(
                    provider=provider,
                    model=name,
                    base_url="https://asr.example.test/v1",
                    api_key="test-key",
                )
            )
            assert resolved.cataloged, (provider, name)
            assert resolved.protocol in ("openai-transcriptions", "openai-chat-audio")
            count += 1
    assert count >= 14


def test_openai_multipart_transcription_keeps_filename_language_and_segments():
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured["path"] = self.path
            captured["authorization"] = self.headers.get("Authorization")
            content_type = self.headers["Content-Type"]
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            form = BytesParser(policy=HTTP).parsebytes(
                b"Content-Type: " + content_type.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + raw
            )
            captured["parts"] = {}
            for part in form.iter_parts():
                name = part.get_param("name", header="content-disposition")
                captured["parts"][name] = (
                    part.get_filename(), part.get_payload(decode=True)
                )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"text":" hello ","duration":2.5,"segments":[{"start":0,"end":2.5,"text":" hello "}]}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        transcriber = create_remote_transcriber(
            TranscriptionConfig(
                source="remote",
                provider="openai",
                base_url=api.url + "/v1",
                model_name="whisper-1",
                api_key="secret",
                model_id="asr-row",
            )
        )
        with using_transcription_language("zh"):
            result = transcriber.transcribe(b"RIFF-audio", "meeting.wav")

        assert captured["path"] == "/v1/audio/transcriptions"
        assert captured["authorization"] == "Bearer secret"
        assert captured["parts"]["model"] == (None, b"whisper-1")
        assert captured["parts"]["response_format"] == (None, b"verbose_json")
        assert captured["parts"]["language"] == (None, b"zh")
        assert captured["parts"]["file"] == ("meeting.wav", b"RIFF-audio")
        assert result.text == "hello"
        assert result.duration == 2.5
        assert result.segments[0].text == "hello"
        assert transcriber.get_model_id() == "asr-row"
    finally:
        api.close()


def test_chat_audio_asr_preserves_language_hint_and_encoded_audio():
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured["path"] = self.path
            captured["authorization"] = self.headers.get("Authorization")
            captured["body"] = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"choices":[{"message":{"role":"assistant","content":" hello "}}],"usage":{"seconds":3}}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        transcriber = create_remote_transcriber(
            TranscriptionConfig(
                source="remote",
                provider="aliyun",
                base_url=api.url + "/compatible-mode/v1",
                model_name="qwen3-asr-flash",
                api_key="secret",
            )
        )
        with using_transcription_language("zh"):
            result = transcriber.transcribe(b"RIFF", "clip.wav")

        assert captured["path"] == "/compatible-mode/v1/chat/completions"
        assert captured["authorization"] == "Bearer secret"
        assert captured["body"]["asr_options"] == {"language": "zh"}
        audio = captured["body"]["messages"][0]["content"][0]["input_audio"]["data"]
        assert audio == "data:audio/wav;base64,UklGRg=="
        assert result.text == "hello"
        assert result.duration == 3
    finally:
        api.close()


def test_transcription_config_maps_model_rows_and_refuses_unsupported_catalog_models():
    config = config_from_model(
        {
            "id": "asr-row",
            "name": "whisper-1",
            "source": "remote",
            "parameters": {
                "base_url": "https://api.openai.com/v1",
                "api_key": "secret",
                "provider": "openai",
                "extra_config": {"remote_model_name": "wire-model"},
                "custom_headers": {"X-Tenant": "tenant"},
            },
        }
    )
    assert config.model_id == "asr-row"
    assert config.extra_config["remote_model_name"] == "wire-model"
    assert config.custom_headers["X-Tenant"] == "tenant"

    with pytest.raises(ValueError, match="public file URL"):
        ModelRuntime().resolve_transcription(
            ModelRef(
                provider="aliyun",
                model="paraformer-v2",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key="secret",
            )
        )


def test_transcription_rejects_empty_audio_and_unsupported_file_extensions():
    transcriber = create_remote_transcriber(
        TranscriptionConfig(
            source="remote",
            provider="zhipu",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            model_name="glm-asr-2512",
            api_key="secret",
        )
    )
    with pytest.raises(ValueError, match="audio bytes are empty"):
        transcriber.transcribe(b"", "audio.wav")
    with pytest.raises(ValueError, match="accepts wav/mp3 audio"):
        transcriber.transcribe(b"RIFF", "audio.m4a")


@pytest.mark.parametrize(
    ("provider", "model", "base_path", "expected_path"),
    [
        ("gpustack", "SenseVoiceSmall", "/v1", "/v1/audio/transcriptions"),
        ("litellm", "whisper", "/v1", "/v1/audio/transcriptions"),
        ("generic", "whisper-large-v3", "/v1", "/v1/audio/transcriptions"),
        ("openai", "gpt-4o-transcribe", "/v1", "/v1/audio/transcriptions"),
        ("openrouter", "openai/whisper-large-v3", "/api/v1", "/api/v1/audio/transcriptions"),
        ("minimax", "asr-1.0", "/v1", "/v1/speech_to_text"),
    ],
)
def test_catalog_protocol_wires_openai_compatible_asr_providers(
    provider, model, base_path, expected_path
):
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured["path"] = self.path
            captured["language_header"] = self.headers.get("language")
            content_type = self.headers["Content-Type"]
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            form = BytesParser(policy=HTTP).parsebytes(
                b"Content-Type: " + content_type.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + raw
            )
            captured["parts"] = {}
            for part in form.iter_parts():
                name = part.get_param("name", header="content-disposition")
                captured["parts"][name] = (
                    part.get_filename(), part.get_payload(decode=True)
                )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"text":"recognized"}')

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = create_remote_transcriber(
            TranscriptionConfig(
                source="remote",
                provider=provider,
                base_url=api.url + base_path,
                model_name=model,
                api_key="secret",
            )
        )
        with using_transcription_language("zh"):
            output = client.transcribe(b"RIFF", "clip.wav")

        assert captured["path"] == expected_path
        assert captured["parts"]["file"] == ("clip.wav", b"RIFF")
        assert captured["parts"]["model"] == (None, model.encode())
        assert output.text == "recognized"
        if provider == "minimax":
            assert captured["language_header"] == "zh"
            assert "language" not in captured["parts"]
        elif provider in {"generic", "gpustack", "openai", "openrouter"}:
            assert captured["parts"]["language"] == (None, b"zh")
        else:
            assert "language" not in captured["parts"]
        if provider == "openai" and model == "gpt-4o-transcribe":
            assert "response_format" not in captured["parts"]
    finally:
        api.close()


def test_provider_size_and_encoded_audio_limits_are_local_rejections():
    openai = create_remote_transcriber(
        TranscriptionConfig(
            source="remote",
            provider="openai",
            base_url="https://api.openai.com/v1",
            model_name="whisper-1",
            spec={"compat": {"max_file_bytes": 4}},
        )
    )
    with pytest.raises(TranscriptionRejectedError, match="at most 0 MB"):
        openai.transcribe(b"12345", "clip.mp3")

    qwen = create_remote_transcriber(
        TranscriptionConfig(
            source="remote",
            provider="aliyun",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_name="qwen3-asr-flash",
            spec={"compat": {"max_encoded_bytes": 24}},
        )
    )
    with pytest.raises(TranscriptionRejectedError, match="data URI"):
        qwen.transcribe(b"12345", "clip.wav")


def test_chat_audio_recognizes_windows_style_file_names():
    client = create_remote_transcriber(
        TranscriptionConfig(
            source="remote",
            provider="aliyun",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_name="qwen3-asr-flash",
        )
    )
    body = client.client.build_request_body(
        TranscriptionRequest(b"RIFF", r"C:\\recordings\\meeting.wav")
    )
    data_uri = body["messages"][0]["content"][0]["input_audio"]["data"]
    assert data_uri.startswith("data:audio/wav;base64,")


def test_chat_audio_prefers_resolved_provider_endpoint_and_query():
    client = OpenAIChatAudioClient(
        Endpoint(
            base_url="https://provider.example/v1",
            url="https://provider.example/custom/asr",
            query={"deployment": "voice-model"},
        ),
        TranscriptionsSettings(),
    )

    assert client.url() == (
        "https://provider.example/custom/asr?deployment=voice-model"
    )


class FakeTranscriber:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.current_span = None

    def get_model_name(self):
        return "asr-model"

    def get_model_id(self):
        return "asr-id"

    def transcribe(self, audio, file_name, *, cancellation_event=None):
        from opentelemetry import trace

        self.current_span = trace.get_current_span()
        if self.error:
            raise self.error
        return self.result


def test_langfuse_asr_records_safe_metadata_duration_and_attaches_generation_context():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from rag_agentic.tracing.langfuse import LangfuseConfig, init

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
    inner = FakeTranscriber(
        TranscriptionResult(
            text="hello",
            segments=[TranscriptionSegment(start=0, end=2.25, text="hello")],
        )
    )
    try:
        result = LangfuseTranscriber(inner, manager).transcribe(
            b"secret audio", "a.wav"
        )
        span = next(
            span
            for span in exporter.get_finished_spans()
            if span.name == "asr.transcribe"
            and span.attributes.get("langfuse.observation.type") == "generation"
        )
        assert inner.current_span.get_span_context().span_id == span.context.span_id
        assert result.text == "hello"
        assert json.loads(span.attributes["langfuse.observation.input"]) == {
            "file_name": "a.wav",
            "audio_size": 12,
        }
        assert json.loads(span.attributes["langfuse.observation.output"]) == {
            "text": "hello",
            "segment_count": 1,
            "duration_seconds": 2.25,
        }
        assert json.loads(span.attributes["langfuse.observation.usage_details"]) == {
            "output": 2,
            "total": 2,
            "unit": "SECONDS",
        }
    finally:
        manager.shutdown()
