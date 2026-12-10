"""Remote transcription construction and request contracts."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
from pathlib import PurePath
from threading import Event
from typing import Any, Mapping

from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient
from rag_agentic.models.protocols.openai_chat_audio_client import OpenAIChatAudioClient
from rag_agentic.models.protocols.openai_transcriptions_client import (
    OpenAITranscriptionsClient,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.security import validate_url_for_ssrf
from rag_agentic.models.transcription_contracts import (
    TranscriptionAPI,
    TranscriptionRejectedError,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionsSettings,
)

logger = logging.getLogger(__name__)
_language_hint: ContextVar[str] = ContextVar("rag_agentic_asr_language", default="")


@dataclass
class TranscriptionConfig:
    source: str = ""
    base_url: str = ""
    model_name: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    provider: str = ""
    spec: Mapping[str, Any] | None = None
    extra_config: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict, repr=False)


def config_from_model(model: Mapping[str, Any] | None) -> TranscriptionConfig | None:
    """Map persisted model-row fields consumed by Go's ``ConfigFromModel``."""
    if model is None:
        return None
    parameters = model.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        raise ValueError("model parameters must be an object")
    extra = parameters.get("extra_config") or {}
    headers = parameters.get("custom_headers") or {}
    spec = parameters.get("spec")
    if not isinstance(extra, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in extra.items()
    ):
        raise ValueError("model parameters extra_config must contain string values")
    if not isinstance(headers, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in headers.items()
    ):
        raise ValueError("model parameters custom_headers must contain string values")
    if spec is not None and not isinstance(spec, Mapping):
        raise ValueError("model parameters spec must be an object")

    def string_value(value: Any, name: str) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string")
        return value

    return TranscriptionConfig(
        source=string_value(model.get("source"), "model.source"),
        base_url=string_value(parameters.get("base_url"), "model parameters base_url"),
        model_name=string_value(model.get("name"), "model.name"),
        api_key=string_value(parameters.get("api_key"), "model parameters api_key"),
        model_id=string_value(model.get("id"), "model.id"),
        provider=string_value(parameters.get("provider"), "model parameters provider"),
        spec=spec,
        extra_config=dict(extra),
        custom_headers=dict(headers),
    )


@contextmanager
def using_transcription_language(language: str):
    """Set a language hint for transcription calls in this async/thread context."""
    value = language.strip()
    if value.casefold() == "auto":
        value = ""
    token = _language_hint.set(value)
    try:
        yield
    finally:
        _language_hint.reset(token)


def _language() -> str:
    value = _language_hint.get().strip()
    return "" if value.casefold() == "auto" else value


class ProtocolTranscriber:
    def __init__(
        self,
        client,
        settings: TranscriptionsSettings,
        *,
        model_name: str,
        model_id: str,
        provider_name: str,
        endpoint: str,
    ):
        self.client = client
        self.settings = settings
        self.model_name = model_name
        self.model_id = model_id
        self.provider_name = provider_name
        self.endpoint = endpoint

    def get_model_name(self) -> str:
        return self.model_name

    def get_model_id(self) -> str:
        return self.model_id

    def transcribe(
        self,
        audio: bytes,
        file_name: str,
        *,
        cancellation_event: Event | None = None,
    ) -> TranscriptionResult:
        if not audio:
            raise ValueError("audio bytes are empty")
        if self.settings.max_file_bytes > 0 and len(audio) > self.settings.max_file_bytes:
            size_mb = len(audio) / (1 << 20)
            limit_mb = self.settings.max_file_bytes >> 20
            raise TranscriptionRejectedError(
                f"{self.model_name} transcription: the audio is {size_mb:.1f} MB; "
                f"{self.provider_name} accepts at most {limit_mb} MB per file"
            )
        if not file_name:
            file_name = "audio.mp3"
        if self.settings.formats:
            extension = PurePath(file_name.replace("\\", "/")).suffix.lstrip(".").lower()
            if extension not in self.settings.formats:
                formats = "/".join(self.settings.formats)
                raise TranscriptionRejectedError(
                    f"{self.model_name} transcription: {self.provider_name} accepts "
                    f"{formats} audio, not {file_name!r}"
                )
        logger.info(
            "[ASR] transcribing model=%s endpoint=%s size=%d file=%s",
            self.model_name,
            self.endpoint,
            len(audio),
            file_name,
        )
        try:
            result = self.client.transcribe(
                TranscriptionRequest(audio=audio, file_name=file_name, language=_language()),
                cancellation_event=cancellation_event,
            )
        except TranscriptionRejectedError:
            raise
        except Exception as exc:
            raise RuntimeError(f"ASR transcription request failed: {exc}") from exc
        logger.info("[ASR] transcription completed, text length=%d", len(result.text))
        return result


def create_remote_transcriber(
    config: TranscriptionConfig,
    *,
    runtime: ModelRuntime | None = None,
):
    """Resolve a remote ASR model and construct its catalog-selected protocol."""
    if config is None:
        raise ValueError("asr config is nil")
    if not config.model_name.strip():
        raise ValueError("model name is required")
    runtime = runtime or ModelRuntime()
    resolved = runtime.resolve_transcription(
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
    try:
        validate_url_for_ssrf(resolved.base_url)
    except ValueError as exc:
        raise ValueError(f"base URL SSRF check failed: {exc}") from exc
    endpoint = resolved.endpoint
    endpoint.client = SSRFHTTPClient(
        HTTPClientConfig(timeout=resolved.settings.request_timeout_seconds)
    )
    if resolved.protocol == TranscriptionAPI.OPENAI:
        client = OpenAITranscriptionsClient(endpoint, resolved.settings)
    elif resolved.protocol == TranscriptionAPI.CHAT_AUDIO:
        client = OpenAIChatAudioClient(endpoint, resolved.settings)
    else:
        raise ValueError(
            f"unsupported transcription api {resolved.protocol!s} "
            f"for provider {resolved.provider}"
        )
    provider_names = {
        "aliyun": "Alibaba Cloud DashScope",
        "gpustack": "GPUStack",
        "litellm": "LiteLLM",
        "mimo": "Xiaomi MiMo",
        "minimax": "MiniMax",
        "openai": "OpenAI",
        "openrouter": "OpenRouter",
        "requesty": "Requesty",
        "siliconflow": "SiliconFlow",
        "zhipu": "Zhipu BigModel",
        "generic": "generic endpoint",
    }
    transcriber = ProtocolTranscriber(
        client,
        resolved.settings,
        model_name=config.model_name,
        model_id=config.model_id,
        provider_name=provider_names.get(resolved.provider, resolved.provider),
        endpoint=resolved.base_url,
    )
    from rag_agentic.models.transcription_langfuse import wrap_langfuse_transcriber

    return wrap_langfuse_transcriber(transcriber)
