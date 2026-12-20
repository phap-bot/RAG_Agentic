"""Vision language adapters ported from Tencent/WeKnora internal/models/vlm.

The Go implementation remains the behavioral reference during staged
migration. Original project attribution and terms are retained in LICENSE.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import string
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from threading import Event
from typing import Mapping
from urllib.parse import quote

from PIL import Image
from opentelemetry import context as otel_context

from rag_agentic.models.api import ImageURL, Message, MessageContentPart, Options
from rag_agentic.models.deadline import DeadlineEvent
from rag_agentic.models.embedding_concurrency import gate_named
from rag_agentic.models.endpoint import Endpoint, ResponseTooLargeError
from rag_agentic.models.http_transport import HTTPError
from rag_agentic.models.llm_debug import LLMCallRecord, RecordSection
from rag_agentic.models.protocols.ollama_client import OllamaChatClient
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.security import validate_url_for_ssrf
from rag_agentic.tracing.langfuse import GenerationOptions, Manager, TokenUsage, get_manager

logger = logging.getLogger(__name__)
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_MAX_TOKENS = 5000
DEFAULT_TEMPERATURE = 0.1
MAX_RESPONSE_BYTES = 64 << 20
MAX_CLOUD_ERROR_PREVIEW_BYTES = 4 << 10
WEKNORA_CLOUD_PATH = "/api/v1/chat/completions"
_NONCE_CHARS = string.ascii_letters + string.digits


@dataclass(slots=True)
class PredictOptions:
    """Optional per-call VLM options; None preserves provider defaults."""

    thinking: bool | None = None
    reject_truncated: bool = False


class VLMTruncatedCompletion(RuntimeError):
    """The provider stopped before returning a complete answer."""


@dataclass(slots=True)
class VLMConfig:
    source: str = "remote"
    base_url: str = ""
    model_name: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    interface_type: str = "openai"
    provider: str = ""
    max_concurrency: int = 0
    extra: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict)
    override: Mapping | None = None
    app_id: str = ""
    app_secret: str = field(default="", repr=False)


def _positive_env_int(name: str, fallback: int, environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    try:
        value = int(env.get(name, "").strip())
    except ValueError:
        return fallback
    return value if value > 0 else fallback


def vlm_http_timeout(environ: Mapping[str, str] | None = None) -> int:
    return _positive_env_int("VLM_HTTP_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, environ)


def vlm_max_tokens(environ: Mapping[str, str] | None = None) -> int:
    return _positive_env_int("VLM_MAX_TOKENS", DEFAULT_MAX_TOKENS, environ)


def detect_image_mime(data: bytes) -> str:
    """Match Go content sniffing for common images; unknown data defaults PNG."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def prepare_vlm_image(data: bytes) -> bytes:
    """Convert grayscale, palette, or CMYK images to color channels."""
    if not data:
        return data
    try:
        from io import BytesIO

        with Image.open(BytesIO(data)) as source:
            if source.mode in ("RGB", "RGBA"):
                return data
            source.load()
            converted = source.convert("RGBA" if "transparency" in source.info else "RGB")
            output = BytesIO()
            if (source.format or "").upper() == "PNG":
                converted.save(output, format="PNG")
            else:
                if converted.mode == "RGBA":
                    background = Image.new("RGB", converted.size, "white")
                    background.paste(converted, mask=converted.getchannel("A"))
                    converted = background
                converted.save(output, format="JPEG", quality=85)
            return output.getvalue()
    except Exception:
        # Go falls back to original bytes if image preparation fails.
        return data


class RemoteAPIVLM:
    """Vision request carried by the catalog-selected chat protocol."""

    def __init__(self, chat, *, model_name: str, model_id: str,
                 temperature: float = DEFAULT_TEMPERATURE,
                 max_tokens: int = DEFAULT_MAX_TOKENS,
                 timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS):
        self.chat = chat
        self.model_name = model_name
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds

    def get_model_name(self) -> str:
        return self.model_name

    def get_model_id(self) -> str:
        return self.model_id

    def output_limit(self, options: PredictOptions | None = None) -> int:
        """Return the protocol-adjusted budget used for governance admission."""
        chat_options = self._chat_options(options)
        resolve = getattr(self.chat, "output_limit", None)
        output = resolve(chat_options) if callable(resolve) else 0
        return output if output > 0 else vlm_max_tokens()

    def predict(self, image_bytes: list[bytes], prompt: str,
                options: PredictOptions | None = None, *, cancellation_event: Event | None = None) -> str:
        return self.predict_with_options(image_bytes, prompt, options, cancellation_event=cancellation_event)

    def predict_with_options(self, image_bytes: list[bytes], prompt: str,
                              options: PredictOptions | None = None, *,
                              cancellation_event: Event | None = None) -> str:
        parts = [MessageContentPart(type="text", text=prompt)]
        total_size = 0
        for raw in image_bytes:
            if not raw:
                continue
            prepared = prepare_vlm_image(raw)
            total_size += len(prepared)
            uri = f"data:{detect_image_mime(prepared)};base64,{base64.b64encode(prepared).decode('ascii')}"
            parts.append(MessageContentPart(type="image_url", image_url=ImageURL(url=uri)))
        if image_bytes and total_size == 0:
            raise ValueError("VLM request requires a non-empty image")
        chat_options = self._chat_options(options)
        chat_options.require_image_input = total_size > 0
        max_tokens = chat_options.max_tokens
        logger.info("[VLM] Calling chat protocol, model=%s, numImages=%d, totalImageSize=%d",
                    self.model_name, len(image_bytes), total_size)
        request_cancellation = DeadlineEvent(
            cancellation_event,
            self.timeout_seconds if self.timeout_seconds > 0 else DEFAULT_TIMEOUT_SECONDS,
        )
        try:
            response = self.chat.chat(
                [Message(role="user", multi_content=parts)], chat_options,
                cancellation_event=request_cancellation,
            )
        except Exception as exc:
            raise RuntimeError(f"VLM request: {exc}") from exc
        if response.finish_reason == "length":
            raise VLMTruncatedCompletion(
                f"VLM completion truncated at {max_tokens} tokens (finish_reason=length)"
            )
        if options and options.reject_truncated and response.finish_reason == "incomplete":
            raise VLMTruncatedCompletion("VLM completion truncated (finish_reason=incomplete)")
        return response.content

    def _chat_options(self, options: PredictOptions | None) -> Options:
        return Options(
            temperature=self.temperature,
            max_tokens=vlm_max_tokens(),
            thinking=options.thinking if options else None,
        )


class OllamaVLM:
    """Local Ollama vision adapter using the shared service lifecycle."""

    def __init__(self, config: VLMConfig, service: OllamaService):
        self.model_name, self.model_id, self.service = config.model_name, config.model_id, service
        self.client = OllamaChatClient(
            Endpoint(base_url=service.base_url, model=config.model_name, model_id=config.model_id),
            service=service, chat_timeout=vlm_http_timeout(),
        )

    def get_model_name(self) -> str:
        return self.model_name

    def get_model_id(self) -> str:
        return self.model_id

    def predict(self, image_bytes: list[bytes], prompt: str,
                options: PredictOptions | None = None, *, cancellation_event: Event | None = None) -> str:
        return self.predict_with_options(image_bytes, prompt, options, cancellation_event=cancellation_event)

    def predict_with_options(self, image_bytes: list[bytes], prompt: str,
                              options: PredictOptions | None = None, *,
                              cancellation_event: Event | None = None) -> str:
        images = [image for image in image_bytes if image]
        message = Message(
            role="user", content=prompt,
            images=["data:image/png;base64," + base64.b64encode(image).decode("ascii")
                    for image in images],
        )
        chat_options = Options(
            temperature=DEFAULT_TEMPERATURE,
            thinking=options.thinking if options else None,
        )
        try:
            response = self.client.chat([message], chat_options, cancellation_event=cancellation_event)
        except Exception as exc:
            raise RuntimeError(f"Ollama VLM request: {exc}") from exc
        if response.finish_reason == "length":
            raise VLMTruncatedCompletion("VLM completion truncated (done_reason=length)")
        return response.content


def sign_weknora_cloud_request(app_id: str, api_key: str, request_id: str,
                               body_json: str, *, timestamp: int | None = None,
                               nonce: str | None = None) -> dict[str, str]:
    """Create signed headers using the Go canonicalization contract."""
    timestamp = int(datetime.now(timezone.utc).timestamp()) if timestamp is None else timestamp
    nonce = nonce or "".join(secrets.choice(_NONCE_CHARS) for _ in range(16))
    body_md5 = hashlib.md5((body_json or "{}").encode("utf-8")).hexdigest()
    parameters = {
        "x-appid": app_id, "x-api-key": api_key, "x-request-id": request_id,
        "x-timestamp": str(timestamp), "x-nonce": nonce, "body": body_md5,
    }
    canonical = "&".join(
        f"{quote(key, safe='-_.~')}={quote(value, safe='-_.~')}"
        for key, value in sorted(parameters.items())
    )
    return {
        "X-APPID": app_id, "X-API-Key": api_key, "X-Request-ID": request_id,
        "X-Timestamp": str(timestamp), "X-Nonce": nonce,
        "X-Signature": hashlib.md5(canonical.encode("utf-8")).hexdigest(),
    }


class WeKnoraCloudVLM:
    """Signed cloud adapter; the endpoint has no thinking control."""

    def __init__(self, config: VLMConfig, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS):
        if not config.app_id:
            raise ValueError("WeKnoraCloud VLM: AppID is required")
        if not config.app_secret:
            raise ValueError("WeKnoraCloud VLM: AppSecret is required")
        self.model_name, self.model_id = config.model_name, config.model_id
        self.remote_model_name = str(config.extra.get("remote_model_name", "")).strip()
        self.app_id, self.api_key = config.app_id, config.app_secret
        self.base_url = config.base_url.rstrip("/")
        if self.base_url:
            validate_url_for_ssrf(self.base_url)
        self.timeout_seconds = timeout_seconds
        self.endpoint = Endpoint(base_url=self.base_url, user_agent="WeKnora")

    def get_model_name(self) -> str:
        return self.model_name

    def get_model_id(self) -> str:
        return self.model_id

    def predict(self, image_bytes: list[bytes], prompt: str,
                options: PredictOptions | None = None, *, cancellation_event: Event | None = None) -> str:
        return self.predict_with_options(image_bytes, prompt, options, cancellation_event=cancellation_event)

    def predict_with_options(self, image_bytes: list[bytes], prompt: str,
                              options: PredictOptions | None = None, *,
                              cancellation_event: Event | None = None) -> str:
        parts = [{"type": "text", "text": prompt}]
        for raw in image_bytes:
            if raw:
                uri = f"data:{detect_image_mime(raw)};base64,{base64.b64encode(raw).decode('ascii')}"
                parts.append({"type": "image_url", "image_url": {"url": uri}})
        body = {
            "model": self.remote_model_name or self.model_name,
            "messages": [{"role": "user", "content": parts}],
            "max_tokens": DEFAULT_MAX_TOKENS, "temperature": DEFAULT_TEMPERATURE,
            "stream": False,
        }
        request_id = str(uuid.uuid4())

        def auth(headers: dict[str, str], body_bytes: bytes) -> None:
            headers.update(sign_weknora_cloud_request(
                self.app_id, self.api_key, request_id, body_bytes.decode("utf-8")
            ))

        self.endpoint.auth = auth
        url = self.base_url + WEKNORA_CLOUD_PATH
        try:
            response = self.endpoint.do(
                self.endpoint.new_request(url, body), timeout=self.timeout_seconds,
                cancellation_event=cancellation_event,
            )
        except HTTPError as exc:
            preview = exc.body.encode("utf-8")[:MAX_CLOUD_ERROR_PREVIEW_BYTES].decode("utf-8", errors="ignore")
            raise RuntimeError(f"weknoracloud VLM: status {exc.status}: {preview}") from exc
        except Exception as exc:
            raise RuntimeError(f"weknoracloud VLM: do request: {exc}") from exc
        try:
            if response.status != 200:
                preview = response.read(MAX_CLOUD_ERROR_PREVIEW_BYTES).decode("utf-8", errors="ignore")
                raise RuntimeError(f"weknoracloud VLM: status {response.status}: {preview}")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ResponseTooLargeError(
                    f"response exceeds maximum size ({MAX_RESPONSE_BYTES} bytes)"
                )
        finally:
            response.close()
        try:
            decoded = json.loads(raw)
            choices = decoded.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("weknoracloud VLM: no choices in response")
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise VLMTruncatedCompletion(
                    f"VLM completion truncated at {DEFAULT_MAX_TOKENS} tokens (finish_reason=length)"
                )
            content = choice.get("message", {}).get("content", "")
            if not isinstance(content, str):
                raise ValueError("weknoracloud VLM: response content must be a string")
            return content
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"weknoracloud VLM: unmarshal: {exc}") from exc


class DebugVLM:
    """Write the same opt-in prompt/result record as Go's debugVLM."""

    def __init__(self, inner, debug_logger):
        self._inner = inner
        self._logger = debug_logger

    @property
    def inner(self):
        return self._inner

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def output_limit(self, options: PredictOptions | None = None) -> int:
        return vlm_output_limit(self._inner, options)

    def predict(self, image_bytes, prompt, options=None, *, cancellation_event=None):
        return self.predict_with_options(
            image_bytes, prompt, options, cancellation_event=cancellation_event
        )

    def predict_with_options(
        self, image_bytes, prompt, options=None, *, cancellation_event=None
    ):
        started = time.monotonic()
        response = ""
        error = None
        try:
            method = getattr(self._inner, "predict_with_options", None)
            if method is None:
                method = self._inner.predict
            if cancellation_event is None:
                response = method(image_bytes, prompt, options)
            else:
                response = method(
                    image_bytes,
                    prompt,
                    options,
                    cancellation_event=cancellation_event,
                )
            return response
        except Exception as exc:
            error = exc
            raise
        finally:
            total_size = sum(len(image) for image in image_bytes)
            record = LLMCallRecord(
                call_type="VLM",
                model=self.get_model_name(),
                duration_seconds=time.monotonic() - started,
                sections=[
                    RecordSection(
                        "Input",
                        f"Images: count={len(image_bytes)}, total_size={total_size} bytes\n\n"
                        f"[prompt]\n{prompt}\n",
                    )
                ],
                error=str(error) if error is not None else "",
            )
            if response:
                record.sections.append(RecordSection("Response", response))
            self._logger.log(record)


class LangfuseVLM:
    """Record VLM calls without attaching raw image data to traces."""

    def __init__(self, inner, manager: Manager | None = None):
        self._inner, self._manager = inner, manager

    @property
    def inner(self):
        return self._inner

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def output_limit(self, options: PredictOptions | None = None) -> int:
        return vlm_output_limit(self._inner, options)

    def predict(self, image_bytes: list[bytes], prompt: str,
                options: PredictOptions | None = None, *, cancellation_event: Event | None = None) -> str:
        return self.predict_with_options(image_bytes, prompt, options, cancellation_event=cancellation_event)

    def predict_with_options(self, image_bytes: list[bytes], prompt: str,
                              options: PredictOptions | None = None, *,
                              cancellation_event: Event | None = None) -> str:
        manager = self._manager or get_manager()
        if manager is None or not manager.enabled:
            return self._call_inner(image_bytes, prompt, options, cancellation_event)
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="vlm.predict", model=self.get_model_name(),
                input={"prompt": prompt, "image_count": len(image_bytes)},
                metadata={
                    "model_id": self.get_model_id(), "image_count": len(image_bytes),
                    "image_bytes_total": sum(map(len, image_bytes)),
                },
            ),
        )
        token = otel_context.attach(ctx)
        try:
            result = self._call_inner(image_bytes, prompt, options, cancellation_event)
        except BaseException as exc:
            generation.finish(
                "", TokenUsage(input=len(prompt) // 4 + 1, unit="TOKENS"), exc
            )
            raise
        finally:
            otel_context.detach(token)
        prompt_tokens, output_tokens = len(prompt) // 4 + 1, len(result) // 4
        generation.finish(
            result,
            TokenUsage(input=prompt_tokens, output=output_tokens,
                       total=prompt_tokens + output_tokens, unit="TOKENS"),
        )
        return result

    def _call_inner(self, images, prompt, options, cancellation_event):
        method = getattr(self._inner, "predict_with_options", None)
        if method is None:
            method = self._inner.predict
        if cancellation_event is None:
            return method(images, prompt, options)
        return method(images, prompt, options, cancellation_event=cancellation_event)


class ConcurrencyVLM:
    """Use the common per-model gate for background VLM inference."""

    def __init__(self, inner, limit: int = 0):
        self._inner, self._limit = inner, limit

    def get_model_name(self):
        return self._inner.get_model_name()

    def get_model_id(self):
        return self._inner.get_model_id()

    def output_limit(self, options: PredictOptions | None = None) -> int:
        return vlm_output_limit(self._inner, options)

    def predict(self, image_bytes, prompt, options=None, *, cancellation_event=None):
        return self.predict_with_options(
            image_bytes, prompt, options, cancellation_event=cancellation_event
        )

    def predict_with_options(self, image_bytes, prompt, options=None, *, cancellation_event=None):
        release = gate_named(
            self.get_model_id(), self.get_model_name(), self._limit,
            cancellation_event=cancellation_event,
        )
        try:
            method = getattr(self._inner, "predict_with_options", None)
            if method is None:
                method = self._inner.predict
            if cancellation_event is None:
                return method(image_bytes, prompt, options)
            return method(
                image_bytes, prompt, options, cancellation_event=cancellation_event
            )
        finally:
            release()


def create_vlm(config: VLMConfig, *, runtime: ModelRuntime | None = None,
               ollama_service: OllamaService | None = None,
               manager: Manager | None = None):
    """Resolve one VLM provider and apply the shared observability/gate layers."""
    interface, source = config.interface_type.strip().lower(), config.source.strip().lower()
    if interface == "ollama" or source == "local":
        service = ollama_service or OllamaService(config.base_url or None)
        vlm = OllamaVLM(config, service)
    elif (config.provider.strip().lower() in {"weknoracloud", "weknora-cloud"}
          or "weknora.weixin.qq.com" in config.base_url.lower()):
        runtime = runtime or ModelRuntime()
        cloud_config = replace(
            config,
            base_url=(
                config.base_url
                or runtime.default_base_url("weknoracloud", "VLLM")
            ),
        )
        vlm = WeKnoraCloudVLM(cloud_config, timeout_seconds=vlm_http_timeout())
    else:
        runtime = runtime or ModelRuntime()
        resolved = runtime.resolve(ModelRef(
            provider=config.provider, model=config.model_name, base_url=config.base_url,
            api_key=config.api_key, model_id=config.model_id, extra=config.extra,
            custom_headers=config.custom_headers, override=config.override,
            max_concurrency=config.max_concurrency, model_type="VLLM",
        ))
        try:
            temperature = float(config.extra.get("temperature", DEFAULT_TEMPERATURE))
        except (TypeError, ValueError):
            temperature = DEFAULT_TEMPERATURE
        vlm = RemoteAPIVLM(
            resolved.create_protocol_client(),
            model_name=config.model_name or resolved.model,
            model_id=config.model_id, temperature=temperature,
            max_tokens=vlm_max_tokens(), timeout_seconds=vlm_http_timeout(),
        )
        # The VLM path has a larger, independently configurable budget than
        # interactive chat. Protocol adapters expose this shared call timeout.
        if hasattr(vlm.chat, "chat_timeout"):
            vlm.chat.chat_timeout = vlm_http_timeout()
    from rag_agentic.models.chat_debug import get_default_llm_debug_logger

    debug_logger = get_default_llm_debug_logger()
    if debug_logger.enabled:
        vlm = DebugVLM(vlm, debug_logger)
    manager = manager or get_manager()
    if manager is not None and manager.enabled:
        vlm = LangfuseVLM(vlm, manager)
    return ConcurrencyVLM(vlm, config.max_concurrency)


def vlm_output_limit(vlm, options: PredictOptions | None = None) -> int:
    """Resolve a VLM's protocol-aware output budget through its decorators."""
    resolve = getattr(vlm, "output_limit", None)
    output = resolve(options) if callable(resolve) else 0
    return output if output > 0 else vlm_max_tokens()
