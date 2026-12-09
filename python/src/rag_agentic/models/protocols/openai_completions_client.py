"""OpenAI Chat Completions HTTP client over the shared Python protocol core.

Ported from ``internal/models/api/openaicompletions/client.go``. Request
conversion, response decoding, stream assembly, and HTTP endpoint behavior stay
in their existing focused modules.
"""

from __future__ import annotations

from dataclasses import replace
import os
from typing import Iterable, Iterator

from rag_agentic.models.api import (
    ChatResponse,
    Message,
    MessageContentPart,
    Options,
    clamp_prompt_cache_key,
)
from rag_agentic.models.endpoint import Endpoint, HTTPError
from rag_agentic.models.protocols.openai_completions import (
    MessageSettings,
    RequestSettings,
    ResponseSettings,
    ThinkingSettings,
    build_request_body,
    parse_response,
    process_stream,
)
from rag_agentic.models.stream import StreamResponse


MAX_RESPONSE_BYTES = 64 << 20


def _timeout_from_env(name: str, fallback: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return fallback
    return value if value > 0 else fallback


DEFAULT_CHAT_TIMEOUT = _timeout_from_env("WEKNORA_LLM_CHAT_TIMEOUT_SECONDS", 300)
DEFAULT_STREAM_TIMEOUT = _timeout_from_env("WEKNORA_LLM_STREAM_TIMEOUT_SECONDS", 600)


class OpenAICompletionsClient:
    def __init__(
        self,
        endpoint: Endpoint,
        *,
        request_settings: RequestSettings | None = None,
        message_settings: MessageSettings | None = None,
        response_settings: ResponseSettings | None = None,
        thinking_settings: ThinkingSettings | None = None,
        session_id: str = "",
        reasoning: bool = False,
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT,
        stream_timeout: float = DEFAULT_STREAM_TIMEOUT,
    ):
        self.endpoint = endpoint
        self.request_settings = request_settings or RequestSettings()
        self.message_settings = message_settings or MessageSettings()
        self.response_settings = response_settings or ResponseSettings()
        self.thinking_settings = thinking_settings or ThinkingSettings()
        self.session_id = session_id
        self.reasoning = reasoning
        self.chat_timeout = chat_timeout
        self.stream_timeout = stream_timeout

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def build_request_body(self, messages: Iterable[Message], options: Options | None, *, stream: bool) -> dict:
        effective_options = self._options_with_session_key(options)
        return build_request_body(
            list(messages),
            effective_options,
            model=self.endpoint.model,
            settings=self.request_settings,
            stream=stream,
            message_settings=self.message_settings,
            thinking_settings=self.thinking_settings,
            reasoning=self.reasoning,
            session_id=self.session_id,
        )

    def chat(self, messages: list[Message], options: Options | None = None) -> ChatResponse:
        try:
            response = self._send(messages, options, stream=False, timeout=self.chat_timeout)
        except Exception as exc:
            if not _multimodal_not_supported(exc):
                raise RuntimeError(f"create chat completion: {exc}") from exc
            try:
                response = self._send(
                    _strip_images(messages), options, stream=False, timeout=self.chat_timeout
                )
            except Exception as retry_error:
                raise RuntimeError(f"create chat completion: {retry_error}") from retry_error
        try:
            try:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            except OSError as exc:
                raise RuntimeError(f"read response: {exc}") from exc
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError(f"response exceeds maximum size ({MAX_RESPONSE_BYTES} bytes)")
            result = parse_response(raw, settings=self.response_settings, options=options)
            return result
        finally:
            response.close()

    def chat_stream(
        self, messages: list[Message], options: Options | None = None
    ) -> Iterator[StreamResponse]:
        response = self._send_stream_with_fallback(messages, options)
        try:
            yield from process_stream(
                response,
                model=self.endpoint.model,
                options=options,
                settings=self.response_settings,
            )
        finally:
            response.close()

    def _send_stream_with_fallback(self, messages: list[Message], options: Options | None):
        try:
            return self._send(messages, options, stream=True, timeout=self.stream_timeout)
        except Exception as exc:
            if not _multimodal_not_supported(exc):
                raise RuntimeError(f"create chat completion stream: {exc}") from exc
            try:
                return self._send(
                    _strip_images(messages), options, stream=True, timeout=self.stream_timeout
                )
            except Exception as retry_error:
                raise RuntimeError(f"create chat completion stream: {retry_error}") from retry_error

    def _send(self, messages: list[Message], options: Options | None, *, stream: bool, timeout: float):
        effective_options = self._options_with_session_key(options)
        body = build_request_body(
            messages,
            effective_options,
            model=self.endpoint.model,
            settings=self.request_settings,
            stream=stream,
            message_settings=self.message_settings,
            thinking_settings=self.thinking_settings,
            reasoning=self.reasoning,
            session_id=self.session_id,
        )
        url = self.endpoint.resolve("/chat/completions")
        request = self.endpoint.new_request(url, body, stream=stream, session_id=self.session_id)
        if self.request_settings.prompt_cache_key:
            cache_key = effective_options.prompt_cache_key if effective_options else ""
            cache_key = clamp_prompt_cache_key(cache_key or self.session_id)
            affinity_id = self.session_id or cache_key
            if affinity_id:
                request.headers["session_id"] = affinity_id
                request.headers["x-client-request-id"] = affinity_id
                request.headers["x-session-affinity"] = affinity_id
        return self.endpoint.do(request, timeout=timeout)

    def _options_with_session_key(self, options: Options | None) -> Options | None:
        if options is not None and options.prompt_cache_key:
            return options
        if not self.session_id:
            return options
        return replace(options, prompt_cache_key=self.session_id) if options is not None else Options(
            prompt_cache_key=self.session_id
        )


def _strip_images(messages: list[Message]) -> list[Message]:
    stripped: list[Message] = []
    for message in messages:
        parts = message.multi_content
        kept = [part for part in parts if part.type != "image_url" and part.image_url is None]
        if len(kept) == len(parts):
            kept = parts
        elif not kept:
            kept = []
        stripped.append(replace(message, images=[], multi_content=kept))
    return stripped


def _multimodal_not_supported(error: BaseException) -> bool:
    message = str(error).lower()
    mentions_images = any(word in message for word in ("multimodal", "image", "vision"))
    if not mentions_images:
        return False
    if "not support" in message or "unsupported" in message:
        return True
    return isinstance(error, HTTPError) and error.status == 400
