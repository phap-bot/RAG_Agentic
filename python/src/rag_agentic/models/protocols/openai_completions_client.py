"""OpenAI Chat Completions HTTP client over the shared Python protocol core.

Ported from ``internal/models/api/openaicompletions/client.go``. Request
conversion, response decoding, stream assembly, and HTTP endpoint behavior stay
in their existing focused modules.
"""

from __future__ import annotations

from dataclasses import replace
import logging
import os
from threading import Event
from typing import Iterable, Iterator

from rag_agentic.models.api import (
    ChatResponse,
    Message,
    Options,
    ThinkingLevelMap,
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
from rag_agentic.models.deadline import DeadlineEvent
from rag_agentic.models.stream import StreamResponse
from rag_agentic.models.stream_dump import StreamPacketDumper
from rag_agentic.models.usage_log import log_usage
from rag_agentic.models.usage_observer import before_model_retry


MAX_RESPONSE_BYTES = 64 << 20
logger = logging.getLogger(__name__)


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
        thinking_levels: ThinkingLevelMap | None = None,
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
        self.thinking_levels = thinking_levels or ThinkingLevelMap()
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
            thinking_levels=self.thinking_levels,
            reasoning=self.reasoning,
            session_id=self.session_id,
        )

    def chat(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> ChatResponse:
        request_cancellation = DeadlineEvent(cancellation_event, self.chat_timeout)
        try:
            response = self._send(messages, options, stream=False, timeout=self.chat_timeout,
                                  cancellation_event=request_cancellation)
        except Exception as exc:
            if not _should_retry_without_images(options, exc):
                raise RuntimeError(f"create chat completion: {exc}") from exc
            before_model_retry(exc)
            try:
                response = self._send(
                    _strip_images(messages), options, stream=False, timeout=self.chat_timeout,
                    cancellation_event=request_cancellation,
                )
            except Exception as retry_error:
                raise RuntimeError(f"create chat completion: {retry_error}") from retry_error
        try:
            try:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(f"read response: {exc}") from exc
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError(f"response exceeds maximum size ({MAX_RESPONSE_BYTES} bytes)")
            result = parse_response(raw, settings=self.response_settings, options=options)
            log_usage(self.endpoint.model, result.usage)
            return result
        finally:
            response.close()

    def chat_stream(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse]:
        stream_cancellation = DeadlineEvent(cancellation_event, self.stream_timeout)
        response, effective_messages = self._send_stream_with_fallback(
            messages, options, cancellation_event=stream_cancellation
        )
        request_body = self.build_request_body(effective_messages, options, stream=True)
        dumper = StreamPacketDumper(self.endpoint.model, request_body)
        if dumper.path is not None:
            logger.info("[LLM Stream Raw Dump] writing packets to %s", dumper.path)
        try:
            yield from process_stream(
                response,
                model=self.endpoint.model,
                options=options,
                settings=self.response_settings,
                is_cancelled=stream_cancellation.is_set,
                on_packet=dumper.write_packet_raw,
                on_usage=lambda usage: log_usage(self.endpoint.model, usage),
            )
        except Exception as exc:
            dumper.write_error(str(exc))
            raise
        finally:
            response.close()
            dumper.close()

    def _send_stream_with_fallback(
        self, messages: list[Message], options: Options | None,
        *, cancellation_event: Event | None = None,
    ):
        try:
            return self._send(messages, options, stream=True, timeout=self.stream_timeout,
                              cancellation_event=cancellation_event), messages
        except Exception as exc:
            if not _should_retry_without_images(options, exc):
                raise RuntimeError(f"create chat completion stream: {exc}") from exc
            before_model_retry(exc)
            try:
                effective_messages = _strip_images(messages)
                return (
                    self._send(effective_messages, options, stream=True, timeout=self.stream_timeout,
                               cancellation_event=cancellation_event),
                    effective_messages,
                )
            except Exception as retry_error:
                raise RuntimeError(f"create chat completion stream: {retry_error}") from retry_error

    def _send(self, messages: list[Message], options: Options | None, *, stream: bool,
              timeout: float, cancellation_event: Event | None = None):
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
        if cancellation_event is None:
            return self.endpoint.do(request, timeout=timeout)
        return self.endpoint.do(
            request, timeout=timeout, cancellation_event=cancellation_event
        )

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
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__

    # Go's wrapped errors include their causes in Error() and use errors.As
    # to retain the HTTP status. Preserve both parts when Python exceptions
    # carry the same provider failure through __cause__ or __context__.
    message = " ".join(str(item) for item in chain).lower()
    mentions_images = any(word in message for word in ("multimodal", "image", "vision"))
    if not mentions_images:
        return False
    if "not support" in message or "unsupported" in message:
        return True
    return any(isinstance(item, HTTPError) and item.status == 400 for item in chain)


def _should_retry_without_images(
    options: Options | None, error: BaseException
) -> bool:
    """Keep image-required requests from degrading to text-only retries."""
    return (options is None or not options.require_image_input) and _multimodal_not_supported(error)
