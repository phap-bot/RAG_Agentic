"""HTTP client for the OpenAI Responses protocol."""

from __future__ import annotations

from dataclasses import replace
import logging
import os
from threading import Event
from time import monotonic
from typing import Iterator

from rag_agentic.models.api import (
    ChatResponse,
    Message,
    Options,
    ThinkingLevelMap,
    clamp_prompt_cache_key,
)
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.openai_completions_client import (
    _multimodal_not_supported,
    _strip_images,
)
from rag_agentic.models.protocols.openai_responses import (
    OpenAIResponsesSettings,
    build_request_body,
    parse_response,
    process_stream,
)
from rag_agentic.models.stream import StreamResponse
from rag_agentic.models.stream_dump import StreamPacketDumper
from rag_agentic.models.usage_log import log_usage


MAX_RESPONSE_BYTES = 64 << 20
logger = logging.getLogger(__name__)


def _timeout_from_env(name: str, fallback: int) -> int:
    try:
        value = int(os.getenv(name, "").strip())
    except ValueError:
        return fallback
    return value if value > 0 else fallback


DEFAULT_CHAT_TIMEOUT = _timeout_from_env("WEKNORA_LLM_CHAT_TIMEOUT_SECONDS", 300)
DEFAULT_STREAM_TIMEOUT = _timeout_from_env("WEKNORA_LLM_STREAM_TIMEOUT_SECONDS", 600)


class _StreamDeadline(Event):
    """Combine caller cancellation with a total model-stream deadline."""

    def __init__(self, parent: Event | None, timeout: float):
        super().__init__()
        self._parent = parent
        self._deadline = monotonic() + max(0.0, timeout)

    def is_set(self) -> bool:
        return (
            super().is_set()
            or (self._parent is not None and self._parent.is_set())
            or monotonic() >= self._deadline
        )

    def wait(self, timeout: float | None = None) -> bool:
        wake_at = monotonic() + timeout if timeout is not None else None
        while not self.is_set():
            remaining = self._deadline - monotonic()
            if wake_at is not None:
                remaining = min(remaining, wake_at - monotonic())
            if remaining <= 0:
                return self.is_set()
            remaining = min(remaining, 0.05)
            if self._parent is not None:
                self._parent.wait(remaining)
            else:
                super().wait(remaining)
        return True


class OpenAIResponsesClient:
    def __init__(
        self,
        endpoint: Endpoint,
        *,
        settings: OpenAIResponsesSettings | None = None,
        thinking_levels: ThinkingLevelMap | None = None,
        reasoning: bool = False,
        session_id: str = "",
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT,
        stream_timeout: float = DEFAULT_STREAM_TIMEOUT,
        image_resolver=None,
    ):
        self.endpoint = endpoint
        self.settings = settings or OpenAIResponsesSettings()
        self.thinking_levels = thinking_levels or ThinkingLevelMap()
        self.reasoning = reasoning
        self.session_id = session_id
        self.chat_timeout = chat_timeout
        self.stream_timeout = stream_timeout
        self.image_resolver = image_resolver

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def build_request_body(
        self,
        messages: list[Message],
        options: Options | None = None,
        *,
        stream: bool = False,
    ) -> dict:
        return build_request_body(
            messages,
            self._options_with_session_key(options),
            model=self.endpoint.model,
            settings=self.settings,
            thinking_levels=self.thinking_levels,
            reasoning=self.reasoning,
            stream=stream,
            session_id=self.session_id,
            image_resolver=self.image_resolver,
        )

    def chat(
        self,
        messages: list[Message],
        options: Options | None = None,
        *,
        cancellation_event: Event | None = None,
    ) -> ChatResponse:
        try:
            response, _, _ = self._send_with_fallback(
                messages,
                options,
                stream=False,
                timeout=self.chat_timeout,
                cancellation_event=cancellation_event,
            )
        except Exception as exc:
            raise RuntimeError(f"create response: {exc}") from exc
        try:
            try:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            except OSError as exc:
                raise RuntimeError(f"read response: {exc}") from exc
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError(
                    f"response exceeds maximum size ({MAX_RESPONSE_BYTES} bytes)"
                )
            result = parse_response(raw)
            log_usage(self.endpoint.model, result.usage)
            return result
        finally:
            response.close()

    def chat_stream(
        self,
        messages: list[Message],
        options: Options | None = None,
        *,
        cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse]:
        stream_cancellation = _StreamDeadline(cancellation_event, self.stream_timeout)
        try:
            response, request_body, _ = self._send_with_fallback(
                messages,
                options,
                stream=True,
                timeout=self.stream_timeout,
                cancellation_event=stream_cancellation,
            )
        except Exception as exc:
            raise RuntimeError(f"create response stream: {exc}") from exc

        dumper = StreamPacketDumper(self.endpoint.model, request_body)
        if dumper.path is not None:
            logger.info("[LLM Stream Raw Dump] writing packets to %s", dumper.path)
        try:
            yield from process_stream(
                response,
                model=self.endpoint.model,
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

    def _send_with_fallback(
        self,
        messages: list[Message],
        options: Options | None,
        *,
        stream: bool,
        timeout: float,
        cancellation_event: Event | None = None,
    ):
        try:
            response, body = self._send(
                messages,
                options,
                stream=stream,
                timeout=timeout,
                cancellation_event=cancellation_event,
            )
            return response, body, messages
        except Exception as exc:
            if not _multimodal_not_supported(exc):
                raise
            effective_messages = _strip_images(messages)
            response, body = self._send(
                effective_messages,
                options,
                stream=stream,
                timeout=timeout,
                cancellation_event=cancellation_event,
            )
            return response, body, effective_messages

    def _send(
        self,
        messages: list[Message],
        options: Options | None,
        *,
        stream: bool,
        timeout: float,
        cancellation_event: Event | None = None,
    ):
        body = self.build_request_body(messages, options, stream=stream)
        request = self.endpoint.new_request(
            self.endpoint.resolve("/responses"), body, stream=stream
        )
        if self.settings.prompt_cache_key:
            cache_key = options.prompt_cache_key if options else ""
            cache_key = clamp_prompt_cache_key(cache_key or self.session_id)
            affinity_id = self.session_id or cache_key
            if affinity_id:
                request.headers["session_id"] = affinity_id
                request.headers["x-client-request-id"] = affinity_id
                request.headers["x-session-affinity"] = affinity_id
        if cancellation_event is None:
            response = self.endpoint.do(request, timeout=timeout)
        else:
            response = self.endpoint.do(
                request, timeout=timeout, cancellation_event=cancellation_event
            )
        return response, body

    def _options_with_session_key(self, options: Options | None) -> Options | None:
        if options is not None and options.prompt_cache_key:
            return options
        if not self.session_id:
            return options
        return (
            replace(options, prompt_cache_key=self.session_id)
            if options is not None
            else Options(prompt_cache_key=self.session_id)
        )
