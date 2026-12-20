"""HTTP client for the Anthropic Messages protocol adapter."""

from __future__ import annotations

from dataclasses import replace
import logging
import os
from threading import Event
from typing import Iterator
from urllib.parse import urlencode, urlsplit, urlunsplit

from rag_agentic.models.api import ChatResponse, Message, Options
from rag_agentic.models.deadline import DeadlineEvent
from rag_agentic.models.endpoint import Endpoint, HTTPError
from rag_agentic.models.protocols.anthropic_messages import (
    AnthropicMessagesSettings,
    _thinking_plan,
    beta_header,
    build_request_body,
    collect_stream,
    output_limit,
    parse_response,
    process_stream,
)
from rag_agentic.models.stream import StreamResponse
from rag_agentic.models.stream_dump import StreamPacketDumper
from rag_agentic.models.usage_log import log_usage
from rag_agentic.models.usage_observer import before_model_retry


DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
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


class AnthropicMessagesClient:
    def __init__(
        self,
        endpoint: Endpoint,
        *,
        settings: AnthropicMessagesSettings | None = None,
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT,
        stream_timeout: float = DEFAULT_STREAM_TIMEOUT,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings or AnthropicMessagesSettings()
        self.chat_timeout = chat_timeout
        self.stream_timeout = stream_timeout

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def output_limit(self, options: Options | None = None) -> int:
        return output_limit(options, self.settings)

    def resolve_url(self) -> str:
        if self.endpoint.url:
            target = self.endpoint.resolve("")
        else:
            base = self.endpoint.base_url.rstrip("/")
            path = urlsplit(base).path.rstrip("/")
            if path.endswith("/messages"):
                target = base
            elif path.endswith(("/v1", "/v1beta")):
                target = base + "/messages"
            else:
                target = base + "/v1/messages"
        if not self.endpoint.query:
            return target
        parts = urlsplit(target)
        query = "&".join(
            value for value in (parts.query, urlencode(self.endpoint.query)) if value
        )
        return urlunsplit(
            (parts.scheme, parts.netloc, parts.path, query, parts.fragment)
        )

    def build_request_body(
        self,
        messages: list[Message],
        options: Options | None = None,
        *,
        stream: bool = False,
    ) -> dict:
        return build_request_body(
            messages,
            options,
            model=self.endpoint.model,
            stream=stream,
            settings=self.settings,
        )

    def chat(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> ChatResponse:
        request_cancellation = DeadlineEvent(cancellation_event, self.chat_timeout)
        try:
            response, _, _ = self._send_with_fallback(
                messages, options, stream=False, timeout=self.chat_timeout,
                cancellation_event=request_cancellation,
            )
        except Exception as exc:
            raise RuntimeError(f"create Anthropic Messages request: {exc}") from exc
        try:
            try:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(f"read response: {exc}") from exc
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError(
                    f"response exceeds maximum size ({MAX_RESPONSE_BYTES} bytes)"
                )
            if (
                "text/event-stream"
                in _header_value(response.headers, "content-type").lower()
            ):
                result = collect_stream(
                    raw,
                    model=self.endpoint.model,
                    settings=self.settings,
                    is_cancelled=request_cancellation.is_set,
                )
            else:
                result = parse_response(raw, settings=self.settings)
            log_usage(self.endpoint.model, result.usage)
            return result
        finally:
            response.close()

    def chat_stream(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse]:
        stream_cancellation = DeadlineEvent(cancellation_event, self.stream_timeout)
        try:
            response, request_body, _ = self._send_with_fallback(
                messages, options, stream=True, timeout=self.stream_timeout,
                cancellation_event=stream_cancellation,
            )
        except Exception as exc:
            raise RuntimeError(f"create Anthropic Messages stream: {exc}") from exc
        dumper = StreamPacketDumper(self.endpoint.model, request_body)
        if dumper.path is not None:
            logger.info("[LLM Stream Raw Dump] writing packets to %s", dumper.path)
        try:
            yield from process_stream(
                response,
                model=self.endpoint.model,
                settings=self.settings,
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
                messages, options, stream=stream, timeout=timeout,
                cancellation_event=cancellation_event,
            )
            return response, body, messages
        except Exception as exc:
            if not _multimodal_not_supported(exc):
                raise
            before_model_retry(exc)
            logger.warning(
                "[LLM Request] Model %s does not support multimodal, retrying without images",
                self.endpoint.model,
            )
            effective_messages = _strip_images(messages)
            response, body = self._send(
                effective_messages, options, stream=stream, timeout=timeout,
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
        request = self.endpoint.new_request(self.resolve_url(), body, stream=stream)
        version = self.settings.version or DEFAULT_ANTHROPIC_VERSION
        _set_header(request.headers, "anthropic-version", version)
        beta = beta_header(
            self.settings,
            _thinking_plan(options, self.settings),
            options,
            _header_value(request.headers, "anthropic-beta"),
        )
        if beta:
            _set_header(request.headers, "anthropic-beta", beta)
        if cancellation_event is None:
            response = self.endpoint.do(request, timeout=timeout)
        else:
            response = self.endpoint.do(
                request, timeout=timeout, cancellation_event=cancellation_event
            )
        return response, body


def _header_value(headers: dict[str, str], name: str) -> str:
    return next(
        (value for key, value in headers.items() if key.lower() == name.lower()), ""
    )


def _set_header(headers: dict[str, str], name: str, value: str) -> None:
    for key in tuple(headers):
        if key.lower() == name.lower():
            del headers[key]
    headers[name] = value


def _strip_images(messages: list[Message]) -> list[Message]:
    stripped = []
    for message in messages:
        multi_content = message.multi_content
        if multi_content:
            multi_content = [
                part
                for part in multi_content
                if part.type != "image_url" and part.image_url is None
            ]
        stripped.append(replace(message, images=[], multi_content=multi_content))
    return stripped


def _multimodal_not_supported(error: BaseException) -> bool:
    message = str(error).lower()
    mentions_image = any(word in message for word in ("multimodal", "image", "vision"))
    if not mentions_image:
        return False
    if "not support" in message or "unsupported" in message:
        return True
    return isinstance(error, HTTPError) and error.status == 400
