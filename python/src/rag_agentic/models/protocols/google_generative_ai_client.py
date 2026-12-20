"""HTTP adapter for Google's native Gemini generateContent protocol."""

from __future__ import annotations

import logging
import os
from threading import Event
from typing import Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from rag_agentic.models.api import ChatResponse, Message, Options, StorageImageReader, ThinkingLevelMap
from rag_agentic.models.deadline import DeadlineEvent
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.google_generative_ai import (
    GoogleGenerativeAISettings,
    build_request_body,
    parse_response,
    process_stream,
)
from rag_agentic.models.protocols.openai_completions_client import (
    _should_retry_without_images,
    _strip_images,
)
from rag_agentic.models.stream import StreamResponse
from rag_agentic.models.stream_dump import StreamPacketDumper
from rag_agentic.models.usage_log import log_usage
from rag_agentic.models.usage_observer import before_model_retry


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


class GoogleGenerativeAIClient:
    """Protocol client; credentials, custom headers and SSRF policy stay in Endpoint."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        settings: GoogleGenerativeAISettings | None = None,
        thinking_levels: ThinkingLevelMap | None = None,
        reasoning: bool = False,
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT,
        stream_timeout: float = DEFAULT_STREAM_TIMEOUT,
        image_resolver: StorageImageReader | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings or GoogleGenerativeAISettings()
        self.thinking_levels = thinking_levels or ThinkingLevelMap()
        self.reasoning = reasoning
        self.chat_timeout = chat_timeout
        self.stream_timeout = stream_timeout
        self.image_resolver = image_resolver

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def request_url(self, *, stream: bool = False) -> str:
        if self.endpoint.url:
            target = self.endpoint.url
            if stream:
                explicit = urlsplit(target)
                if explicit.path.endswith(":generateContent"):
                    target = urlunsplit(
                        (
                            explicit.scheme,
                            explicit.netloc,
                            explicit.path[: -len(":generateContent")]
                            + ":streamGenerateContent",
                            explicit.query,
                            explicit.fragment,
                        )
                    )
        else:
            base = self.endpoint.base_url.rstrip("/")
            parsed_base = urlsplit(base)
            if self.settings.api_version_prefix.strip("/") and parsed_base.path in ("", "/"):
                base += "/" + self.settings.api_version_prefix.strip("/")
            method = "streamGenerateContent" if stream else "generateContent"
            target = f"{base}/models/{self.endpoint.model}:{method}"
        parts = urlsplit(target)
        query = parse_qsl(parts.query, keep_blank_values=True)
        query.extend(self.endpoint.query.items())
        if stream:
            query = [(key, value) for key, value in query if key != "alt"]
            query.append(("alt", "sse"))
        if not query:
            return target
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))

    def build_request_body(self, messages: list[Message], options: Options | None = None) -> dict:
        return build_request_body(
            messages,
            options,
            model=self.endpoint.model,
            settings=self.settings,
            thinking_levels=self.thinking_levels,
            reasoning=self.reasoning,
            image_resolver=self.image_resolver,
        )

    def chat(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> ChatResponse:
        request_cancellation = DeadlineEvent(cancellation_event, self.chat_timeout)
        try:
            response, _ = self._send_with_fallback(
                messages, options, stream=False, timeout=self.chat_timeout,
                cancellation_event=request_cancellation,
            )
        except Exception as exc:
            raise RuntimeError(f"create chat completion: {exc}") from exc
        try:
            try:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(f"read response: {exc}") from exc
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError(f"response exceeds maximum size ({MAX_RESPONSE_BYTES} bytes)")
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
            response, request_body = self._send_with_fallback(
                messages, options, stream=True, timeout=self.stream_timeout,
                cancellation_event=stream_cancellation,
            )
        except Exception as exc:
            raise RuntimeError(f"create chat completion stream: {exc}") from exc
        dumper = StreamPacketDumper(self.endpoint.model, request_body)
        if dumper.path is not None:
            logger.info("[LLM Stream Raw Dump] writing packets to %s", dumper.path)
        try:
            for event in process_stream(
                response,
                model=self.endpoint.model,
                settings=self.settings,
                is_cancelled=stream_cancellation.is_set,
                on_packet=dumper.write_packet_raw,
            ):
                if event.done and event.usage is not None:
                    log_usage(self.endpoint.model, event.usage)
                yield event
        except Exception as exc:
            dumper.write_error(str(exc))
            raise
        finally:
            response.close()
            dumper.close()

    def _send_with_fallback(
        self, messages, options, *, stream: bool, timeout: float,
        cancellation_event: Event | None = None,
    ):
        try:
            response, body = self._send(messages, options, stream=stream, timeout=timeout,
                                        cancellation_event=cancellation_event)
            return response, body
        except Exception as exc:
            if not _should_retry_without_images(options, exc):
                raise
            before_model_retry(exc)
            logger.warning(
                "[LLM Request] Model %s does not support multimodal, retrying without images",
                self.endpoint.model,
            )
            return self._send(_strip_images(messages), options, stream=stream, timeout=timeout,
                              cancellation_event=cancellation_event)

    def _send(self, messages, options, *, stream: bool, timeout: float,
              cancellation_event: Event | None = None):
        body = self.build_request_body(messages, options)
        request = self.endpoint.new_request(self.request_url(stream=stream), body, stream=stream)
        if cancellation_event is None:
            response = self.endpoint.do(request, timeout=timeout)
        else:
            response = self.endpoint.do(
                request, timeout=timeout, cancellation_event=cancellation_event
            )
        return response, body
