"""Native Ollama chat client over its local ``/api/chat`` protocol."""

from __future__ import annotations

import json
import logging
import os
from threading import Event
from typing import Iterator

from rag_agentic.models.api import (
    ChatResponse,
    Message,
    Options,
    StorageImageReader,
    TokenUsage,
)
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.ollama import (
    build_chat_request,
    parse_chat_response,
    tool_call_to,
    validate_chat_chunk,
)
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.stream import ResponseType, StreamResponse
from rag_agentic.models.usage_log import log_usage


def _timeout_from_env(name: str, fallback: int) -> int:
    try:
        value = int(os.getenv(name, "").strip())
    except ValueError:
        return fallback
    return value if value > 0 else fallback


DEFAULT_CHAT_TIMEOUT = _timeout_from_env("WEKNORA_LLM_CHAT_TIMEOUT_SECONDS", 300)
DEFAULT_STREAM_TIMEOUT = _timeout_from_env("WEKNORA_LLM_STREAM_TIMEOUT_SECONDS", 600)
logger = logging.getLogger(__name__)


class OllamaChatClient:
    def __init__(
        self,
        endpoint: Endpoint,
        *,
        service: OllamaService | None = None,
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT,
        stream_timeout: float = DEFAULT_STREAM_TIMEOUT,
        image_resolver: StorageImageReader | None = None,
    ):
        self.endpoint = endpoint
        self.service = service or OllamaService(endpoint.base_url or None)
        self.chat_timeout = chat_timeout
        self.stream_timeout = stream_timeout
        self.image_resolver = image_resolver

    def get_model_name(self) -> str:
        return self.endpoint.model

    def get_model_id(self) -> str:
        return self.endpoint.model_id

    def build_chat_request(
        self,
        messages: list[Message],
        options: Options | None = None,
        *,
        stream: bool = False,
    ) -> dict:
        return build_chat_request(
            messages,
            options,
            model=self.endpoint.model,
            stream=stream,
            image_resolver=self.image_resolver,
        )

    def chat(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> ChatResponse:
        try:
            if cancellation_event is None:
                self.service.ensure_model_available(self.endpoint.model)
            else:
                self.service.ensure_model_available(
                    self.endpoint.model, cancellation_event=cancellation_event
                )
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
        request = self.build_chat_request(messages, options)
        try:
            if cancellation_event is None:
                chunks = self.service.chat(
                    request, stream=False, timeout=self.chat_timeout
                )
            else:
                chunks = self.service.chat(
                    request, stream=False, timeout=self.chat_timeout,
                    cancellation_event=cancellation_event,
                )
            response: ChatResponse | None = None
            for chunk in chunks:
                response = parse_chat_response(chunk)
            if response is None:
                raise EOFError("Ollama chat ended before done (unexpected EOF)")
        except Exception as exc:
            raise RuntimeError(f"chat request failed: {exc}") from exc
        log_usage(self.endpoint.model, response.usage)
        return response

    def chat_stream(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse]:
        try:
            if cancellation_event is None:
                self.service.ensure_model_available(self.endpoint.model)
            else:
                self.service.ensure_model_available(
                    self.endpoint.model, cancellation_event=cancellation_event
                )
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
        request = self.build_chat_request(messages, options, stream=True)
        return self._stream(request, cancellation_event=cancellation_event)

    def _stream(
        self, request: dict, *, cancellation_event: Event | None = None
    ) -> Iterator[StreamResponse]:
        thinking_active = False
        tool_calls = []
        try:
            if cancellation_event is None:
                chunks = self.service.chat(
                    request, stream=True, timeout=self.stream_timeout
                )
            else:
                chunks = self.service.chat(
                    request, stream=True, timeout=self.stream_timeout,
                    cancellation_event=cancellation_event,
                )
            for raw in chunks:
                raw = validate_chat_chunk(raw)
                message = raw.get("message") or {}
                if not isinstance(message, dict):
                    raise ValueError("Ollama message must be an object")
                thought = message.get("thinking") or ""
                content = message.get("content") or ""
                if not isinstance(thought, str) or not isinstance(content, str):
                    raise ValueError(
                        "Ollama message content and thinking must be strings"
                    )
                if thought:
                    thinking_active = True
                    yield StreamResponse(
                        response_type=ResponseType.THINKING, content=thought
                    )
                if content:
                    if thinking_active:
                        thinking_active = False
                        yield StreamResponse(
                            response_type=ResponseType.THINKING, done=True
                        )
                    yield StreamResponse(
                        response_type=ResponseType.ANSWER, content=content
                    )

                raw_calls = message.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    raise ValueError("Ollama tool_calls must be an array")
                if raw_calls:
                    calls = [tool_call_to(call) for call in raw_calls]
                    tool_calls.extend(calls)
                    yield StreamResponse(
                        response_type=ResponseType.TOOL_CALL,
                        tool_calls=calls,
                    )
                    for call in calls:
                        if call.function.name == "thinking":
                            try:
                                args = json.loads(call.function.arguments)
                            except (ValueError, TypeError):
                                args = {}
                            thought_text = (
                                args.get("thought") if isinstance(args, dict) else None
                            )
                            if isinstance(thought_text, str) and thought_text:
                                yield StreamResponse(
                                    response_type=ResponseType.THINKING,
                                    content=thought_text,
                                    data={
                                        "source": "thinking_tool",
                                        "tool_call_id": call.id,
                                    },
                                )

                if raw.get("done") is True:
                    prompt_tokens = raw.get("prompt_eval_count", 0) or 0
                    completion_tokens = raw.get("eval_count", 0) or 0
                    usage = None
                    if prompt_tokens > 0 or completion_tokens > 0:
                        usage = TokenUsage(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=prompt_tokens + completion_tokens,
                        )
                        usage.mark_prompt_cache_unsupported()
                    log_usage(self.endpoint.model, usage)
                    yield StreamResponse(
                        response_type=ResponseType.ANSWER,
                        done=True,
                        usage=usage,
                        tool_calls=tool_calls or None,
                        finish_reason=raw.get("done_reason") or "",
                    )
        except Exception as exc:
            logger.error("Ollama streaming chat failed: %s", exc)
            yield StreamResponse(
                response_type=ResponseType.ERROR,
                content=str(exc),
                done=True,
                stream_cause=exc,
            )
