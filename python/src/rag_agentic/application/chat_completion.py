"""Execute one non-streaming knowledge chat completion.

This ports Tencent/WeKnora's Go model-call boundary from
``PluginChatCompletion`` and ``prepareChatModel`` (see the repository
LICENSE). Prompt construction remains in ``chat_prompt`` and retrieval
citation expansion remains with the retrieval pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Protocol

from rag_agentic.models.api import (
    ChatResponse,
    Message,
    Options,
    sanitize_reasoning_effort,
)
from rag_agentic.models.chat_langfuse import llm_call_metadata, llm_usage_attribution
from rag_agentic.models.model_context_registry import ModelContextRegistry


_logger = logging.getLogger(__name__)
_KNOWLEDGE_QA_PURPOSE = "knowledge_qa"


class ChatClient(Protocol):
    """Synchronous protocol-neutral chat client used by the application."""

    def chat(self, messages: Sequence[Message], options: Options) -> ChatResponse: ...


class ChatModelService(Protocol):
    """Application boundary that resolves a tenant-scoped chat model."""

    def get_chat_model(self, tenant_id: int, model_id: str) -> ChatClient: ...


@dataclass(frozen=True, slots=True)
class ChatCompletionConfig:
    """The SummaryConfig fields consumed by Go's chat model preparation."""

    temperature: float = 0.0
    top_p: float = 0.0
    seed: int = 0
    max_tokens: int = 0
    max_completion_tokens: int = 0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    thinking: bool | None = None
    reasoning_effort: str = ""


def build_chat_options(config: ChatCompletionConfig, session_id: str) -> Options:
    """Map persisted chat settings onto the provider-neutral request contract."""
    return Options(
        temperature=config.temperature,
        top_p=config.top_p,
        seed=config.seed,
        max_tokens=config.max_tokens,
        max_completion_tokens=config.max_completion_tokens,
        frequency_penalty=config.frequency_penalty,
        presence_penalty=config.presence_penalty,
        thinking=config.thinking,
        reasoning_effort=sanitize_reasoning_effort(
            config.reasoning_effort, "session summary config"
        ),
        prompt_cache_key=session_id,
    )


def prompt_prefix_fingerprint(messages: Sequence[Message], options: Options) -> str:
    """Hash leading system messages and tool schema, excluding turn content.

    The serialized shape and NUL-delimited SHA-256 prefix match Go's
    ``PromptPrefixFingerprint`` / ``FingerprintPromptPrefix`` contract.
    """
    system: list[dict] = []
    for message in messages:
        if message.role != "system":
            break
        system.append(message.to_wire())
    stable_prefix: dict[str, object] = {}
    if system:
        stable_prefix["system"] = system
    if options.tools:
        stable_prefix["tools"] = [tool.to_wire() for tool in options.tools]
    payload = json.dumps(
        stable_prefix,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # encoding/json escapes these characters even when HTML escaping is not
    # semantically required. Keep hashes stable for ordinary prompt text.
    payload = (
        payload.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    return hashlib.sha256((payload + "\0").encode("utf-8")).hexdigest()[:16]


def _with_model_context_protocol(
    messages: Sequence[Message], registry: ModelContextRegistry
) -> list[Message]:
    prepared = deepcopy(list(messages))
    if (
        prepared
        and prepared[0].role == "system"
        and "## Source handling protocol (system-owned)" not in prepared[0].content
    ):
        prepared[0].content = (
            prepared[0].content.rstrip(" \t\r\n") + registry.protocol_prompt()
        )
    return prepared


def encode_model_messages(
    messages: Sequence[Message], registry: ModelContextRegistry
) -> list[Message]:
    """Prepare and encode a model-facing message copy for one request."""
    encoded = registry.encode_messages(_with_model_context_protocol(messages, registry))
    for leak in registry.leaked_identifiers(encoded):
        _logger.warning(
            "model context identifier survived encoding role=%s field=%s registered=%s unregistered=%s",
            leak.role,
            leak.field,
            leak.registered,
            leak.unregistered,
        )
    return encoded


def complete_chat(
    model: ChatClient,
    messages: Sequence[Message],
    options: Options,
    *,
    model_context: ModelContextRegistry | None = None,
    purpose: str = _KNOWLEDGE_QA_PURPOSE,
) -> ChatResponse:
    """Encode, call, and decode one non-streaming model completion.

    Provider errors are allowed to propagate to the application boundary, as
    they do through Go's ``ErrModelCall.WithError`` wrapper. The input message
    list is never mutated; model-facing handles are resolved before return.
    """
    registry = model_context or ModelContextRegistry()
    encoded_messages = encode_model_messages(messages, registry)
    fingerprint = prompt_prefix_fingerprint(encoded_messages, options)
    with llm_call_metadata(purpose, fingerprint):
        response = model.chat(encoded_messages, options)

    registry.decode_response(response)
    orphans = registry.orphan_resource_handles(response.content)
    if orphans:
        _logger.warning("model returned orphan resource handles: %s", orphans)
    return response


def complete_knowledge_chat(
    model_service: ChatModelService,
    tenant_id: int,
    model_id: str,
    session_id: str,
    config: ChatCompletionConfig,
    messages: Sequence[Message],
    *,
    model_context: ModelContextRegistry | None = None,
) -> ChatResponse:
    """Resolve the tenant model and execute a knowledge-answer completion."""
    model = model_service.get_chat_model(tenant_id, model_id)
    options = build_chat_options(config, session_id)
    with llm_usage_attribution(session_id=session_id):
        return complete_chat(model, messages, options, model_context=model_context)


__all__ = [
    "ChatCompletionConfig",
    "ChatClient",
    "ChatModelService",
    "build_chat_options",
    "complete_chat",
    "complete_knowledge_chat",
    "encode_model_messages",
    "prompt_prefix_fingerprint",
]
