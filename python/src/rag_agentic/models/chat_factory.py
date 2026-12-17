"""Route resolved chat protocols to their Python provider adapters."""

from __future__ import annotations

from typing import Any

from rag_agentic.models.api import API
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.anthropic_messages import AnthropicMessagesSettings
from rag_agentic.models.protocols.anthropic_messages_client import (
    AnthropicMessagesClient,
)
from rag_agentic.models.protocols.openai_completions_client import (
    OpenAICompletionsClient,
)
from rag_agentic.models.protocols.openai_responses import OpenAIResponsesSettings
from rag_agentic.models.protocols.openai_responses_client import OpenAIResponsesClient
from rag_agentic.models.protocols.google_generative_ai import GoogleGenerativeAISettings
from rag_agentic.models.protocols.google_generative_ai_client import GoogleGenerativeAIClient
from rag_agentic.models.protocols.ollama_client import OllamaChatClient


class UnsupportedPythonChatProtocol(NotImplementedError):
    """Raised when a Go-supported chat API has not yet been migrated to Python."""

    def __init__(self, protocol: API):
        self.protocol = protocol
        super().__init__(
            f"Python chat adapter for {protocol!s} has not been ported yet; "
            "keep this protocol on the Go compatibility path"
        )


def create_chat_client(protocol: API | str, endpoint: Endpoint, **client_options: Any):
    """Create a protocol client after catalog resolution has chosen its API.

    Vendor selection and credentials belong to the runtime resolver; this
    factory deliberately dispatches only on the resolved wire protocol, just
    like Go's ``models/chat.NewRemoteChat``.
    """
    api = API(protocol)
    if not api.known():
        raise ValueError(f"unknown chat API {api!s}")

    if api == API.ANTHROPIC_MESSAGES:
        settings = client_options.pop("settings", None)
        if settings is not None and not isinstance(settings, AnthropicMessagesSettings):
            raise TypeError("settings must be an AnthropicMessagesSettings instance")
        return AnthropicMessagesClient(endpoint, settings=settings, **client_options)

    if api == API.OPENAI_COMPLETIONS:
        if "settings" in client_options:
            raise TypeError(
                "OpenAI Completions client uses request_settings, message_settings, "
                "response_settings, and thinking_settings"
            )
        return OpenAICompletionsClient(endpoint, **client_options)

    if api == API.OPENAI_RESPONSES:
        settings = client_options.pop("settings", None)
        if settings is not None and not isinstance(settings, OpenAIResponsesSettings):
            raise TypeError("settings must be an OpenAIResponsesSettings instance")
        return OpenAIResponsesClient(endpoint, settings=settings, **client_options)

    if api == API.OLLAMA:
        return OllamaChatClient(endpoint, **client_options)

    if api == API.GOOGLE_GENERATIVE_AI:
        settings = client_options.pop("settings", None)
        if settings is not None and not isinstance(settings, GoogleGenerativeAISettings):
            raise TypeError("settings must be a GoogleGenerativeAISettings instance")
        return GoogleGenerativeAIClient(endpoint, settings=settings, **client_options)

    raise UnsupportedPythonChatProtocol(api)


def decorate_chat_client(client, max_concurrency: int = 0):
    """Apply the same debug, tracing, and concurrency wrappers as Go NewChat."""
    from rag_agentic.models.chat_concurrency import ConcurrencyChatClient
    from rag_agentic.models.chat_debug import (
        ChatDebugClient,
        get_default_llm_debug_logger,
    )

    debug_logger = get_default_llm_debug_logger()
    if debug_logger.enabled:
        client = ChatDebugClient(client, debug_logger)

    from rag_agentic.models.chat_langfuse import wrap_chat_langfuse

    client = wrap_chat_langfuse(client)
    return ConcurrencyChatClient(client, max_concurrency)
