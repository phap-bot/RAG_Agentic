"""Execute saved chat models through the model-debug workflow.

This ports the chat branch of ``internal/handler/model.go`` while keeping
transport concerns outside the application service. Provider credentials stay
inside ``ModelService`` and never enter the returned request preview.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Mapping

from rag_agentic.application.model_service import ModelService
from rag_agentic.models.api import (
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    parse_reasoning_effort,
)
from rag_agentic.models.chat_runtime import config_from_model as chat_config_from_model
from rag_agentic.models.embedding_contracts import ImageInputLimits
from rag_agentic.models.imageprep import prepare_embedding_image
from rag_agentic.models.model_debug import (
    ModelDebugOptions,
    build_model_debug_preview,
    consume_model_debug_chat_stream,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime, ResolvedChatModel


@dataclass(frozen=True, slots=True)
class ModelDebugChatInput:
    """Inputs already parsed by an HTTP or CLI adapter."""

    tenant_id: int
    model_id: str
    query: str
    options: ModelDebugOptions = ModelDebugOptions()
    image: bytes = b""
    file_name: str = ""
    documents: tuple[str, ...] = ()
    system_admin: bool = False


def execute_model_debug_chat(
    service: ModelService,
    request: ModelDebugChatInput,
    *,
    runtime: ModelRuntime | None = None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Run a chat-debug request and return Go's normalized result envelope.

    Invalid input raises ``ValueError`` for the transport adapter to map to its
    normal bad-request response. Model/provider/stream failures are returned
    in ``data.error`` alongside any partial streamed response.
    """
    started = time.monotonic() if started_at is None else started_at
    active_runtime = runtime or ModelRuntime()
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = service.get_model_by_id(request.tenant_id, model_id)
    if model.get("type") != "KnowledgeQA":
        raise ValueError("model is not a chat model")
    if request.image and not _accepts_images(model, active_runtime):
        raise ValueError("chat model does not accept images")
    if not request.query.strip() and not request.image:
        raise ValueError("query cannot be empty")
    prepared_image = (
        prepare_embedding_image(request.image, ImageInputLimits())
        if request.image
        else None
    )

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.image),
        system_admin=request.system_admin,
    )
    observations: dict[str, Any] = {}
    response: dict[str, Any] | None = None
    error: str | None = None
    try:
        client = service.get_chat_model(request.tenant_id, model_id)
        messages = _chat_messages(request, prepared_image)
        chat_options = _chat_options(request.options)
        resolved = _try_resolve(model, active_runtime)
        observations.update(_chat_observations(request.options, resolved))
        stream = client.chat_stream(messages, chat_options)
        aggregated, error = consume_model_debug_chat_stream(stream)
        response = aggregated.to_dict()
        observations["reasoning_returned"] = bool(aggregated.reasoning_content.strip())
        observations["reasoning_characters"] = len(aggregated.reasoning_content)
        observations["answer_characters"] = len(aggregated.content)
    except Exception as exc:
        error = str(exc)

    data: dict[str, Any] = {
        "ok": error is None,
        "elapsed_ms": max(0, int((time.monotonic() - started) * 1000)),
        "request": preview,
        "raw_response": response,
        "observations": observations,
    }
    if error is not None:
        data["error"] = error
    return {"success": True, "data": data}


def _chat_messages(request: ModelDebugChatInput, prepared_image=None) -> list[Message]:
    messages: list[Message] = []
    if request.options.system_prompt.strip():
        messages.append(Message(role="system", content=request.options.system_prompt))
    user = Message(role="user", content=request.query)
    if prepared_image is not None:
        user.content = ""
        if request.query.strip():
            user.multi_content.append(
                MessageContentPart(type="text", text=request.query)
            )
        user.multi_content.append(
            MessageContentPart(
                type="image_url", image_url=ImageURL(url=prepared_image.data_uri())
            )
        )
    messages.append(user)
    return messages


def _chat_options(options: ModelDebugOptions) -> Options:
    reasoning_effort, valid = parse_reasoning_effort(options.reasoning_effort)
    return Options(
        temperature=options.temperature or 0.0,
        top_p=options.top_p or 0.0,
        max_tokens=options.max_tokens or 0,
        thinking=options.thinking,
        reasoning_effort=reasoning_effort if valid else "",
    )


def _accepts_images(model: Mapping[str, Any], runtime: ModelRuntime) -> bool:
    parameters = model.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        return False
    if parameters.get("supports_vision") is True:
        return True
    if str(model.get("source", "")).casefold() == "local":
        return False
    resolved = _try_resolve(model, runtime)
    return resolved is not None and "image" in resolved.input


def _try_resolve(
    model: Mapping[str, Any], runtime: ModelRuntime
) -> ResolvedChatModel | None:
    try:
        config = chat_config_from_model(model)
        if config is None or config.source.casefold() != "remote":
            return None
        return runtime.resolve(
            ModelRef(
                provider=config.provider,
                model=config.model_name,
                base_url=config.base_url,
                api_key=config.api_key,
                model_id=config.model_id,
                extra=config.extra_config,
                custom_headers=config.custom_headers,
                override=config.spec,
                max_concurrency=config.max_concurrency,
                app_id=config.app_id,
                app_secret=config.app_secret,
            )
        )
    except Exception:
        return None


def _chat_observations(
    options: ModelDebugOptions, resolved: ResolvedChatModel | None
) -> dict[str, Any]:
    level, requested = Options(
        thinking=options.thinking, reasoning_effort=options.reasoning_effort
    ).reasoning()
    thinking_format = resolved.thinking_format if resolved is not None else ""
    levels = resolved.thinking_levels.supported_levels() if resolved else []
    if not levels or thinking_format == "none":
        thinking_control = "none"
    else:
        thinking_control = thinking_format
    observations: dict[str, Any] = {
        "stream": True,
        "requested_thinking": requested and level != "off",
        "requested_reasoning_effort": level,
        "thinking_control": thinking_control,
        "thinking_parameter_sent": requested and thinking_control != "none",
    }
    if resolved is not None:
        observations["api"] = str(resolved.protocol)
        observations["capabilities"] = {
            "provider": resolved.provider,
            "api": str(resolved.protocol),
            "cataloged": resolved.cataloged,
            "reasoning": resolved.reasoning,
            "thinking_levels": levels,
            "thinking_format": thinking_format,
            "input": list(resolved.input),
            "context_window": resolved.context_window,
            "max_output_tokens": resolved.max_output_tokens,
            "max_tokens_field": resolved.max_tokens_field,
        }
    return observations


__all__ = ["ModelDebugChatInput", "execute_model_debug_chat"]
