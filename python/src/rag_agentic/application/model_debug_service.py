"""Execute saved models through the model-debug workflow.

This ports the chat branch of ``internal/handler/model.go`` while keeping
transport concerns outside the application service. Provider credentials stay
inside ``ModelService`` and never enter the returned request preview.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Mapping

from rag_agentic.application.model_service import ModelService
from rag_agentic.application.temporary_document_parse import max_file_size_bytes
from rag_agentic.models.api import (
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    parse_reasoning_effort,
)
from rag_agentic.models.chat_runtime import config_from_model as chat_config_from_model
from rag_agentic.models.embedding_contracts import EmbedInputType, ImageInputLimits
from rag_agentic.models.embedding_context import using_embed_input_type
from rag_agentic.models.imageprep import prepare_embedding_image
from rag_agentic.models.model_debug import (
    ModelDebugOptions,
    build_model_debug_preview,
    consume_model_debug_chat_stream,
    parse_model_debug_options,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime, ResolvedChatModel
from rag_agentic.models.transcription_contracts import TranscriptionResult


@dataclass(frozen=True, slots=True)
class ModelDebugInput:
    """Inputs already parsed by an HTTP or CLI adapter."""

    tenant_id: int
    model_id: str
    query: str
    options: ModelDebugOptions = ModelDebugOptions()
    file_bytes: bytes = b""
    file_name: str = ""
    documents: tuple[str, ...] = ()
    system_admin: bool = False


ModelDebugChatInput = ModelDebugInput

MODEL_DEBUG_MAX_INPUT_BYTES = 64 * 1024
MODEL_DEBUG_MAX_DOCUMENTS = 100


def parse_model_debug_request(
    *,
    tenant_id: int,
    model_id: str,
    input_text: str = "",
    options_json: str = "",
    documents_json: str = "",
    file_bytes: bytes = b"",
    file_name: str = "",
    system_admin: bool = False,
    max_file_bytes: int | None = None,
) -> ModelDebugInput:
    """Validate parsed multipart fields using Go's model-debug limits.

    The HTTP adapter must still cap the request body while reading it; this
    function validates the decoded field/file values before model execution.
    """
    if len(input_text.encode("utf-8")) > MODEL_DEBUG_MAX_INPUT_BYTES:
        raise ValueError("input is too long")
    options = parse_model_debug_options(options_json)
    documents: list[str] = []
    if documents_json.strip():
        try:
            raw_documents = json.loads(documents_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("documents must be a JSON string array") from exc
        if raw_documents is not None:
            if not isinstance(raw_documents, list) or any(
                not isinstance(item, str) for item in raw_documents
            ):
                raise ValueError("documents must be a JSON string array")
            documents = raw_documents
    if len(documents) > MODEL_DEBUG_MAX_DOCUMENTS:
        raise ValueError("documents cannot exceed 100 items")

    upload_limit = max_file_size_bytes() if max_file_bytes is None else max_file_bytes
    if len(file_bytes) > upload_limit:
        limit_mb = upload_limit // (1024 * 1024)
        raise ValueError(f"file cannot exceed {limit_mb} MB")
    return ModelDebugInput(
        tenant_id=tenant_id,
        model_id=model_id,
        query=input_text,
        options=options,
        file_bytes=file_bytes,
        file_name=file_name,
        documents=tuple(documents),
        system_admin=system_admin,
    )


def execute_model_debug(
    service: ModelService,
    request: ModelDebugInput,
    *,
    runtime: ModelRuntime | None = None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Dispatch one normalized request using the tenant-visible model type."""
    started = time.monotonic() if started_at is None else started_at
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = service.get_model_by_id(request.tenant_id, model_id)
    model_type = model.get("type")
    if model_type == "KnowledgeQA":
        return execute_model_debug_chat(
            service, request, runtime=runtime, started_at=started, _model=model
        )
    if model_type == "Embedding":
        execute = (
            execute_model_debug_embedding_similarity
            if request.options.similarity
            else execute_model_debug_embedding
        )
        return execute(service, request, started_at=started, _model=model)
    if model_type == "Rerank":
        return execute_model_debug_rerank(
            service, request, started_at=started, _model=model
        )
    if model_type == "VLLM":
        return execute_model_debug_vlm(
            service, request, started_at=started, _model=model
        )
    if model_type == "ASR":
        return execute_model_debug_asr(
            service, request, started_at=started, _model=model
        )
    raise ValueError("unsupported model type")


def execute_model_debug_chat(
    service: ModelService,
    request: ModelDebugInput,
    *,
    runtime: ModelRuntime | None = None,
    started_at: float | None = None,
    _model: Mapping[str, Any] | None = None,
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
    model = (
        _model
        if _model is not None
        else service.get_model_by_id(request.tenant_id, model_id)
    )
    if model.get("type") != "KnowledgeQA":
        raise ValueError("model is not a chat model")
    if request.file_bytes and not _accepts_images(model, active_runtime):
        raise ValueError("chat model does not accept images")
    if not request.query.strip() and not request.file_bytes:
        raise ValueError("query cannot be empty")
    prepared_image = (
        prepare_embedding_image(request.file_bytes, ImageInputLimits())
        if request.file_bytes
        else None
    )

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.file_bytes),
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

    return _debug_result(started, preview, response, error, observations)


def execute_model_debug_embedding_similarity(
    service: ModelService,
    request: ModelDebugInput,
    *,
    started_at: float | None = None,
    _model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare a query vector with text and image candidates, like Go debug."""
    started = time.monotonic() if started_at is None else started_at
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = (
        _model
        if _model is not None
        else service.get_model_by_id(request.tenant_id, model_id)
    )
    if model.get("type") != "Embedding":
        raise ValueError("model is not an embedding model")
    if not request.query.strip() or (not request.documents and not request.file_bytes):
        raise ValueError("query and at least one candidate are required")

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.file_bytes),
        system_admin=request.system_admin,
    )
    observations: dict[str, Any] = {}
    response = None
    error = None
    try:
        embedder = service.get_embedding_model(request.tenant_id, model_id)
    except Exception as exc:
        return _debug_result(started, preview, response, str(exc), observations)

    prepared_image = None
    if request.file_bytes:
        accepts_images = getattr(embedder, "accepts_images", None)
        if accepts_images is None or not accepts_images():
            raise ValueError("embedding model does not accept images")
        limits = getattr(embedder, "image_limits", lambda: None)()
        prepared_image = prepare_embedding_image(
            request.file_bytes, limits or ImageInputLimits()
        )

    try:
        with using_embed_input_type(EmbedInputType.QUERY):
            query_vector = embedder.embed(request.query)
        observations["dimension"] = len(query_vector)

        results: list[dict[str, Any]] = []

        def add_candidate(
            index: int, kind: str, content: str, vector: list[float]
        ) -> None:
            if len(vector) != len(query_vector):
                raise ValueError(
                    f"{kind} candidate {index} has {len(vector)} dimensions, "
                    f"the query {len(query_vector)}"
                )
            candidate: dict[str, Any] = {
                "index": index,
                "kind": kind,
                "similarity": _cosine_similarity(query_vector, vector),
            }
            if content:
                candidate["content"] = content
            results.append(candidate)

        if request.documents:
            with using_embed_input_type(EmbedInputType.DOCUMENT):
                vectors = embedder.batch_embed(list(request.documents))
            if len(vectors) != len(request.documents):
                raise ValueError(
                    f"{len(vectors)} vectors for {len(request.documents)} documents"
                )
            for index, (document, vector) in enumerate(
                zip(request.documents, vectors, strict=True)
            ):
                add_candidate(index, "text", document, vector)

        if prepared_image is not None:
            with using_embed_input_type(EmbedInputType.DOCUMENT):
                vectors = embedder.batch_embed_images([prepared_image])
            if len(vectors) != 1:
                raise ValueError(f"{len(vectors)} vectors for 1 image")
            add_candidate(len(request.documents), "image", "", vectors[0])

        results.sort(key=lambda candidate: candidate["similarity"], reverse=True)
        observations["result_count"] = len(results)
        response = {"results": results}
    except Exception as exc:
        error = str(exc)

    return _debug_result(started, preview, response, error, observations)


def execute_model_debug_embedding(
    service: ModelService,
    request: ModelDebugInput,
    *,
    started_at: float | None = None,
    _model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Embed one text or image as the regular Go model-debug branch does."""
    started = time.monotonic() if started_at is None else started_at
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = (
        _model
        if _model is not None
        else service.get_model_by_id(request.tenant_id, model_id)
    )
    if model.get("type") != "Embedding":
        raise ValueError("model is not an embedding model")
    if not request.query.strip() and not request.file_bytes:
        raise ValueError("input cannot be empty")

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.file_bytes),
        system_admin=request.system_admin,
    )
    observations: dict[str, Any] = {}
    try:
        embedder = service.get_embedding_model(request.tenant_id, model_id)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)

    if request.file_bytes:
        if request.query.strip():
            raise ValueError("test either text or an image for embedding")
        accepts_images = getattr(embedder, "accepts_images", None)
        if accepts_images is None or not accepts_images():
            raise ValueError("embedding model does not accept images")
        limits = getattr(embedder, "image_limits", lambda: None)()
        image = prepare_embedding_image(
            request.file_bytes, limits or ImageInputLimits()
        )
        try:
            vectors = embedder.batch_embed_images([image])
            observations["result_count"] = len(vectors)
            if vectors:
                observations["dimension"] = len(vectors[0])
            return _debug_result(started, preview, vectors, None, observations)
        except Exception as exc:
            return _debug_result(started, preview, None, str(exc), observations)

    try:
        vector = embedder.embed(request.query)
        observations["dimension"] = len(vector)
        return _debug_result(started, preview, vector, None, observations)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)


def execute_model_debug_rerank(
    service: ModelService,
    request: ModelDebugInput,
    *,
    started_at: float | None = None,
    _model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rerank text documents or one image using the saved model configuration."""
    started = time.monotonic() if started_at is None else started_at
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = (
        _model
        if _model is not None
        else service.get_model_by_id(request.tenant_id, model_id)
    )
    if model.get("type") != "Rerank":
        raise ValueError("model is not a rerank model")
    if not request.query.strip() or (not request.documents and not request.file_bytes):
        raise ValueError("query and documents cannot be empty")

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.file_bytes),
        system_admin=request.system_admin,
    )
    observations: dict[str, Any] = {}
    try:
        reranker = service.get_rerank_model(request.tenant_id, model_id)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)

    if request.file_bytes:
        if request.documents:
            raise ValueError("test either text documents or an image for reranking")
        accepts_images = getattr(reranker, "accepts_images", None)
        if accepts_images is None or not accepts_images():
            raise ValueError("rerank model does not accept images")
        limits = getattr(reranker, "image_limits", lambda: None)()
        image = prepare_embedding_image(
            request.file_bytes, limits or ImageInputLimits()
        )
        try:
            results = reranker.rerank_images(request.query, [image])
            observations["result_count"] = len(results)
            response = [_rank_result_to_dict(result) for result in results]
            return _debug_result(started, preview, response, None, observations)
        except Exception as exc:
            return _debug_result(started, preview, None, str(exc), observations)

    try:
        results = reranker.rerank(request.query, list(request.documents))
        observations["result_count"] = len(results)
        response = [_rank_result_to_dict(result) for result in results]
        return _debug_result(started, preview, response, None, observations)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)


def execute_model_debug_vlm(
    service: ModelService,
    request: ModelDebugInput,
    *,
    started_at: float | None = None,
    _model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one uploaded image and prompt through the configured VLM."""
    started = time.monotonic() if started_at is None else started_at
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = (
        _model
        if _model is not None
        else service.get_model_by_id(request.tenant_id, model_id)
    )
    if model.get("type") != "VLLM":
        raise ValueError("model is not a vision language model")
    if not request.file_bytes:
        raise ValueError("image file is required")

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.file_bytes),
        system_admin=request.system_admin,
    )
    observations: dict[str, Any] = {}
    try:
        vlm = service.get_vlm_model(request.tenant_id, model_id)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)

    try:
        answer = vlm.predict([request.file_bytes], request.query)
        observations["answer_characters"] = len(answer)
        return _debug_result(started, preview, answer, None, observations)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)


def execute_model_debug_asr(
    service: ModelService,
    request: ModelDebugInput,
    *,
    started_at: float | None = None,
    _model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Transcribe the uploaded audio and preserve timed segments and duration."""
    started = time.monotonic() if started_at is None else started_at
    model_id = request.model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")
    model = (
        _model
        if _model is not None
        else service.get_model_by_id(request.tenant_id, model_id)
    )
    if model.get("type") != "ASR":
        raise ValueError("model is not an ASR model")
    if not request.file_bytes:
        raise ValueError("audio file is required")

    preview = build_model_debug_preview(
        model,
        request.query,
        list(request.documents),
        request.options,
        request.file_name,
        len(request.file_bytes),
        system_admin=request.system_admin,
    )
    observations: dict[str, Any] = {}
    try:
        transcriber = service.get_asr_model(request.tenant_id, model_id)
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)

    try:
        result = transcriber.transcribe(request.file_bytes, request.file_name)
        if result is None:
            return _debug_result(started, preview, None, None, observations)
        observations["text_characters"] = len(result.text)
        observations["segment_count"] = len(result.segments)
        return _debug_result(
            started,
            preview,
            _transcription_result_to_dict(result),
            None,
            observations,
        )
    except Exception as exc:
        return _debug_result(started, preview, None, str(exc), observations)


def _debug_result(
    started: float,
    preview: dict[str, Any],
    response: Any,
    error: str | None,
    observations: dict[str, Any],
) -> dict[str, Any]:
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


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    """Mirror ``types.CosineSimilarity`` for equal-width embedding vectors."""
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = sum(value * value for value in left)
    norm_right = sum(value * value for value in right)
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (math.sqrt(norm_left) * math.sqrt(norm_right))


def _rank_result_to_dict(result) -> dict[str, Any]:
    return {
        "index": result.index,
        "document": {"text": result.document.text},
        "relevance_score": result.relevance_score,
    }


def _transcription_result_to_dict(result: TranscriptionResult) -> dict[str, Any]:
    response: dict[str, Any] = {"text": result.text}
    if result.segments:
        response["segments"] = [
            {"start": segment.start, "end": segment.end, "text": segment.text}
            for segment in result.segments
        ]
    if result.duration:
        response["duration"] = result.duration
    return response


def _chat_messages(request: ModelDebugInput, prepared_image=None) -> list[Message]:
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


__all__ = [
    "ModelDebugChatInput",
    "ModelDebugInput",
    "MODEL_DEBUG_MAX_INPUT_BYTES",
    "MODEL_DEBUG_MAX_DOCUMENTS",
    "execute_model_debug_chat",
    "execute_model_debug_embedding",
    "execute_model_debug_embedding_similarity",
    "execute_model_debug_rerank",
    "execute_model_debug_vlm",
    "execute_model_debug_asr",
    "parse_model_debug_request",
    "execute_model_debug",
]
