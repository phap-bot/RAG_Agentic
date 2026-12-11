"""Application orchestration for one queued image-multimodal task.

This ports ``ImageMultimodalService.Handle`` while keeping queue, repositories,
model construction, and image processing behind explicit dependencies. A
Python worker can call this entry point without importing the Go/asynq runtime.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from hashlib import sha256
import json
import logging
from threading import Event
from typing import Any, Protocol

from opentelemetry.context import Context

from rag_agentic.application.image_task_lifecycle import (
    KnowledgeBaseRepository,
    KnowledgeRepository,
    RetryMetadata,
    SkipRetryError,
    is_final_task_attempt,
    should_drop_orphaned_multimodal,
    should_finalize_image_task,
    wrap_skip_retry,
)
from rag_agentic.application.image_chunks import ImageChunkContext, build_image_child_chunks
from rag_agentic.application.image_indexing import (
    ImageChunkRepository,
    PrecomputedVectorIndex,
    TextChunkIndex,
    index_image_chunks,
    index_image_vector,
)
from rag_agentic.application.image_pipeline import (
    ImagePreprocessor,
    resolve_image_pipeline_id,
    run_default_image_pipeline,
    run_smart_ocr_pipeline,
)
from rag_agentic.models.embedding_contracts import ImageInputLimits
from rag_agentic.models.imageprep import prepare_embedding_image
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    TaskEnqueuer,
    finalize_multimodal_images,
)

logger = logging.getLogger(__name__)


class ModelResolver(Protocol):
    def __call__(self, payload: Mapping[str, Any]) -> tuple[Any, Any]: ...


class ImageProcessor(Protocol):
    def __call__(
        self,
        payload: Mapping[str, Any],
        model: Any,
        model_config: Any,
        output: dict[str, Any],
    ) -> None: ...


class ImageReader(Protocol):
    def __call__(self, payload: Mapping[str, Any]) -> bytes: ...


def handle_image_multimodal_task(
    task_payload: bytes | str | Mapping[str, Any],
    *,
    counter: MultimodalPendingCounter,
    enqueuer: TaskEnqueuer | None,
    post_process_task_factory: Callable[[dict[str, Any]], Any],
    resolve_vlm: ModelResolver,
    process_image: ImageProcessor,
    knowledge_repository: KnowledgeRepository | None = None,
    knowledge_base_repository: KnowledgeBaseRepository | None = None,
    is_superseded: Callable[[Mapping[str, Any]], bool] | None = None,
    native_retry_count: int | None = None,
    native_max_retry: int | None = None,
    fallback_retry: RetryMetadata | None = None,
    trace_context: Context | None = None,
    cancellation_event: Event | None = None,
    finalize_attempts: int = 3,
    finalize_backoff_seconds: float = 0.5,
) -> dict[str, Any] | None:
    """Run lifecycle policy for a single image task and finalize it exactly once.

    The task runner supplies retry metadata; ``resolve_vlm`` owns tenant/model
    configuration resolution; ``process_image`` owns read, OCR, persistence,
    and indexing. Stale attempts never decrement the current batch counter.
    """
    payload = _decode_payload(task_payload)
    final_attempt = is_final_task_attempt(
        native_retry_count=native_retry_count,
        native_max_retry=native_max_retry,
        fallback=fallback_retry,
    )

    if is_superseded is not None and is_superseded(payload):
        logger.info(
            "Dropping superseded multimodal attempt %s for %s",
            payload.get("attempt", 0),
            payload.get("knowledge_id", ""),
        )
        return None

    try:
        drop = should_drop_orphaned_multimodal(
            payload,
            knowledge_repository=knowledge_repository,
            knowledge_base_repository=knowledge_base_repository,
        )
    except Exception as error:
        if final_attempt:
            try:
                _finalize(
                    counter, payload, enqueuer, post_process_task_factory,
                    trace_context, cancellation_event, finalize_attempts,
                    finalize_backoff_seconds,
                )
            except Exception as finalize_error:
                raise RuntimeError(
                    f"orphan check failed: {error}; multimodal finalize failed: {finalize_error}"
                ) from error
        raise

    if drop:
        logger.info(
            "Dropping orphaned multimodal image %s for %s",
            payload.get("image_url", ""),
            payload.get("knowledge_id", ""),
        )
        _finalize(
            counter, payload, enqueuer, post_process_task_factory,
            trace_context, cancellation_event, finalize_attempts,
            finalize_backoff_seconds,
        )
        return None

    output: dict[str, Any] = {}
    task_error: Exception | None = None
    try:
        model, model_config = resolve_vlm(payload)
        model_id = _config_value(model_config, "model_id")
        output["vlm_model_id"] = model_id.strip() if isinstance(model_id, str) and model_id.strip() else "legacy_inline"
        try:
            process_image(payload, model, model_config, output)
        except Exception as error:
            wrapped = wrap_skip_retry(error)
            task_error = wrapped if isinstance(wrapped, Exception) else error
    except Exception as error:
        task_error = error

    if should_finalize_image_task(task_error, is_final_attempt=final_attempt):
        try:
            _finalize(
                counter, payload, enqueuer, post_process_task_factory,
                trace_context, cancellation_event, finalize_attempts,
                finalize_backoff_seconds,
            )
        except Exception as finalize_error:
            if task_error is None:
                raise
            task_error.add_note(f"multimodal finalize also failed: {finalize_error}")

    if task_error is not None:
        raise task_error
    return output


def process_image_multimodal(
    payload: Mapping[str, Any],
    model: Any,
    model_config: Any,
    output: dict[str, Any],
    *,
    image_reader: ImageReader,
    repository: ImageChunkRepository,
    needs_embedding_model: bool,
    embedding_model: Any | None,
    text_index: TextChunkIndex | None,
    knowledge_base: Mapping[str, Any] | None = None,
    vector_index: PrecomputedVectorIndex | None = None,
    preprocessor: ImagePreprocessor | None = None,
    cancellation_event: Event | None = None,
    now: Any = None,
    id_factory: Callable[[], str] | None = None,
) -> None:
    """Run Go ``processImage`` over injected reader, model, and repositories."""
    try:
        image_bytes = image_reader(payload)
    except Exception as error:
        output["outcome"] = "skipped_unreadable_image"
        output["error"] = str(error)
        raise RuntimeError(f"read source image: {error}") from error

    output["image_bytes"] = len(image_bytes)
    try:
        prepare_embedding_image(image_bytes, ImageInputLimits())
    except Exception as error:
        output["input_error"] = str(error)
        output["outcome"] = "skipped_unreadable_image"
        raise SkipRetryError(f"invalid source image: {error}") from error

    image_url = _string_value(payload.get("image_url"))
    image_info = {
        "sha256": sha256(image_bytes).hexdigest(),
        "url": image_url,
        "original_url": image_url,
        "start_pos": 0,
        "end_pos": 0,
        "caption": "",
        "ocr_text": "",
    }
    pipeline_id = resolve_image_pipeline_id(
        _string_value(payload.get("image_pipeline")),
        bool(payload.get("image_attrs_enabled", False)),
    )
    pipeline_params = payload.get("image_pipeline_params")
    if not isinstance(pipeline_params, Mapping):
        pipeline_params = {}
    language = _string_value(payload.get("language"))
    description_language = _string_value(_config_value(model_config, "description_language"))
    custom_instructions = _string_value(_config_value(model_config, "custom_instructions"))
    image_source_type = _string_value(payload.get("image_source_type"))

    if pipeline_id == "smartocr":
        image_actions = payload.get("image_actions")
        result = run_smart_ocr_pipeline(
            model,
            image_bytes,
            image_source_type=image_source_type,
            image_actions=image_actions if isinstance(image_actions, Mapping) else None,
            params=pipeline_params,
            language=language or None,
            description_language=description_language,
            custom_instructions=custom_instructions,
            preprocessor=preprocessor,
            cancellation_event=cancellation_event,
        )
    else:
        result = run_default_image_pipeline(
            model,
            image_bytes,
            image_source_type=image_source_type,
            params=pipeline_params,
            language=language or "en-US",
            description_language=description_language,
            custom_instructions=custom_instructions,
            cancellation_event=cancellation_event,
        )

    output.update(result.trace)
    image_info["caption"] = result.caption
    image_info["ocr_text"] = result.ocr_text
    _set_image_source_attrs(image_info, result.attrs, payload)
    chunks = build_image_child_chunks(
        ImageChunkContext(
            tenant_id=_int_value(payload.get("tenant_id")),
            knowledge_id=_string_value(payload.get("knowledge_id")),
            knowledge_base_id=_string_value(payload.get("knowledge_base_id")),
            parent_chunk_id=_string_value(payload.get("chunk_id")),
            source_locators=_source_locators(payload.get("source_locators")),
        ),
        image_info,
        caption=result.caption,
        ocr_text=result.ocr_text,
        now=now,
        id_factory=id_factory,
    )
    output["chunks_created"] = len(chunks)

    extraction_failed = (
        output.get("caption.error") is not None
        or output.get("observation.error") is not None
        or output.get("ocr.result") in {"failed", "skipped_observation_failed"}
    )
    if not chunks and extraction_failed:
        output["outcome"] = "failed"
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("image processing cancelled with no content produced")
        if result.vlm_error is not None:
            raise RuntimeError(f"image produced no content: {result.vlm_error}") from result.vlm_error
        raise RuntimeError(
            "image produced no content "
            f"(ocr_status={output.get('ocr.result')}, caption_error={output.get('caption.error')})"
        )

    if output.get("ocr.result") == "failed":
        output["outcome"] = "partial_failure"
    if not chunks:
        output["outcome"] = "skipped_no_content"
        return

    try:
        repository.create_chunks(chunks)
    except Exception as error:
        raise RuntimeError(f"create multimodal chunks: {error}") from error

    image_index_eligible = index_image_chunks(
        chunks=chunks,
        needs_embedding_model=needs_embedding_model,
        repository=repository,
        embedding_model=embedding_model,
        text_index=text_index,
    )
    output["indexed"] = True
    if (
        image_index_eligible
        and knowledge_base is not None
        and embedding_model is not None
        and vector_index is not None
    ):
        vector_payload = dict(payload)
        vector_payload.setdefault("parent_chunk_id", payload.get("chunk_id", ""))
        status = index_image_vector(
            knowledge_base=knowledge_base,
            payload=vector_payload,
            image_bytes=image_bytes,
            chunks=chunks,
            model=embedding_model,
            repository=repository,
            vector_index=vector_index,
            id_factory=id_factory,
            now=now,
        )
        if status:
            output["image_vector"] = status

    if "outcome" not in output:
        output["outcome"] = "done"


def _set_image_source_attrs(
    image_info: dict[str, Any], attrs: Any, payload: Mapping[str, Any]
) -> None:
    attributes = deepcopy(getattr(attrs, "attributes", {}))
    if not isinstance(attributes, dict):
        attributes = {}
    attributes.pop("source.page", None)
    attributes.pop("source.image_index", None)

    page = 0
    for locator in _source_locators(payload.get("source_locators")):
        if locator.get("type") != "pdf":
            continue
        value = locator.get("page")
        if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= (1 << 53) - 1:
            page = value if page == 0 else min(page, value)
    if page:
        attributes["source.page"] = page

    image_index = payload.get("image_index", 0)
    if (
        isinstance(image_index, int)
        and not isinstance(image_index, bool)
        and 0 <= image_index <= (1 << 53) - 1
    ):
        attributes["source.image_index"] = image_index

    schema = _string_value(getattr(attrs, "schema", "")) or "attrs/2"
    source = getattr(attrs, "source", None)
    source_info = {
        "schema": _string_value(getattr(source, "schema", "")),
        "prompt": _string_value(getattr(source, "prompt", "")),
    }
    if getattr(source, "custom", False):
        source_info["custom"] = True
    attrs_info: dict[str, Any] = {"schema": schema, "source": source_info}
    if attributes:
        attrs_info["attrs"] = attributes
    image_info["attrs"] = attrs_info


def _source_locators(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [locator for locator in value if isinstance(locator, Mapping)]


def _string_value(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _int_value(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _decode_payload(task_payload: bytes | str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(task_payload, Mapping):
        return dict(task_payload)
    try:
        decoded = json.loads(task_payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"unmarshal image multimodal payload: {error}") from error
    if not isinstance(decoded, Mapping):
        raise ValueError("unmarshal image multimodal payload: expected a JSON object")
    return dict(decoded)


def _config_value(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _finalize(
    counter: MultimodalPendingCounter,
    payload: Mapping[str, Any],
    enqueuer: TaskEnqueuer | None,
    task_factory: Callable[[dict[str, Any]], Any],
    trace_context: Context | None,
    cancellation_event: Event | None,
    attempts: int,
    backoff_seconds: float,
) -> None:
    finalize_multimodal_images(
        counter,
        payload,
        enqueuer,
        task_factory=task_factory,
        trace_context=trace_context,
        cancellation_event=cancellation_event,
        attempts=attempts,
        backoff_seconds=backoff_seconds,
    )
