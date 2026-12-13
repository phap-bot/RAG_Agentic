"""Decode and describe images returned by Agent tools.

Tool images are untrusted evidence. This module mirrors Go's bounded VLM
fallback: descriptions are aligned to image order, each batch has a finite
wait, malformed data is skipped, and provider errors become empty observations.
The behavior follows Tencent/WeKnora's ``internal/agent/tool_images.go`` and
``internal/types/image_read.go``; see the repository ``LICENSE`` for original
attribution and terms.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event
from typing import Protocol

from rag_agentic.models.agent import ToolResult

TOOL_IMAGE_BRIEF_PROMPT = (
    "Describe this image in at most 120 words. Include its type, key labels, numbers and relationships. "
    "For charts and tables, associate every reported value with its category, series/legend and unit, using one "
    "labelled row per category. Distinguish axis tick labels from data values. Never infer these associations "
    "from text reading order; mark ambiguous labels or values as unclear. Keep observed values separate from "
    "estimates or calculations. Do not transcribe long passages. Say when content is illegible; do not guess. "
    "Plain text only."
)
TOOL_IMAGE_FULL_PROMPT = (
    "Read this image closely. Transcribe readable text and all chart/table values; describe diagram elements and "
    "relationships. For charts and tables, associate every reported value with its category, series/legend and "
    "unit, using one labelled row per category. Distinguish axis tick labels from data values. Never infer these "
    "associations from text reading order; mark ambiguous labels or values as unclear. Keep observed values "
    "separate from estimates or calculations. Mark illegible content rather than guessing. Plain text only."
)
_FOCUS_MAX_CHARS = 300
_DESCRIBE_CONCURRENCY = 4
_DESCRIBE_TIMEOUT_SECONDS = 120


class ToolImageDescriber(Protocol):
    def __call__(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        cancellation_event: Event | None = None,
    ) -> str: ...


class VisionModel(Protocol):
    def predict(
        self,
        image_bytes: list[bytes],
        prompt: str,
        options: object | None = None,
        *,
        cancellation_event: Event | None = None,
    ) -> str: ...


def adapt_vlm_tool_image_describer(vlm: VisionModel) -> ToolImageDescriber:
    """Adapt the shared VLM contract to the Agent's one-image callback."""
    def describe(
        image_bytes: bytes,
        prompt: str,
        *,
        cancellation_event: Event | None = None,
    ) -> str:
        return vlm.predict(
            [image_bytes], prompt, cancellation_event=cancellation_event
        )

    return describe


def tool_image_prompt(result: ToolResult) -> str:
    """Build the bounded VLM prompt requested by the tool call."""
    prompt = (
        TOOL_IMAGE_FULL_PROMPT if result.image_detail == "full" else TOOL_IMAGE_BRIEF_PROMPT
    )
    focus = result.image_focus.strip()[:_FOCUS_MAX_CHARS]
    if focus:
        prompt += (
            "\nThe assistant is looking for: "
            + focus
            + "\nAddress that first, saying plainly if the image does not show it."
        )
    return prompt


def describe_tool_result_images(
    result: ToolResult,
    describer: ToolImageDescriber,
    *,
    cancellation_event: Event | None = None,
) -> list[str]:
    """Describe each image independently while preserving input order."""
    descriptions = [""] * len(result.images)
    if not result.images:
        return descriptions
    prompt = tool_image_prompt(result)
    for offset in range(0, len(result.images), _DESCRIBE_CONCURRENCY):
        if cancellation_event is not None and cancellation_event.is_set():
            break
        batch = result.images[offset : offset + _DESCRIBE_CONCURRENCY]
        executor = ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="tool-image-vlm")
        futures = {}
        for index, data_uri in enumerate(batch, start=offset):
            try:
                raw_image = decode_data_uri_bytes(data_uri)
            except (ValueError, base64.binascii.Error):
                continue
            future = executor.submit(
                describer,
                raw_image,
                prompt,
                cancellation_event=cancellation_event,
            )
            futures[future] = index
        try:
            for future in as_completed(futures, timeout=_DESCRIBE_TIMEOUT_SECONDS):
                try:
                    descriptions[futures[future]] = (future.result() or "").strip()
                except Exception:
                    # A failed image description must not fail the Agent tool round.
                    continue
        except TimeoutError:
            for future in futures:
                future.cancel()
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    return descriptions


def decode_data_uri_bytes(data_uri: str) -> bytes:
    """Decode standard or unpadded base64 image data URIs."""
    if not data_uri.startswith("data:"):
        raise ValueError("not a data URI")
    _header, separator, encoded = data_uri.partition(";base64,")
    if not separator:
        raise ValueError("unsupported data URI encoding (expected base64)")
    try:
        return base64.b64decode(encoded, validate=True)
    except base64.binascii.Error:
        padding = "=" * (-len(encoded) % 4)
        try:
            return base64.b64decode(encoded + padding, validate=True)
        except base64.binascii.Error as exc:
            raise ValueError("invalid base64 image data") from exc
