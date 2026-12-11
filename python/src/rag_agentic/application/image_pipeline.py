"""Image OCR actions and the observation-first smart OCR pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from threading import Event
from typing import Any, Mapping, Protocol

from rag_agentic.application.image_attributes import (
    IMAGE_ATTR_REGISTRY,
    ImageAttrs,
    decide_ocr,
    injected_image_attr_names,
    parse_image_attrs_response,
    resolve_image_actions,
)
from rag_agentic.application.temporary_document_parse import (
    _OCR_PROMPT,
    _SCANNED_PDF_OCR_PROMPT,
    _validate_ocr_text,
)
from rag_agentic.models.chat_langfuse import llm_call_metadata
from rag_agentic.models.vlm_runtime import PredictOptions, VLMTruncatedCompletion

logger = logging.getLogger(__name__)

SMART_OCR_PIPELINE_ID = "smartocr"
DEFAULT_IMAGE_PIPELINE_ID = "default"
SMART_OCR_PIPELINE_NAME = "Observe, caption, then decide on OCR"
SMART_OCR_PIPELINE_DESCRIPTION = (
    "Observe the image's attributes and describe it first, then decide from the attributes "
    "whether OCR is worth a pass, saving model calls."
)
PREPROCESS_MODE_OFF = "off"
PREPROCESS_MODE_AUTO = "auto"
PREPROCESS_MODE_ALWAYS = "always"
PREPROCESS_TIMEOUT_SECONDS = 60

_SMART_OCR_FIELDS = (
    {
        "key": "preprocess.mode",
        "type": "enum",
        "label": "Document preprocessing",
        "description": (
            "Straighten and crop a photographed page before OCR reads it. Auto asks the describe "
            "round whether the page needs it; Off never does; Always does it unconditionally."
        ),
        "default": PREPROCESS_MODE_OFF,
        "options": [PREPROCESS_MODE_AUTO, PREPROCESS_MODE_OFF, PREPROCESS_MODE_ALWAYS],
        "decides_action": False,
    },
    {
        "key": "ocr_on_unobserved",
        "type": "bool",
        "label": "OCR after an unobserved image",
        "description": (
            "Still read an image whose attributes could not be observed, so a missed block of text "
            "costs one extra call instead of being lost. Turn it off only with a model reliable "
            "enough to answer every attribute line."
        ),
        "default": True,
        "options": [],
        "decides_action": False,
    },
    {
        "key": "observation.thinking_enabled",
        "type": "bool",
        "label": "Observe and describe with thinking",
        "description": (
            "Let the model think before observing the attributes and describing the image. Rarely "
            "needed: it costs latency, and on some models long reasoning truncates the answer. "
            "Enable only when necessary."
        ),
        "default": False,
        "options": [],
        "group": "advanced",
        "decides_action": False,
    },
    {
        "key": "ocr.thinking_enabled",
        "type": "bool",
        "label": "OCR with thinking",
        "description": (
            "Let the model think before transcribing. Rarely needed: it costs latency, and on some "
            "models long reasoning truncates the text. Enable only when necessary."
        ),
        "default": False,
        "options": [],
        "group": "advanced",
        "decides_action": False,
    },
    {
        "key": "note_flow",
        "type": "note",
        "label": "The observation decides",
        "description": (
            "The image is described and observed first; the attributes that come back decide whether "
            "OCR is worth a second pass at all. When they say the page needs straightening, it is "
            "straightened and its surroundings cropped before reading — and if that step is "
            "unavailable or declines, the original photograph is read instead, never something worse."
        ),
        "default": None,
        "options": [],
        "group": "note",
        "decides_action": False,
    },
)


class ImageVLM(Protocol):
    def predict(
        self,
        image_bytes: list[bytes],
        prompt: str,
        options: PredictOptions | None = None,
        *,
        cancellation_event: Event | None = None,
    ) -> str: ...


class ImagePreprocessor(Protocol):
    def preprocess_image(
        self, image: bytes, *, timeout: float | None = None
    ) -> tuple[bytes, bool]: ...


@dataclass(frozen=True, slots=True)
class SmartOCRResult:
    attrs: ImageAttrs
    caption: str
    ocr_text: str
    image_bytes: bytes
    trace: dict[str, Any] = field(default_factory=dict)
    vlm_error: Exception | None = None


def smart_ocr_pipeline_spec() -> dict[str, Any]:
    """Return the panel schema in declaration order, matching the Go contract."""
    return {
        "id": SMART_OCR_PIPELINE_ID,
        "name": SMART_OCR_PIPELINE_NAME,
        "description": SMART_OCR_PIPELINE_DESCRIPTION,
        "fields": [dict(field) for field in _SMART_OCR_FIELDS],
    }


def default_image_pipeline_spec() -> dict[str, Any]:
    """Return the manual pipeline settings and validation rule from Go."""
    return {
        "id": DEFAULT_IMAGE_PIPELINE_ID,
        "name": "Manual: pick the parsing actions",
        "description": "The user switches the parsing actions on or off to fit the task.",
        "fields": [
            {
                "key": "caption_enabled",
                "type": "bool",
                "label": "Enable caption",
                "description": (
                    "Ask the model for a one-line description of every image and store it as the caption."
                ),
                "default": True,
                "options": [],
                "decides_action": True,
            },
            {
                "key": "ocr_enabled",
                "type": "bool",
                "label": "Enable OCR",
                "description": "Extract the text that appears in the image.",
                "default": True,
                "options": [],
                "decides_action": True,
            },
            {
                "key": "caption.thinking_enabled",
                "type": "bool",
                "label": "Caption with thinking",
                "description": (
                    "Let the model think before writing the caption. Rarely needed: it costs latency, "
                    "and on some models long reasoning truncates the caption. Enable only when necessary."
                ),
                "default": False,
                "options": [],
                "group": "advanced",
                "decides_action": False,
            },
            {
                "key": "ocr.thinking_enabled",
                "type": "bool",
                "label": "OCR with thinking",
                "description": (
                    "Let the model think before transcribing. Rarely needed: it costs latency, and on some "
                    "models long reasoning truncates the text. Enable only when necessary."
                ),
                "default": False,
                "options": [],
                "group": "advanced",
                "decides_action": False,
            },
            {
                "key": "note_actions",
                "type": "note",
                "label": "The two actions are independent",
                "description": (
                    "Switch them separately: with OCR off the image is still described, and with caption "
                    "off its text is still read. Only switching both off leaves an image untouched, "
                    "which is why the panel refuses that combination."
                ),
                "default": None,
                "options": [],
                "group": "note",
                "decides_action": False,
            },
        ],
        "rules": [{
            "at_least_one": ["caption_enabled", "ocr_enabled"],
            "message_key": "imagePipeline.errors.noActionEnabled",
        }],
    }


def list_image_pipelines() -> list[dict[str, Any]]:
    """List pipeline settings in stable ID order, matching the Go registry."""
    specs = [default_image_pipeline_spec(), smart_ocr_pipeline_spec()]
    return sorted(specs, key=lambda spec: spec["id"])


def resolve_image_pipeline_id(pipeline_id: str | None, attrs_enabled: bool = False) -> str:
    """Resolve current and legacy IDs; unknown values use the legacy flag fallback."""
    pipeline_id = (pipeline_id or "").strip()
    aliases = {"caption_ocr": DEFAULT_IMAGE_PIPELINE_ID, "ob_cap_ocr": SMART_OCR_PIPELINE_ID}
    normalized = aliases.get(pipeline_id, pipeline_id)
    if normalized in {DEFAULT_IMAGE_PIPELINE_ID, SMART_OCR_PIPELINE_ID}:
        return normalized
    return SMART_OCR_PIPELINE_ID if attrs_enabled else DEFAULT_IMAGE_PIPELINE_ID


def broken_image_pipeline_rules(
    pipeline_id: str | None, params: Mapping[str, Any] | None
) -> list[dict[str, str]]:
    """Return every broken setting rule using the same defaults as execution."""
    resolved_id = resolve_image_pipeline_id(pipeline_id)
    if resolved_id != DEFAULT_IMAGE_PIPELINE_ID:
        return []
    values = params or {}
    caption = _bool_pipeline_param(values, "caption_enabled", True)
    ocr = _bool_pipeline_param(values, "ocr_enabled", True)
    if caption or ocr:
        return []
    return [{
        "message_key": "imagePipeline.errors.noActionEnabled",
        "field": "caption_enabled",
    }]


def run_smart_ocr_pipeline(
    model: ImageVLM,
    image_bytes: bytes,
    *,
    image_source_type: str = "",
    image_actions: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    language: str | None = None,
    description_language: str = "",
    custom_instructions: str = "",
    preprocessor: ImagePreprocessor | None = None,
    preprocess_timeout: float = PREPROCESS_TIMEOUT_SECONDS,
    cancellation_event: Event | None = None,
) -> SmartOCRResult:
    """Observe first, apply the configured OCR policy, then preprocess and OCR.

    The trace records action order and outcomes using the Go action contract.
    Model failures are returned as trace data so a caller can preserve a valid
    caption even when OCR fails.
    """
    stored = params or {}
    mode = _param(stored, "preprocess.mode", PREPROCESS_MODE_OFF)
    if not isinstance(mode, str):
        mode = PREPROCESS_MODE_OFF
    on_unobserved = _bool_param(stored, "ocr_on_unobserved", True)
    observation_thinking = _bool_param(stored, "observation.thinking_enabled", False)
    ocr_thinking = _bool_param(stored, "ocr.thinking_enabled", False)
    caption_enabled = _bool_param(stored, "observation.caption_enabled", True)
    trace: dict[str, Any] = {
        "config": {
            "smartocr.preprocess.mode": mode,
            "smartocr.ocr_on_unobserved": on_unobserved,
            "smartocr.observation.thinking_enabled": observation_thinking,
            "smartocr.ocr.thinking_enabled": ocr_thinking,
        },
        "actions": [],
    }
    attrs = ImageAttrs()
    caption = ""
    ocr_text = ""
    current_image = bytes(image_bytes)
    first_vlm_error: Exception | None = None

    # Observation and description share one call. Attributes are retained even
    # when the caller suppresses the description slot.
    trace["actions"].append("observation")
    observation_prompt = build_image_attrs_prompt(
        language or _default_language(),
        description_language=description_language,
        custom_instructions=custom_instructions,
        ask_geometry=mode == PREPROCESS_MODE_AUTO,
    )
    try:
        with llm_call_metadata("image_observation", ""):
            raw_observation = model.predict(
                [current_image],
                observation_prompt,
                PredictOptions(thinking=observation_thinking),
                cancellation_event=cancellation_event,
            )
    except Exception as exc:
        first_vlm_error = exc
        trace["observation.error"] = str(exc)
        trace["observation.result"] = "failed"
        trace["observation.caption_result"] = "failed"
    else:
        observation, _ = parse_image_attrs_response(raw_observation)
        attrs = observation.attrs
        if caption_enabled and observation.description:
            caption = observation.description
            trace["observation.caption_result"] = "done"
            trace["observation.caption_chars"] = len(caption)
            trace["observation.caption_preview"] = _preview(caption)
        elif not caption_enabled:
            trace["observation.caption_result"] = "skipped_disabled"
        else:
            trace["observation.caption_result"] = "empty"

        asked = injected_image_attr_names(mode == PREPROCESS_MODE_AUTO)
        answered = sum(name in attrs.attributes for name in asked)
        trace["observation.result"] = (
            "none" if answered == 0 else "partial" if answered < len(asked) else "all_done"
        )

    trace["image_attrs"] = attrs.attributes
    policy = resolve_image_actions(image_actions)
    if not decide_ocr(attrs, policy, on_unobserved):
        trace["ocr.result"] = (
            "skipped_observation_failed"
            if trace.get("observation.result") in {"none", "failed"}
            else "skipped_attr_policy"
        )
        return SmartOCRResult(attrs, caption, ocr_text, current_image, trace, first_vlm_error)

    # Preprocess is a no-op unless requested, available, and useful. Any failure
    # leaves current_image untouched, so the following OCR still has a source.
    trace["actions"].append("preprocess")
    if mode == PREPROCESS_MODE_OFF:
        trace["preprocess.result"] = "skipped_off"
    elif preprocessor is None:
        trace["preprocess.result"] = "skipped_no_capability"
    elif mode != PREPROCESS_MODE_ALWAYS and not _preprocess_is_worthwhile(attrs):
        if attrs.text_extent() not in {"block", "sparse"}:
            trace["preprocess.result"] = "skipped_no_text"
        else:
            trace["preprocess.result"] = "skipped_already_tidy"
    else:
        try:
            rectified, fallback = preprocessor.preprocess_image(
                current_image, timeout=preprocess_timeout
            )
        except Exception as exc:
            trace["preprocess.result"] = "failed"
            trace["preprocess.error"] = str(exc)
            logger.warning("image preprocessing failed", exc_info=True)
        else:
            if fallback or not rectified:
                trace["preprocess.result"] = "skipped_declined"
            else:
                current_image = bytes(rectified)
                trace["preprocess.result"] = "done"
                trace["preprocess.bytes"] = len(current_image)

    # OCR is a separate model action. Business instructions are intentionally
    # excluded from its system-owned output contract.
    trace["actions"].append("ocr")
    trace["ocr.prompt"] = "scanned_pdf" if image_source_type == "scanned_pdf" else "default"
    prompt = _SCANNED_PDF_OCR_PROMPT if image_source_type == "scanned_pdf" else _OCR_PROMPT
    trace["ocr.chars"] = 0
    try:
        with llm_call_metadata("image_ocr", ""):
            raw_ocr = model.predict(
                [current_image], prompt, PredictOptions(thinking=ocr_thinking),
                cancellation_event=cancellation_event,
            )
    except Exception as exc:
        if first_vlm_error is None:
            first_vlm_error = exc
        trace["ocr.result"] = "failed"
        trace["ocr.error_code"] = (
            "OCR_TRUNCATED" if isinstance(exc, VLMTruncatedCompletion) else "OCR_REQUEST_FAILED"
        )
        trace["ocr.error"] = str(exc)
        return SmartOCRResult(attrs, caption, ocr_text, current_image, trace, first_vlm_error)

    trace["ocr.raw_chars"] = len(raw_ocr)
    try:
        cleaned = _validate_ocr_text(raw_ocr)
    except ValueError as exc:
        trace["ocr.result"] = "failed"
        trace["ocr.error_code"] = "OCR_INVALID_OUTPUT"
        trace["ocr.error"] = str(exc)
        trace["ocr.rejection_reason"] = str(exc).rsplit(":", 1)[-1].strip()
        return SmartOCRResult(attrs, caption, ocr_text, current_image, trace, first_vlm_error)
    if cleaned:
        ocr_text = cleaned
        trace["ocr.result"] = "done"
        trace["ocr.chars"] = len(ocr_text)
        trace["ocr.preview"] = _preview(ocr_text)
    else:
        trace["ocr.result"] = "skipped_no_text"
    return SmartOCRResult(attrs, caption, ocr_text, current_image, trace, first_vlm_error)


def run_default_image_pipeline(
    model: ImageVLM,
    image_bytes: bytes,
    *,
    image_source_type: str = "",
    params: Mapping[str, Any] | None = None,
    language: str = "en-US",
    description_language: str = "",
    custom_instructions: str = "",
    cancellation_event: Event | None = None,
) -> SmartOCRResult:
    """Run the manual caption/OCR pipeline in its stable action order.

    Each action is gated independently. Caption failure is recorded and does
    not prevent OCR from recovering text; OCR failure is recorded without
    discarding a valid caption. OCR never receives business instructions.
    """
    stored = params or {}
    caption_enabled = _bool_pipeline_param(
        stored, "caption_enabled", True
    )
    ocr_enabled = _bool_pipeline_param(stored, "ocr_enabled", True)
    caption_thinking = _bool_pipeline_param(
        stored, "caption.thinking_enabled", False
    )
    ocr_thinking = _bool_pipeline_param(stored, "ocr.thinking_enabled", False)
    trace: dict[str, Any] = {
        "config": {
            "default.caption_enabled": caption_enabled,
            "default.ocr_enabled": ocr_enabled,
            "default.caption.thinking_enabled": caption_thinking,
            "default.ocr.thinking_enabled": ocr_thinking,
        },
        "actions": ["caption", "ocr"],
    }
    attrs = ImageAttrs()
    caption = ""
    ocr_text = ""
    first_vlm_error: Exception | None = None

    if not caption_enabled:
        trace["caption.result"] = "skipped_disabled"
    else:
        caption_prompt = _caption_prompt(
            description_language or _language_name(language), custom_instructions
        )
        trace["caption.thinking_enabled"] = caption_thinking
        try:
            with llm_call_metadata("image_caption", ""):
                raw_caption = model.predict(
                    [bytes(image_bytes)],
                    caption_prompt,
                    PredictOptions(thinking=caption_thinking),
                    cancellation_event=cancellation_event,
                )
        except Exception as exc:
            first_vlm_error = exc
            trace["caption.result"] = "failed"
            trace["caption.error"] = str(exc)
        else:
            caption = raw_caption.strip()
            if caption:
                trace["caption.result"] = "done"
                trace["caption.chars"] = len(caption)
                trace["caption.preview"] = _preview(caption)
            else:
                trace["caption.result"] = "empty"

    if not ocr_enabled:
        trace["ocr.result"] = "skipped_disabled"
        return SmartOCRResult(attrs, caption, ocr_text, bytes(image_bytes), trace, first_vlm_error)

    trace["ocr.thinking_enabled"] = ocr_thinking
    trace["ocr.prompt"] = "scanned_pdf" if image_source_type == "scanned_pdf" else "default"
    prompt = _SCANNED_PDF_OCR_PROMPT if image_source_type == "scanned_pdf" else _OCR_PROMPT
    trace["ocr.chars"] = 0
    try:
        with llm_call_metadata("image_ocr", ""):
            raw_ocr = model.predict(
                [bytes(image_bytes)], prompt, PredictOptions(thinking=ocr_thinking),
                cancellation_event=cancellation_event,
            )
    except Exception as exc:
        if first_vlm_error is None:
            first_vlm_error = exc
        trace["ocr.result"] = "failed"
        trace["ocr.error_code"] = (
            "OCR_TRUNCATED" if isinstance(exc, VLMTruncatedCompletion) else "OCR_REQUEST_FAILED"
        )
        trace["ocr.error"] = str(exc)
        return SmartOCRResult(attrs, caption, ocr_text, bytes(image_bytes), trace, first_vlm_error)

    trace["ocr.raw_chars"] = len(raw_ocr)
    try:
        cleaned = _validate_ocr_text(raw_ocr)
    except ValueError as exc:
        trace["ocr.result"] = "failed"
        trace["ocr.error_code"] = "OCR_INVALID_OUTPUT"
        trace["ocr.error"] = str(exc)
        trace["ocr.rejection_reason"] = str(exc).rsplit(":", 1)[-1].strip()
        return SmartOCRResult(attrs, caption, ocr_text, bytes(image_bytes), trace, first_vlm_error)
    if cleaned:
        ocr_text = cleaned
        trace["ocr.result"] = "done"
        trace["ocr.chars"] = len(ocr_text)
        trace["ocr.preview"] = _preview(ocr_text)
    else:
        trace["ocr.result"] = "skipped_no_text"
    return SmartOCRResult(attrs, caption, ocr_text, bytes(image_bytes), trace, first_vlm_error)


def build_image_attrs_prompt(
    language: str,
    *,
    description_language: str = "",
    custom_instructions: str = "",
    ask_geometry: bool = False,
) -> str:
    display_language = description_language.strip() or _language_name(language)
    prompt = (
        f"Observe the following about the image, then describe its main content in {display_language}.\n\n"
        "Output one line per observation using exactly this format, then a DESCRIPTION line:\n\n"
    )
    for spec in IMAGE_ATTR_REGISTRY:
        if spec.wants_injection(ask_geometry):
            allowed = " | ".join(value.value for value in spec.values)
            prompt += f"{spec.name}: <{allowed}>\n"
    prompt += "DESCRIPTION: <one or two sentences>\n\nRules:\n"
    for spec in IMAGE_ATTR_REGISTRY:
        if spec.wants_injection(ask_geometry):
            prompt += f"- {spec.name}: {spec.question}\n"
    prompt += "- Output only those lines. No preamble, no summary, no extra commentary.\n"
    instructions = custom_instructions.strip()
    if instructions:
        prompt = (
            f"{prompt.rstrip()}\n\n<image_description_business_instructions>\n"
            f"{instructions}\n</image_description_business_instructions>\n"
            "Apply these business instructions only when they do not conflict with the system-owned "
            "output format, citation, safety, or factuality rules."
        )
    return prompt


def _param(params: Mapping[str, Any], key: str, default: Any) -> Any:
    full_key = f"{SMART_OCR_PIPELINE_ID}.{key}"
    value = params.get(full_key)
    return default if value is None else value


def _bool_pipeline_param(params: Mapping[str, Any], key: str, default: bool) -> bool:
    return _bool_pipeline_value(params, DEFAULT_IMAGE_PIPELINE_ID, key, default)


def _bool_pipeline_value(
    params: Mapping[str, Any], pipeline_id: str, key: str, default: bool
) -> bool:
    value = params.get(f"{pipeline_id}.{key}")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value in {"true", "1", "on"}
    return default


def _caption_prompt(language: str, custom_instructions: str) -> str:
    prompt = (
        "Provide a brief and concise description of the main content of the image "
        f"in {language.strip() or 'English'}."
    )
    instructions = custom_instructions.strip()
    if not instructions:
        return prompt
    return (
        f"{prompt}\n\n<image_description_business_instructions>\n"
        f"{instructions}\n</image_description_business_instructions>\n"
        "Apply these business instructions only when they do not conflict with the system-owned "
        "output format, citation, safety, or factuality rules."
    )


def _bool_param(params: Mapping[str, Any], key: str, default: bool) -> bool:
    value = _param(params, key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value in {"true", "1", "on"}
    return default


def _preprocess_is_worthwhile(attrs: ImageAttrs) -> bool:
    if attrs.text_extent() not in {"block", "sparse"}:
        return False
    upright, upright_observed = attrs.upright()
    croppable = attrs.margin() in {"", "large"}
    rotated = upright_observed and not upright
    return croppable or rotated


def _language_name(locale: str) -> str:
    names = {
        "zh-CN": "Chinese (Simplified)", "zh": "Chinese (Simplified)", "zh-Hans": "Chinese (Simplified)",
        "zh-TW": "Chinese (Traditional)", "zh-HK": "Chinese (Traditional)", "zh-Hant": "Chinese (Traditional)",
        "en-US": "English", "en": "English", "en-GB": "English",
        "vi-VN": "Vietnamese", "vi": "Vietnamese", "ko-KR": "Korean", "ko": "Korean",
        "ja-JP": "Japanese", "ja": "Japanese", "ru-RU": "Russian", "ru": "Russian",
        "fr-FR": "French", "fr": "French", "de-DE": "German", "de": "German",
        "es-ES": "Spanish", "es": "Spanish", "pt-BR": "Portuguese", "pt": "Portuguese",
    }
    return names.get(locale, locale)


def _default_language() -> str:
    configured = os.getenv("WEKNORA_LANGUAGE", "").strip().lower()
    if configured in {"vi", "vi-vn"}:
        return "vi-VN"
    if configured in {"en", "en-us", "en-gb"}:
        return "en-US"
    return "en-US"


def _preview(text: str, max_characters: int = 200) -> str:
    collapsed = " ".join(text.strip().replace("\t", " ").splitlines())
    collapsed = " ".join(collapsed.split())
    return collapsed if len(collapsed) <= max_characters else collapsed[:max_characters] + "...(truncated)"
