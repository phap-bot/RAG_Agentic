"""Validate and persist document processing overrides before a parse task.

Ports ``ValidateProcessOverrides``, ``ApplyKnowledgeProcessOverrides`` and the
shared file-import gate from Go. Validation completes before knowledge metadata
is mutated, so rejected overrides never become persistent task state.
Source behavior comes from Tencent/WeKnora's
``internal/application/service/knowledge_process_config.go`` and
``internal/utils/import_filetypes.go``; attribution and license terms remain in
the repository ``LICENSE``.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import replace
import json
from typing import Any

from rag_agentic.application.image_pipeline import broken_image_pipeline_rules
from rag_agentic.application.knowledge_process_config import (
    EffectiveProcessConfig,
    ProcessOverrides,
    coerce_process_overrides,
    process_overrides_to_mapping,
    resolve_process_config,
)
from rag_agentic.models.parser_engine import validate_upload_parser_options


MAX_CUSTOM_PROMPT_INSTRUCTIONS_LENGTH = 4000
BAD_REQUEST_CODE = 1000
IMPORT_PREREQUISITE_MISSING_CODE = 2400
HTTP_BAD_REQUEST = 400

SUPPORTED_IMPORT_EXTENSIONS = frozenset(
    {
        "pdf", "txt", "docx", "doc", "wps", "epub", "docm", "odt", "rtf",
        "html", "htm", "mhtml", "md", "markdown", "xmind", "png", "jpg",
        "jpeg", "gif", "bmp", "tiff", "webp", "csv", "xlsx", "xls", "et",
        "pptx", "ppt", "dps", "json", "xlsm", "ods", "pptm", "odp", "mp3",
        "wav", "m4a", "flac", "ogg",
    }
)
IMAGE_FILE_TYPES = frozenset({"jpg", "jpeg", "png", "gif", "webp", "bmp", "svg", "tiff"})
AUDIO_FILE_TYPES = frozenset({"mp3", "wav", "m4a", "flac", "ogg"})
VIDEO_FILE_TYPES = frozenset({"mp4", "mov", "avi", "mkv", "webm", "wmv", "flv"})


class ProcessConfigBadRequest(ValueError):
    """Bad user configuration corresponding to Go ``ErrBadRequest``."""

    code = BAD_REQUEST_CODE
    http_status = HTTP_BAD_REQUEST


class ImportPrerequisiteError(ProcessConfigBadRequest):
    """Import cannot proceed until the KB has its required VLM or ASR model."""

    code = IMPORT_PREREQUISITE_MISSING_CODE


def validate_process_overrides(
    knowledge_base: Mapping[str, Any] | Any,
    overrides: ProcessOverrides | Mapping[str, Any] | None,
    file_types: list[str] | tuple[str, ...],
) -> None:
    """Validate one override snapshot; ``None`` deliberately skips all gates."""
    if overrides is None:
        return
    selected = _coerce_for_validation(overrides)
    _validate_parser_overrides(selected)
    effective = resolve_process_config(knowledge_base, selected)
    _validate_effective_process_config(effective, file_types)


def apply_knowledge_process_overrides(
    knowledge_base: Mapping[str, Any] | Any,
    knowledge: MutableMapping[str, Any] | None,
    overrides: ProcessOverrides | Mapping[str, Any] | None,
    file_types: list[str] | tuple[str, ...],
    *,
    enable_multimodel: bool | None = None,
) -> EffectiveProcessConfig:
    """Validate, persist and return effective settings, matching Go apply order.

    No import prerequisite is checked when ``overrides`` is ``None``. A legacy
    multimodal flag only applies when the process override did not set one.
    Existing metadata keys are preserved, and metadata changes only after all
    validation succeeds.
    """
    selected = _coerce_for_validation(overrides) if overrides is not None else None
    effective = resolve_process_config(knowledge_base, selected)
    effective = _apply_legacy_multimodal_flag(
        effective, selected, enable_multimodel
    )
    if selected is None:
        return effective

    _validate_parser_overrides(selected)
    _validate_effective_process_config(effective, file_types)
    if knowledge is None:
        return effective

    metadata = _metadata_mapping(knowledge.get("metadata"))
    metadata["process_overrides"] = process_overrides_to_mapping(selected)
    knowledge["metadata"] = metadata
    return effective


def resolve_file_import_process_config(
    knowledge_base: Mapping[str, Any] | Any,
    file_type: str,
    process_overrides: ProcessOverrides | Mapping[str, Any] | None,
    *,
    enable_multimodel: bool | None = None,
) -> EffectiveProcessConfig:
    """Resolve settings for a file import after extension and model checks."""
    normalized_file_type = normalize_import_extension(file_type)
    _validate_import_file_type(normalized_file_type)
    selected = (
        _coerce_for_validation(process_overrides)
        if process_overrides is not None
        else None
    )
    effective = resolve_process_config(knowledge_base, selected)
    effective = _apply_legacy_multimodal_flag(
        effective, selected, enable_multimodel
    )
    if selected is not None:
        _validate_parser_overrides(selected)
        _validate_effective_process_config(effective, [normalized_file_type])
    else:
        _validate_default_file_import_requirements(
            effective, normalized_file_type
        )
    return effective


def normalize_import_extension(extension: str) -> str:
    """Match Go ``NormalizeImportExtension``: trim, lowercase, strip one dot."""
    return extension.strip().lower().removeprefix(".")


def _validate_import_file_type(file_type: str) -> None:
    if not file_type or file_type == "unknown":
        raise ProcessConfigBadRequest("无法确定文件类型")
    if file_type in VIDEO_FILE_TYPES:
        raise ProcessConfigBadRequest("暂不支持上传视频文件")
    if file_type not in SUPPORTED_IMPORT_EXTENSIONS:
        raise ProcessConfigBadRequest(f"不支持的文件类型: {file_type}")


def _validate_default_file_import_requirements(
    effective: EffectiveProcessConfig,
    file_type: str,
) -> None:
    if file_type in IMAGE_FILE_TYPES and not effective.vlm_config.is_enabled():
        raise ImportPrerequisiteError("上传图片文件需要设置VLM模型")
    # With no document overrides the effective ASR binding is the KB setting.
    if file_type in AUDIO_FILE_TYPES and not effective.asr_config.is_enabled():
        raise ImportPrerequisiteError("上传音频文件需要设置ASR语音识别模型")


def _validate_effective_process_config(
    effective: EffectiveProcessConfig,
    file_types: list[str] | tuple[str, ...],
) -> None:
    normalized_types = tuple(file_type.lower() for file_type in file_types)
    if any(file_type in IMAGE_FILE_TYPES for file_type in normalized_types):
        if not effective.vlm_config.is_enabled():
            raise ImportPrerequisiteError("上传图片文件需要设置VLM模型")
    if any(file_type in AUDIO_FILE_TYPES for file_type in normalized_types):
        if not effective.asr_config.is_enabled():
            raise ImportPrerequisiteError("上传音频文件需要设置ASR语音识别模型")

    prompt_instructions = (
        ("table metadata instructions", effective.chunking_config.table_metadata_instructions),
        ("image instructions", effective.vlm_config.custom_instructions),
        (
            "question generation instructions",
            effective.question_generation_config.custom_instructions,
        ),
        ("graph extraction instructions", effective.extract_config.custom_instructions),
    )
    for name, instructions in prompt_instructions:
        if len(instructions) > MAX_CUSTOM_PROMPT_INSTRUCTIONS_LENGTH:
            raise ProcessConfigBadRequest(
                f"{name} exceeds {MAX_CUSTOM_PROMPT_INSTRUCTIONS_LENGTH} characters"
            )

    if effective.enable_multimodel:
        broken = broken_image_pipeline_rules(
            effective.image_pipeline_id, effective.image_pipeline_params
        )
        if broken:
            first = broken[0]
            field = first.get("field", "")
            message_key = first.get("message_key", "")
            message = (
                f"image pipeline field {field} is invalid: {message_key}"
                if field
                else f"image pipeline configuration is invalid: {message_key}"
            )
            raise ProcessConfigBadRequest(message)


def _validate_parser_overrides(overrides: ProcessOverrides) -> None:
    try:
        validate_upload_parser_options(overrides.parser_engine_overrides)
    except ValueError as error:
        raise ProcessConfigBadRequest(str(error)) from error


def _coerce_for_validation(
    overrides: ProcessOverrides | Mapping[str, Any],
) -> ProcessOverrides:
    try:
        selected = coerce_process_overrides(overrides)
    except ValueError as error:
        raise ProcessConfigBadRequest(str(error)) from error
    if selected is None:
        raise ProcessConfigBadRequest("process overrides are required")
    return selected


def _apply_legacy_multimodal_flag(
    effective: EffectiveProcessConfig,
    overrides: ProcessOverrides | None,
    legacy_value: bool | None,
) -> EffectiveProcessConfig:
    if legacy_value is None:
        return effective
    if type(legacy_value) is not bool:
        raise ProcessConfigBadRequest("enable_multimodel must be a boolean")
    if overrides is None or overrides.enable_multimodel is None:
        return replace(effective, enable_multimodel=legacy_value)
    return effective


def _metadata_mapping(value: Any) -> dict[str, Any]:
    if value is None or value == b"" or value == "":
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("knowledge metadata is not valid UTF-8") from error
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"knowledge metadata is not valid JSON: {error}") from error
        if isinstance(decoded, Mapping):
            return dict(decoded)
    raise ValueError("knowledge metadata must be a JSON object")


__all__ = [
    "AUDIO_FILE_TYPES",
    "BAD_REQUEST_CODE",
    "HTTP_BAD_REQUEST",
    "IMAGE_FILE_TYPES",
    "IMPORT_PREREQUISITE_MISSING_CODE",
    "MAX_CUSTOM_PROMPT_INSTRUCTIONS_LENGTH",
    "SUPPORTED_IMPORT_EXTENSIONS",
    "VIDEO_FILE_TYPES",
    "ImportPrerequisiteError",
    "ProcessConfigBadRequest",
    "apply_knowledge_process_overrides",
    "normalize_import_extension",
    "resolve_file_import_process_config",
    "validate_process_overrides",
]
