"""Resolve KB defaults and per-document overrides for the parse pipeline.

Behavior mirrors Go ``ResolveProcessConfig`` and
``Knowledge.ProcessOverrides``. The result is a detached effective snapshot:
resolving one upload never mutates knowledge-base configuration shared by
other documents. Source behavior is ported from Tencent/WeKnora's
``internal/application/service/knowledge_process_config.go`` and the matching
``internal/types`` config models; attribution and license terms remain in
``LICENSE``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass
import json
from typing import Any

from rag_agentic.application.image_attributes import (
    ImageAttrCondition,
    ImageActionsConfig,
    ImageOCRAction,
    resolve_image_actions,
)
from rag_agentic.models.parser_engine import (
    ChunkingConfig,
    ParserEngineRule,
)


@dataclass(frozen=True, slots=True)
class ProcessVLMConfig:
    enabled: bool = False
    model_id: str = ""
    description_language: str = ""
    custom_instructions: str = ""
    model_name: str = ""
    base_url: str = ""
    api_key: str = ""
    interface_type: str = ""

    def is_enabled(self) -> bool:
        """Support both current model bindings and legacy endpoint config."""
        return (self.enabled and bool(self.model_id)) or bool(
            self.model_name and self.base_url
        )


@dataclass(frozen=True, slots=True)
class ProcessASRConfig:
    enabled: bool = False
    model_id: str = ""
    language: str = ""

    def is_enabled(self) -> bool:
        return self.enabled and bool(self.model_id)


@dataclass(frozen=True, slots=True)
class QuestionGenerationProcessConfig:
    model_id: str = ""
    enabled: bool = False
    question_count: int = 0
    custom_instructions: str = ""


@dataclass(frozen=True, slots=True)
class GraphNodeProcessConfig:
    name: str = ""
    chunks: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphRelationProcessConfig:
    node1: str = ""
    node2: str = ""
    type: str = ""


@dataclass(frozen=True, slots=True)
class ExtractProcessConfig:
    enabled: bool = False
    text: str = ""
    tags: tuple[str, ...] = ()
    nodes: tuple[GraphNodeProcessConfig | None, ...] = ()
    relations: tuple[GraphRelationProcessConfig | None, ...] = ()
    custom_instructions: str = ""


@dataclass(frozen=True, slots=True)
class ChunkingConfigOverride:
    """Go's value snapshot plus a nullable token limit pointer."""

    config: ChunkingConfig = field(default_factory=ChunkingConfig)
    token_limit: int | None = None


@dataclass(frozen=True, slots=True)
class ProcessOverrides:
    summary_enabled: bool | None = None
    parser_engine_rules: tuple[ParserEngineRule, ...] | None = None
    parser_engine_overrides: Mapping[str, str] | None = None
    chunking_config: ChunkingConfigOverride | None = None
    enable_multimodel: bool | None = None
    vlm_config: ProcessVLMConfig | None = None
    asr_config: ProcessASRConfig | None = None
    question_generation_config: QuestionGenerationProcessConfig | None = None
    graph_enabled: bool | None = None
    image_attrs_enabled: bool | None = None
    image_pipeline_id: str | None = None
    image_pipeline_params: Mapping[str, Any] | None = None
    image_vector_enabled: bool | None = None
    image_actions: ImageActionsConfig | None = None
    extract_config: ExtractProcessConfig | None = None


@dataclass(frozen=True, slots=True)
class EffectiveProcessConfig:
    summary_enabled: bool
    chunking_config: ChunkingConfig
    enable_multimodel: bool
    vlm_config: ProcessVLMConfig
    asr_config: ProcessASRConfig
    question_generation_config: QuestionGenerationProcessConfig
    graph_enabled: bool
    extract_config: ExtractProcessConfig
    image_attrs_enabled: bool
    image_vector_enabled: bool
    image_actions: ImageActionsConfig
    image_pipeline_id: str
    image_pipeline_params: Mapping[str, Any] | None


def process_overrides_from_metadata(metadata: Any) -> ProcessOverrides | None:
    """Decode ``metadata.process_overrides`` like Go's JSON-backed model.

    Missing and null values preserve pointer semantics. Malformed metadata or
    a field with the wrong JSON type raises ``ValueError``; Go callers that
    intentionally ignore ``ProcessOverrides`` errors can fall back to ``None``.
    """
    metadata_map = _json_mapping(metadata, "metadata")
    if metadata_map is None:
        if metadata in (None, b"", ""):
            return None
        raise ValueError("metadata must be a JSON object")
    raw_overrides = metadata_map.get("process_overrides")
    if raw_overrides is None:
        return None
    overrides = _json_mapping(raw_overrides, "process_overrides")
    if overrides is None:
        raise ValueError("process_overrides must be a JSON object")
    return _parse_process_overrides(overrides)


def resolve_process_config(
    knowledge_base: Mapping[str, Any] | Any,
    overrides: ProcessOverrides | Mapping[str, Any] | None,
) -> EffectiveProcessConfig:
    """Merge KB defaults with document overrides using Go-compatible rules."""
    if knowledge_base is None:
        raise ValueError("knowledge_base is required")
    base_chunking = _chunking_config(_field(knowledge_base, "chunking_config"))
    image_config = _mapping_or_empty(_field(knowledge_base, "image_processing_config"))
    base_vlm = _vlm_config(_field(knowledge_base, "vlm_config"))
    base_asr = _asr_config(_field(knowledge_base, "asr_config"))
    base_extract = _extract_config(_field(knowledge_base, "extract_config"))

    raw_question = _field(knowledge_base, "question_generation_config")
    base_question = _question_config(raw_question)
    summary_model_id = _string(_field(knowledge_base, "summary_model_id"))
    base_question = QuestionGenerationProcessConfig(
        model_id=base_question.model_id.strip() or summary_model_id.strip(),
        enabled=base_question.enabled,
        question_count=base_question.question_count,
        custom_instructions=base_question.custom_instructions,
    )

    indexing = _mapping_or_empty(_field(knowledge_base, "indexing_strategy"))
    effective = EffectiveProcessConfig(
        summary_enabled=True,
        chunking_config=base_chunking,
        enable_multimodel=base_vlm.is_enabled(),
        vlm_config=base_vlm,
        asr_config=base_asr,
        question_generation_config=base_question,
        graph_enabled=_bool(indexing.get("graph_enabled")) and base_extract.enabled,
        extract_config=base_extract,
        image_attrs_enabled=_bool(image_config.get("image_attrs_enabled")),
        image_vector_enabled=_bool(image_config.get("image_vector_enabled")),
        image_actions=resolve_image_actions(image_config.get("image_actions")),
        image_pipeline_id=_resolve_effective_image_pipeline_id(
            _optional_string(image_config.get("image_pipeline")),
            _bool(image_config.get("image_attrs_enabled")),
        ),
        image_pipeline_params=_copy_mapping(image_config.get("image_pipeline_params")),
    )

    selected = coerce_process_overrides(overrides)
    if selected is None:
        return effective

    summary_enabled = (
        selected.summary_enabled
        if selected.summary_enabled is not None
        else effective.summary_enabled
    )
    chunking = _merge_chunking_config(
        effective.chunking_config, selected.chunking_config
    )
    if selected.parser_engine_rules is not None:
        chunking.parser_engine_rules = list(selected.parser_engine_rules)

    enable_multimodel = (
        selected.enable_multimodel
        if selected.enable_multimodel is not None
        else effective.enable_multimodel
    )
    vlm = _merge_vlm_config(effective.vlm_config, selected.vlm_config)
    asr = selected.asr_config or effective.asr_config
    question = _merge_question_config(
        effective.question_generation_config,
        selected.question_generation_config,
    )
    graph_enabled = (
        selected.graph_enabled
        if selected.graph_enabled is not None
        else effective.graph_enabled
    )
    extract = _merge_extract_config(effective.extract_config, selected.extract_config)

    image_attrs_enabled = effective.image_attrs_enabled
    image_pipeline_id = effective.image_pipeline_id
    image_pipeline_params = _copy_mapping(effective.image_pipeline_params)
    if selected.image_attrs_enabled is not None:
        image_attrs_enabled = selected.image_attrs_enabled
        if selected.image_pipeline_id is None:
            selected_pipeline = (
                "smartocr" if image_attrs_enabled else "default"
            )
            if selected_pipeline != image_pipeline_id:
                image_pipeline_params = None
            image_pipeline_id = selected_pipeline
    if selected.image_pipeline_id is not None:
        image_pipeline_id = _normalize_image_pipeline_id(
            selected.image_pipeline_id
        )
        image_pipeline_params = _copy_mapping(selected.image_pipeline_params)
        image_attrs_enabled = image_pipeline_id == "smartocr"

    image_vector_enabled = (
        selected.image_vector_enabled
        if selected.image_vector_enabled is not None
        else effective.image_vector_enabled
    )
    image_actions = _merge_image_actions(
        effective.image_actions, selected.image_actions
    )
    if selected.extract_config is not None:
        graph_enabled = graph_enabled and extract.enabled

    return EffectiveProcessConfig(
        summary_enabled=summary_enabled,
        chunking_config=chunking,
        enable_multimodel=enable_multimodel,
        vlm_config=vlm,
        asr_config=asr,
        question_generation_config=question,
        graph_enabled=graph_enabled and extract.enabled,
        extract_config=extract,
        image_attrs_enabled=image_attrs_enabled,
        image_vector_enabled=image_vector_enabled,
        image_actions=image_actions,
        image_pipeline_id=image_pipeline_id,
        image_pipeline_params=image_pipeline_params,
    )


def _parse_process_overrides(raw: Mapping[str, Any]) -> ProcessOverrides:
    summary = _optional_bool(raw, "summary_enabled")
    graph = _optional_bool(raw, "graph_enabled")
    multimodal = _optional_bool(raw, "enable_multimodel")
    image_attrs = _optional_bool(raw, "image_attrs_enabled")
    image_vector = _optional_bool(raw, "image_vector_enabled")
    image_rules = _optional_rules(raw, "parser_engine_rules")
    parser_engine_overrides = _optional_string_mapping(
        raw.get("parser_engine_overrides"), "parser_engine_overrides"
    )
    chunking = _optional_chunking_override(raw.get("chunking_config"))
    vlm = _optional_config(raw.get("vlm_config"), _parse_vlm_config, "vlm_config")
    asr = _optional_config(raw.get("asr_config"), _parse_asr_config, "asr_config")
    question = _optional_config(
        raw.get("question_generation_config"),
        _parse_question_config,
        "question_generation_config",
    )
    extract = _optional_config(
        raw.get("extract_config"), _parse_extract_config, "extract_config"
    )
    image_pipeline_id = _optional_string(raw.get("image_pipeline"))
    image_params = _optional_mapping(raw.get("image_pipeline_params"), "image_pipeline_params")
    image_actions = _optional_image_actions(raw.get("image_actions"))
    return ProcessOverrides(
        summary_enabled=summary,
        parser_engine_rules=image_rules,
        parser_engine_overrides=parser_engine_overrides,
        chunking_config=chunking,
        enable_multimodel=multimodal,
        vlm_config=vlm,
        asr_config=asr,
        question_generation_config=question,
        graph_enabled=graph,
        image_attrs_enabled=image_attrs,
        image_pipeline_id=image_pipeline_id,
        image_pipeline_params=image_params,
        image_vector_enabled=image_vector,
        image_actions=image_actions,
        extract_config=extract,
    )


def coerce_process_overrides(
    overrides: ProcessOverrides | Mapping[str, Any] | None,
) -> ProcessOverrides | None:
    if overrides is None or isinstance(overrides, ProcessOverrides):
        return overrides
    return _parse_process_overrides(overrides)


def process_overrides_to_mapping(
    overrides: ProcessOverrides | Mapping[str, Any],
) -> dict[str, Any]:
    """Encode overrides using the Go metadata JSON keys and omit nil fields."""
    selected = coerce_process_overrides(overrides)
    if selected is None:
        raise ValueError("process overrides are required")
    encoded: dict[str, Any] = {}
    for name in (
        "summary_enabled",
        "parser_engine_rules",
        "parser_engine_overrides",
        "chunking_config",
        "enable_multimodel",
        "vlm_config",
        "asr_config",
        "question_generation_config",
        "graph_enabled",
        "image_attrs_enabled",
        "image_pipeline_id",
        "image_pipeline_params",
        "image_vector_enabled",
        "image_actions",
        "extract_config",
    ):
        value = getattr(selected, name)
        if value is None:
            continue
        if name == "parser_engine_rules":
            encoded[name] = [_parser_rule_to_mapping(rule) for rule in value]
        elif name == "chunking_config":
            encoded[name] = _chunking_override_to_mapping(value)
        elif name == "image_pipeline_id":
            encoded["image_pipeline"] = value
        elif name == "image_actions":
            encoded[name] = {
                "ocr": {
                    "on": [
                        {"prop": condition.prop, "is": condition.is_value}
                        for condition in value.ocr.on
                    ]
                }
            }
        elif name == "extract_config":
            encoded[name] = _extract_config_to_mapping(value)
        elif name in {
            "vlm_config",
            "asr_config",
            "question_generation_config",
        }:
            encoded[name] = _config_dataclass_to_mapping(value)
        elif name == "image_pipeline_params":
            if value:
                encoded[name] = dict(value)
        elif name == "parser_engine_overrides":
            if value:
                encoded[name] = dict(value)
        else:
            encoded[name] = value
    return encoded


def _chunking_override_to_mapping(value: ChunkingConfigOverride) -> dict[str, Any]:
    config = value.config
    result: dict[str, Any] = {
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "separators": list(config.separators),
    }
    if config.parser_engine_rules:
        result["parser_engine_rules"] = [
            _parser_rule_to_mapping(rule) for rule in config.parser_engine_rules
        ]
    if config.enable_parent_child:
        result["enable_parent_child"] = True
    for key in ("parent_chunk_size", "child_chunk_size", "strategy"):
        item = getattr(config, key)
        if item:
            result[key] = item
    if value.token_limit is not None:
        result["token_limit"] = value.token_limit
    if config.languages:
        result["languages"] = list(config.languages)
    if config.table_metadata_instructions:
        result["table_metadata_instructions"] = config.table_metadata_instructions
    return result


def _parser_rule_to_mapping(value: ParserEngineRule) -> dict[str, Any]:
    result: dict[str, Any] = {"file_types": list(value.file_types), "engine": value.engine}
    if value.xlsx_first_row_as_header is not None:
        result["xlsx_first_row_as_header"] = value.xlsx_first_row_as_header
    return result


def _config_dataclass_to_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, ProcessVLMConfig):
        omit_empty = {"description_language", "custom_instructions"}
    elif isinstance(value, ProcessASRConfig):
        omit_empty = set()
    else:
        omit_empty = {"model_id", "custom_instructions"}
    result = {}
    for item in dataclass_fields(value):
        field_value = getattr(value, item.name)
        if item.name in omit_empty and not field_value:
            continue
        result[item.name] = field_value
    return result


def _extract_config_to_mapping(value: ExtractProcessConfig) -> dict[str, Any]:
    result: dict[str, Any] = {"enabled": value.enabled}
    for key in ("text", "custom_instructions"):
        item = getattr(value, key)
        if item:
            result[key] = item
    if value.tags:
        result["tags"] = list(value.tags)
    if value.nodes:
        result["nodes"] = [
            None
            if item is None
            else {
                "name": item.name,
                **({"chunks": list(item.chunks)} if item.chunks else {}),
                **({"attributes": list(item.attributes)} if item.attributes else {}),
            }
            for item in value.nodes
        ]
    if value.relations:
        result["relations"] = [
            None
            if item is None
            else {"node1": item.node1, "node2": item.node2, "type": item.type}
            for item in value.relations
        ]
    return result


def _optional_chunking_override(value: Any) -> ChunkingConfigOverride | None:
    if value is None:
        return None
    mapping = _require_mapping(value, "chunking_config")
    config = _parse_chunking_override_config(mapping)
    token_limit = _optional_int(mapping, "token_limit")
    return ChunkingConfigOverride(config=config, token_limit=token_limit)


def _merge_chunking_config(
    base: ChunkingConfig, override: ChunkingConfigOverride | None
) -> ChunkingConfig:
    result = _copy_chunking(base)
    if override is None:
        return result
    patch = override.config
    if patch.chunk_size:
        result.chunk_size = patch.chunk_size
    if patch.chunk_overlap:
        result.chunk_overlap = patch.chunk_overlap
    if patch.separators:
        result.separators = list(patch.separators)
    if patch.parser_engine_rules:
        result.parser_engine_rules = list(patch.parser_engine_rules)
    # The upload sends a full parent-child snapshot: false is authoritative.
    result.enable_parent_child = patch.enable_parent_child
    if patch.parent_chunk_size:
        result.parent_chunk_size = patch.parent_chunk_size
    if patch.child_chunk_size:
        result.child_chunk_size = patch.child_chunk_size
    if patch.strategy:
        result.strategy = patch.strategy
    if override.token_limit is not None:
        result.token_limit = override.token_limit
    if patch.languages:
        result.languages = list(patch.languages)
    if patch.table_metadata_instructions:
        result.table_metadata_instructions = patch.table_metadata_instructions
    return result


def _merge_vlm_config(
    base: ProcessVLMConfig, override: ProcessVLMConfig | None
) -> ProcessVLMConfig:
    if override is None:
        return base
    return ProcessVLMConfig(
        enabled=override.enabled,
        model_id=override.model_id,
        description_language=override.description_language or base.description_language,
        custom_instructions=override.custom_instructions or base.custom_instructions,
        model_name=override.model_name,
        base_url=override.base_url,
        api_key=override.api_key,
        interface_type=override.interface_type,
    )


def _merge_question_config(
    base: QuestionGenerationProcessConfig,
    override: QuestionGenerationProcessConfig | None,
) -> QuestionGenerationProcessConfig:
    if override is None:
        return base
    model_id = override.model_id.strip()
    return QuestionGenerationProcessConfig(
        model_id=model_id or base.model_id,
        enabled=override.enabled,
        question_count=override.question_count,
        custom_instructions=override.custom_instructions or base.custom_instructions,
    )


def _merge_extract_config(
    base: ExtractProcessConfig, override: ExtractProcessConfig | None
) -> ExtractProcessConfig:
    if override is None:
        return base
    return ExtractProcessConfig(
        enabled=override.enabled,
        text=override.text or base.text,
        tags=override.tags or base.tags,
        nodes=override.nodes or base.nodes,
        relations=override.relations or base.relations,
        custom_instructions=override.custom_instructions or base.custom_instructions,
    )


def _merge_image_actions(
    base: ImageActionsConfig, override: ImageActionsConfig | None
) -> ImageActionsConfig:
    if override is None or not override.ocr.on:
        return base
    return ImageActionsConfig(ocr=override.ocr)


def _normalize_image_pipeline_id(value: str) -> str:
    return {
        "ob_cap_ocr": "smartocr",
        "caption_ocr": "default",
    }.get(value, value)


def _resolve_effective_image_pipeline_id(
    value: str | None, image_attrs_enabled: bool
) -> str:
    """Mirror effective-config resolution, preserving unknown stored IDs."""
    selected = (value or "").strip()
    if selected:
        return _normalize_image_pipeline_id(selected)
    return "smartocr" if image_attrs_enabled else "default"


def _chunking_config(value: Any) -> ChunkingConfig:
    if isinstance(value, ChunkingConfig):
        return _copy_chunking(value)
    mapping = _mapping_or_empty(value)
    return ChunkingConfig(
        chunk_size=_integer(mapping.get("chunk_size")),
        chunk_overlap=_integer(mapping.get("chunk_overlap")),
        separators=_string_list(mapping.get("separators"), "separators"),
        parser_engine_rules=_rules(mapping.get("parser_engine_rules")),
        enable_parent_child=_bool(mapping.get("enable_parent_child")),
        parent_chunk_size=_integer(mapping.get("parent_chunk_size")),
        child_chunk_size=_integer(mapping.get("child_chunk_size")),
        strategy=_string(mapping.get("strategy")),
        token_limit=_integer(mapping.get("token_limit")),
        languages=_string_list(mapping.get("languages"), "languages"),
        table_metadata_instructions=_string(
            mapping.get("table_metadata_instructions")
        ),
    )


def _copy_chunking(value: ChunkingConfig) -> ChunkingConfig:
    return ChunkingConfig(
        chunk_size=value.chunk_size,
        chunk_overlap=value.chunk_overlap,
        separators=list(value.separators),
        parser_engine_rules=list(value.parser_engine_rules),
        enable_parent_child=value.enable_parent_child,
        parent_chunk_size=value.parent_chunk_size,
        child_chunk_size=value.child_chunk_size,
        strategy=value.strategy,
        token_limit=value.token_limit,
        languages=list(value.languages),
        table_metadata_instructions=value.table_metadata_instructions,
    )


def _vlm_config(value: Any) -> ProcessVLMConfig:
    mapping = _mapping_or_empty(value)
    return ProcessVLMConfig(
        enabled=_bool(mapping.get("enabled")),
        model_id=_string(mapping.get("model_id")),
        description_language=_string(mapping.get("description_language")),
        custom_instructions=_string(mapping.get("custom_instructions")),
        model_name=_string(mapping.get("model_name")),
        base_url=_string(mapping.get("base_url")),
        api_key=_string(mapping.get("api_key")),
        interface_type=_string(mapping.get("interface_type")),
    )


def _asr_config(value: Any) -> ProcessASRConfig:
    mapping = _mapping_or_empty(value)
    return ProcessASRConfig(
        enabled=_bool(mapping.get("enabled")),
        model_id=_string(mapping.get("model_id")),
        language=_string(mapping.get("language")),
    )


def _question_config(value: Any) -> QuestionGenerationProcessConfig:
    mapping = _mapping_or_empty(value)
    return QuestionGenerationProcessConfig(
        model_id=_string(mapping.get("model_id")),
        enabled=_bool(mapping.get("enabled")),
        question_count=_integer(mapping.get("question_count")),
        custom_instructions=_string(mapping.get("custom_instructions")),
    )


def _extract_config(value: Any) -> ExtractProcessConfig:
    mapping = _mapping_or_empty(value)
    return ExtractProcessConfig(
        enabled=_bool(mapping.get("enabled")),
        text=_string(mapping.get("text")),
        tags=tuple(_string_list(mapping.get("tags"), "tags")),
        nodes=_graph_nodes(mapping.get("nodes"), strict=False),
        relations=_graph_relations(mapping.get("relations"), strict=False),
        custom_instructions=_string(mapping.get("custom_instructions")),
    )


def _optional_config(value: Any, parser: Any, name: str) -> Any:
    if value is None:
        return None
    return parser(_require_mapping(value, name))


def _optional_image_actions(value: Any) -> ImageActionsConfig | None:
    if value is None:
        return None
    if isinstance(value, ImageActionsConfig):
        return value
    mapping = _require_mapping(value, "image_actions")
    ocr = _mapping_or_empty(mapping.get("ocr"))
    conditions = ocr.get("on")
    if conditions is None:
        conditions = ()
    if not isinstance(conditions, Sequence) or isinstance(conditions, (str, bytes)):
        raise ValueError("image_actions.ocr.on must be an array")
    return ImageActionsConfig(
        ocr=ImageOCRAction(
            on=tuple(
                _parse_image_attr_condition(condition)
                for condition in conditions
            )
        )
    )


def _parse_image_attr_condition(value: Any) -> ImageAttrCondition:
    if value is None:
        return ImageAttrCondition()
    mapping = _require_mapping(value, "image_actions.ocr.on[]")
    return ImageAttrCondition(
        prop=_strict_string(mapping, "prop"),
        is_value=_strict_string(mapping, "is"),
    )


def _optional_rules(raw: Mapping[str, Any], key: str) -> tuple[ParserEngineRule, ...] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{key} must be an array or null")
    return tuple(
        ParserEngineRule() if item is None else _parser_rule(item)
        for item in value
    )


def _rules(value: Any) -> list[ParserEngineRule]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("parser_engine_rules must be an array")
    return [
        ParserEngineRule() if item is None else _parser_rule(item)
        for item in value
    ]


def _parser_rule(value: Any) -> ParserEngineRule:
    if value is None:
        return ParserEngineRule()
    mapping = _require_mapping(value, "parser_engine_rule")
    first_row = mapping.get("xlsx_first_row_as_header")
    if first_row is not None and type(first_row) is not bool:
        raise ValueError("xlsx_first_row_as_header must be a boolean or null")
    return ParserEngineRule(
        file_types=tuple(_strict_string_list(mapping, "file_types")),
        engine=_strict_string(mapping, "engine"),
        xlsx_first_row_as_header=first_row,
    )


def _parse_chunking_override_config(mapping: Mapping[str, Any]) -> ChunkingConfig:
    return ChunkingConfig(
        chunk_size=_strict_int(mapping, "chunk_size"),
        chunk_overlap=_strict_int(mapping, "chunk_overlap"),
        separators=_strict_string_list(mapping, "separators"),
        parser_engine_rules=_rules(mapping.get("parser_engine_rules")),
        enable_parent_child=_strict_bool(mapping, "enable_parent_child"),
        parent_chunk_size=_strict_int(mapping, "parent_chunk_size"),
        child_chunk_size=_strict_int(mapping, "child_chunk_size"),
        strategy=_strict_string(mapping, "strategy"),
        token_limit=0,
        languages=_strict_string_list(mapping, "languages"),
        table_metadata_instructions=_strict_string(
            mapping, "table_metadata_instructions"
        ),
    )


def _parse_vlm_config(mapping: Mapping[str, Any]) -> ProcessVLMConfig:
    return ProcessVLMConfig(
        enabled=_strict_bool(mapping, "enabled"),
        model_id=_strict_string(mapping, "model_id"),
        description_language=_strict_string(mapping, "description_language"),
        custom_instructions=_strict_string(mapping, "custom_instructions"),
        model_name=_strict_string(mapping, "model_name"),
        base_url=_strict_string(mapping, "base_url"),
        api_key=_strict_string(mapping, "api_key"),
        interface_type=_strict_string(mapping, "interface_type"),
    )


def _parse_asr_config(mapping: Mapping[str, Any]) -> ProcessASRConfig:
    return ProcessASRConfig(
        enabled=_strict_bool(mapping, "enabled"),
        model_id=_strict_string(mapping, "model_id"),
        language=_strict_string(mapping, "language"),
    )


def _parse_question_config(
    mapping: Mapping[str, Any],
) -> QuestionGenerationProcessConfig:
    return QuestionGenerationProcessConfig(
        model_id=_strict_string(mapping, "model_id"),
        enabled=_strict_bool(mapping, "enabled"),
        question_count=_strict_int(mapping, "question_count"),
        custom_instructions=_strict_string(mapping, "custom_instructions"),
    )


def _parse_extract_config(mapping: Mapping[str, Any]) -> ExtractProcessConfig:
    return ExtractProcessConfig(
        enabled=_strict_bool(mapping, "enabled"),
        text=_strict_string(mapping, "text"),
        tags=tuple(_strict_string_list(mapping, "tags")),
        nodes=_graph_nodes(mapping.get("nodes"), strict=True),
        relations=_graph_relations(mapping.get("relations"), strict=True),
        custom_instructions=_strict_string(mapping, "custom_instructions"),
    )


def _strict_bool(mapping: Mapping[str, Any], key: str) -> bool:
    value = mapping.get(key)
    if value is None:
        return False
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def _strict_int(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if value is None:
        return 0
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise ValueError(f"{key} must be a signed 64-bit integer")
    return value


def _strict_string(mapping: Mapping[str, Any], key: str) -> str:
    value = mapping.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _strict_string_list(mapping: Mapping[str, Any], key: str) -> list[str]:
    value = mapping.get(key)
    if value is None:
        return []
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(item, str) for item in value)
    ):
        raise ValueError(f"{key} must be an array of strings")
    return list(value)


def _graph_nodes(value: Any, *, strict: bool) -> tuple[GraphNodeProcessConfig | None, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        if strict:
            raise ValueError("nodes must be an array")
        return ()
    result: list[GraphNodeProcessConfig | None] = []
    for item in value:
        if item is None:
            result.append(None)
            continue
        if not isinstance(item, Mapping):
            if strict:
                raise ValueError("nodes must contain objects or null")
            continue
        result.append(
            GraphNodeProcessConfig(
                name=_graph_string(item, "name", strict),
                chunks=tuple(_graph_string_list(item, "chunks", strict)),
                attributes=tuple(_graph_string_list(item, "attributes", strict)),
            )
        )
    return tuple(result)


def _graph_relations(
    value: Any, *, strict: bool
) -> tuple[GraphRelationProcessConfig | None, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        if strict:
            raise ValueError("relations must be an array")
        return ()
    result: list[GraphRelationProcessConfig | None] = []
    for item in value:
        if item is None:
            result.append(None)
            continue
        if not isinstance(item, Mapping):
            if strict:
                raise ValueError("relations must contain objects or null")
            continue
        result.append(
            GraphRelationProcessConfig(
                node1=_graph_string(item, "node1", strict),
                node2=_graph_string(item, "node2", strict),
                type=_graph_string(item, "type", strict),
            )
        )
    return tuple(result)


def _graph_string(mapping: Mapping[str, Any], key: str, strict: bool) -> str:
    value = mapping.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        if strict:
            raise ValueError(f"{key} must be a string")
        return ""
    return value


def _graph_string_list(
    mapping: Mapping[str, Any], key: str, strict: bool
) -> list[str]:
    value = mapping.get(key)
    if value is None:
        return []
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(item, str) for item in value)
    ):
        if strict:
            raise ValueError(f"{key} must be an array of strings")
        return []
    return list(value)


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if value is None:
        return {}
    if hasattr(value, "__dict__"):
        return vars(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: getattr(value, item.name) for item in dataclass_fields(value)}
    return {}


def _json_mapping(value: Any, name: str) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"{name} is not valid UTF-8") from error
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{name} is not valid JSON: {error}") from error
        return decoded if isinstance(decoded, Mapping) else None
    return None


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _optional_mapping(value: Any, name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    return dict(_require_mapping(value, name))


def _optional_string_mapping(
    value: Any, name: str
) -> Mapping[str, str] | None:
    if value is None:
        return None
    mapping = _require_mapping(value, name)
    if any(not isinstance(key, str) or not isinstance(item, str) for key, item in mapping.items()):
        raise ValueError(f"{name} must map strings to strings")
    return dict(mapping)


def _copy_mapping(value: Any) -> Mapping[str, Any] | None:
    return dict(value) if isinstance(value, Mapping) else None


def _field(source: Any, name: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


def _bool(value: Any) -> bool:
    return value if type(value) is bool else False


def _optional_bool(source: Mapping[str, Any], name: str) -> bool | None:
    value = source.get(name)
    if value is None:
        return None
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean or null")
    return value


def _integer(value: Any) -> int:
    return value if type(value) is int else 0


def _optional_int(source: Mapping[str, Any], name: str) -> int | None:
    value = source.get(name)
    if value is None:
        return None
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise ValueError(f"{name} must be a signed 64-bit integer or null")
    return value


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("image_pipeline must be a string or null")
    return value


def _string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(item, str) for item in value)
    ):
        raise ValueError(f"{name} must be an array of strings")
    return list(value)


__all__ = [
    "ChunkingConfigOverride",
    "EffectiveProcessConfig",
    "ExtractProcessConfig",
    "GraphNodeProcessConfig",
    "GraphRelationProcessConfig",
    "ProcessASRConfig",
    "ProcessOverrides",
    "ProcessVLMConfig",
    "QuestionGenerationProcessConfig",
    "coerce_process_overrides",
    "process_overrides_from_metadata",
    "process_overrides_to_mapping",
    "resolve_process_config",
]
