import json

import pytest

from rag_agentic.application.image_attributes import (
    ImageActionsConfig,
    ImageAttrCondition,
    ImageOCRAction,
)
from rag_agentic.application.knowledge_process_config import (
    ProcessVLMConfig,
    process_overrides_from_metadata,
    resolve_process_config,
)


def _kb(**fields):
    return {
        "summary_model_id": " summary-model ",
        "chunking_config": {
            "chunk_size": 512,
            "chunk_overlap": 50,
            "separators": ["\n\n", "\n"],
            "parser_engine_rules": [
                {"file_types": ["pdf"], "engine": "workspace-pdf"}
            ],
            "enable_parent_child": True,
            "parent_chunk_size": 1200,
            "child_chunk_size": 300,
            "strategy": "recursive",
            "token_limit": 128,
            "languages": ["en"],
            "table_metadata_instructions": "keep table context",
        },
        "vlm_config": {
            "enabled": True,
            "model_id": "vision-base",
            "description_language": "English",
            "custom_instructions": "preserve labels",
        },
        "asr_config": {"enabled": True, "model_id": "asr-base", "language": "vi"},
        "question_generation_config": {
            "model_id": " questions-base ",
            "enabled": True,
            "question_count": 3,
            "custom_instructions": "ask about contracts",
        },
        "indexing_strategy": {"graph_enabled": True},
        "extract_config": {
            "enabled": True,
            "text": "extract entities",
            "tags": ["Person"],
            "nodes": [
                {
                    "name": "Person",
                    "chunks": ["chunk-1"],
                    "attributes": ["department"],
                    "id": "runtime-only-id",
                }
            ],
            "relations": [
                {
                    "node1": "Person",
                    "node2": "Company",
                    "type": "works_for",
                    "id": "runtime-only-id",
                }
            ],
            "custom_instructions": "use source wording",
        },
        "image_processing_config": {
            "image_attrs_enabled": True,
            "image_pipeline": "ob_cap_ocr",
            "image_pipeline_params": {"smartocr.ocr_on_unobserved": False},
            "image_vector_enabled": True,
            "image_actions": {
                "ocr": {"on": [{"prop": "contain.text", "is": "table"}]}
            },
        },
        **fields,
    }


def test_defaults_and_kb_configuration_are_copied_without_mutation():
    kb = _kb()
    result = resolve_process_config(kb, None)

    assert result.summary_enabled
    assert result.chunking_config.chunk_size == 512
    assert result.chunking_config.parser_engine_rules[0].engine == "workspace-pdf"
    assert result.enable_multimodel
    assert result.vlm_config.model_id == "vision-base"
    assert result.asr_config.is_enabled()
    assert result.question_generation_config.model_id == "questions-base"
    assert result.graph_enabled
    assert result.extract_config.tags == ("Person",)
    assert result.extract_config.nodes[0].name == "Person"
    assert result.extract_config.nodes[0].chunks == ("chunk-1",)
    assert result.extract_config.relations[0].type == "works_for"
    assert not hasattr(result.extract_config.nodes[0], "id")
    assert result.image_attrs_enabled
    assert result.image_pipeline_id == "smartocr"
    assert result.image_vector_enabled
    assert result.image_actions.ocr.on == (
        ImageAttrCondition("contain.text", "table"),
    )
    result.chunking_config.separators.append("changed")
    assert kb["chunking_config"]["separators"] == ["\n\n", "\n"]


def test_nullable_overrides_preserve_zero_false_and_replacement_semantics():
    result = resolve_process_config(
        _kb(),
        {
            "summary_enabled": False,
            "chunking_config": {
                "chunk_size": 1024,
                "chunk_overlap": 0,
                "enable_parent_child": False,
                "token_limit": 0,
            },
            "parser_engine_rules": [
                {"file_types": ["docx"], "engine": "upload-docx"}
            ],
            "enable_multimodel": False,
            "vlm_config": {"enabled": False, "model_id": ""},
            "asr_config": {"enabled": False, "model_id": "other-asr"},
            "question_generation_config": {
                "enabled": False,
                "question_count": 0,
                "model_id": " override-model ",
            },
            "graph_enabled": False,
            "extract_config": {"enabled": False},
        },
    )

    assert not result.summary_enabled
    assert result.chunking_config.chunk_size == 1024
    assert result.chunking_config.chunk_overlap == 50  # zero inherits for this field
    assert not result.chunking_config.enable_parent_child
    assert result.chunking_config.token_limit == 0  # pointer zero explicitly disables
    assert result.chunking_config.resolve_parser_engine("pdf") == ""
    assert result.chunking_config.resolve_parser_engine("docx") == "upload-docx"
    assert not result.enable_multimodel
    assert result.vlm_config.description_language == "English"
    assert result.vlm_config.custom_instructions == "preserve labels"
    assert not result.asr_config.enabled
    assert result.asr_config.model_id == "other-asr"
    assert result.question_generation_config.model_id == "override-model"
    assert result.question_generation_config.custom_instructions == "ask about contracts"
    assert not result.graph_enabled
    assert not result.extract_config.enabled
    assert result.extract_config.text == "extract entities"


def test_empty_top_level_parser_rules_clear_kb_rules_but_null_inherits():
    kb = _kb()
    clear = resolve_process_config(kb, {"parser_engine_rules": []})
    inherit = resolve_process_config(kb, {"parser_engine_rules": None})

    assert clear.chunking_config.parser_engine_rules == []
    assert inherit.chunking_config.resolve_parser_engine("pdf") == "workspace-pdf"


def test_partial_chunking_parser_rules_do_not_clear_existing_rules():
    result = resolve_process_config(
        _kb(), {"chunking_config": {"chunk_size": 900, "parser_engine_rules": []}}
    )
    assert result.chunking_config.chunk_size == 900
    assert result.chunking_config.resolve_parser_engine("pdf") == "workspace-pdf"


def test_question_model_falls_back_to_summary_and_trims_explicit_override():
    kb = _kb(question_generation_config={"enabled": True, "question_count": 2})
    default = resolve_process_config(kb, None)
    override = resolve_process_config(
        kb, {"question_generation_config": {"model_id": "  selected  "}}
    )
    assert default.question_generation_config.model_id == "summary-model"
    assert override.question_generation_config.model_id == "selected"


def test_question_and_vlm_prompt_fields_inherit_only_when_override_is_blank():
    result = resolve_process_config(
        _kb(),
        {
            "vlm_config": {"enabled": True, "model_id": "vision-override"},
            "question_generation_config": {"enabled": True, "question_count": 5},
        },
    )
    assert result.vlm_config.model_id == "vision-override"
    assert result.vlm_config.description_language == "English"
    assert result.vlm_config.custom_instructions == "preserve labels"
    assert result.question_generation_config.custom_instructions == "ask about contracts"


def test_graph_fanout_always_requires_effective_extract_config():
    assert not resolve_process_config(
        {"indexing_strategy": {"graph_enabled": True}},
        {"graph_enabled": True},
    ).graph_enabled
    assert resolve_process_config(
        {
            "indexing_strategy": {"graph_enabled": True},
            "extract_config": {"enabled": True},
        },
        {"graph_enabled": True},
    ).graph_enabled


@pytest.mark.parametrize(
    ("base_attrs", "base_id", "override", "expected_id", "expected_params"),
    [
        (False, "", {"image_attrs_enabled": True}, "smartocr", None),
        (True, "", {"image_attrs_enabled": False}, "default", None),
        (False, "default", {"image_attrs_enabled": True}, "smartocr", None),
        (
            False,
            "default",
            {
                "image_attrs_enabled": True,
                "image_pipeline": "caption_ocr",
                "image_pipeline_params": {"default.caption_enabled": False},
            },
            "default",
            {"default.caption_enabled": False},
        ),
    ],
)
def test_image_pipeline_id_and_params_are_resolved_as_a_pair(
    base_attrs, base_id, override, expected_id, expected_params
):
    image_config = {
        "image_attrs_enabled": base_attrs,
        "image_pipeline_params": {"default.caption_enabled": True},
    }
    if base_id:
        image_config["image_pipeline"] = base_id
    result = resolve_process_config(
        {"image_processing_config": image_config}, override
    )
    assert result.image_pipeline_id == expected_id
    assert result.image_pipeline_params == expected_params
    assert result.image_attrs_enabled is (expected_id == "smartocr")


def test_explicit_unknown_kb_pipeline_id_is_preserved_for_validation():
    result = resolve_process_config(
        {"image_processing_config": {"image_pipeline": "removed-pipeline"}}, None
    )
    assert result.image_pipeline_id == "removed-pipeline"


def test_image_action_override_replaces_nonempty_clause_and_ignores_empty_clause():
    kb = _kb()
    ignored_empty = resolve_process_config(
        kb, {"image_actions": {"ocr": {"on": []}}}
    )
    replacement = resolve_process_config(
        kb,
        {"image_actions": {"ocr": {"on": [{"prop": "contain.text", "is": "block"}]}}},
    )
    assert ignored_empty.image_actions.ocr.on == (
        ImageAttrCondition("contain.text", "table"),
    )
    assert replacement.image_actions.ocr.on == (
        ImageAttrCondition("contain.text", "block"),
    )


def test_image_actions_default_to_complete_builtin_policy():
    result = resolve_process_config({}, None)
    assert result.image_actions == ImageActionsConfig(
        ocr=ImageOCRAction(
            on=(
                ImageAttrCondition("contain.text", "block"),
                ImageAttrCondition("contain.data_visual", "true"),
            )
        )
    )


def test_legacy_vlm_configuration_keeps_multimodal_enabled():
    result = resolve_process_config(
        {"vlm_config": {"model_name": "old-model", "base_url": "http://vlm"}},
        None,
    )
    assert result.enable_multimodel


def test_metadata_override_decoder_accepts_mapping_bytes_and_json_strings():
    expected = process_overrides_from_metadata(
        {"process_overrides": {"summary_enabled": False}}
    )
    from_bytes = process_overrides_from_metadata(
        b'{"process_overrides":{"summary_enabled":false}}'
    )
    from_json_string = process_overrides_from_metadata(
        json.dumps({"process_overrides": {"summary_enabled": False}})
    )
    assert expected == from_bytes == from_json_string
    parser = process_overrides_from_metadata(
        {
            "process_overrides": {
                "parser_engine_overrides": {"pdf_force_scanned": "true"}
            }
        }
    )
    assert parser.parser_engine_overrides == {"pdf_force_scanned": "true"}
    assert process_overrides_from_metadata({}) is None
    assert process_overrides_from_metadata({"process_overrides": None}) is None


@pytest.mark.parametrize(
    "metadata",
    [
        "not-json",
        {"process_overrides": []},
        {"process_overrides": {"summary_enabled": "false"}},
        {"process_overrides": {"vlm_config": {"enabled": "true"}}},
        {"process_overrides": {"chunking_config": {"token_limit": True}}},
        {"process_overrides": {"extract_config": {"nodes": [{"name": 12}]}}},
        {"process_overrides": {"parser_engine_overrides": {"pdf": True}}},
    ],
)
def test_malformed_metadata_overrides_fail_whole_decode(metadata):
    with pytest.raises(ValueError):
        process_overrides_from_metadata(metadata)


def test_none_kb_is_rejected_explicitly():
    with pytest.raises(ValueError, match="knowledge_base is required"):
        resolve_process_config(None, None)


def test_runtime_vlm_config_and_custom_process_vlm_config_are_distinct():
    assert ProcessVLMConfig(enabled=True, model_id="vision").is_enabled()
