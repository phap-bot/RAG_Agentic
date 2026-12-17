import json

import pytest

from rag_agentic.application.knowledge_process_config import (
    process_overrides_from_metadata,
    resolve_process_config,
)
from rag_agentic.application.knowledge_process_validation import (
    IMPORT_PREREQUISITE_MISSING_CODE,
    ImportPrerequisiteError,
    ProcessConfigBadRequest,
    apply_knowledge_process_overrides,
    normalize_import_extension,
    resolve_file_import_process_config,
    validate_process_overrides,
)


def _kb(**fields):
    return {
        "summary_model_id": "summary-model",
        "chunking_config": {"chunk_size": 512},
        "vlm_config": {"enabled": True, "model_id": "vlm-base"},
        "asr_config": {"enabled": True, "model_id": "asr-base"},
        "question_generation_config": {"enabled": True, "question_count": 3},
        "indexing_strategy": {"graph_enabled": True},
        "extract_config": {"enabled": True},
        **fields,
    }


def test_validate_nil_overrides_skips_media_and_prompt_gates():
    assert validate_process_overrides({}, None, ["png"]) is None


@pytest.mark.parametrize(
    ("file_type", "kb_fields", "expected_message"),
    [
        ("png", {"vlm_config": {}}, "上传图片文件需要设置VLM模型"),
        ("mp3", {"asr_config": {}}, "上传音频文件需要设置ASR语音识别模型"),
    ],
)
def test_media_prerequisites_are_typed_bad_request_errors(
    file_type, kb_fields, expected_message
):
    with pytest.raises(ImportPrerequisiteError, match=expected_message) as raised:
        validate_process_overrides(_kb(**kb_fields), {}, [file_type])
    assert raised.value.code == IMPORT_PREREQUISITE_MISSING_CODE
    assert raised.value.http_status == 400


@pytest.mark.parametrize(
    ("file_type", "override", "expected_message"),
    [
        ("png", {"vlm_config": {"enabled": True}}, "上传图片文件需要设置VLM模型"),
        ("wav", {"asr_config": {"enabled": True}}, "上传音频文件需要设置ASR语音识别模型"),
    ],
)
def test_model_prerequisite_requires_effective_model_binding(
    file_type, override, expected_message
):
    with pytest.raises(ImportPrerequisiteError, match=expected_message):
        validate_process_overrides(_kb(vlm_config={}, asr_config={}), override, [file_type])


def test_override_model_binding_can_satisfy_media_prerequisite():
    validate_process_overrides(
        _kb(vlm_config={}, asr_config={}),
        {
            "vlm_config": {"enabled": True, "model_id": "vision"},
            "asr_config": {"enabled": True, "model_id": "speech"},
        },
        ["png", "wav"],
    )


def test_non_media_types_do_not_require_vlm_or_asr():
    validate_process_overrides(_kb(vlm_config={}, asr_config={}), {}, ["pdf", "txt"])


@pytest.mark.parametrize(
    ("overrides", "field_name"),
    [
        ({"chunking_config": {"table_metadata_instructions": "x" * 4001}}, "table metadata instructions"),
        ({"vlm_config": {"custom_instructions": "x" * 4001}}, "image instructions"),
        ({"question_generation_config": {"custom_instructions": "x" * 4001}}, "question generation instructions"),
        ({"extract_config": {"custom_instructions": "x" * 4001}}, "graph extraction instructions"),
    ],
)
def test_oversized_effective_prompt_instructions_are_rejected(overrides, field_name):
    with pytest.raises(ProcessConfigBadRequest, match=field_name) as raised:
        validate_process_overrides(_kb(), overrides, ["txt"])
    assert raised.value.code == 1000
    assert raised.value.http_status == 400


def test_prompt_instruction_length_counts_unicode_codepoints_and_accepts_limit():
    validate_process_overrides(
        _kb(), {"vlm_config": {"custom_instructions": "🧠" * 4000}}, ["txt"]
    )


def test_manual_image_pipeline_must_keep_one_action_when_multimodal_enabled():
    overrides = {
        "enable_multimodel": True,
        "image_pipeline": "default",
        "image_pipeline_params": {
            "default.caption_enabled": False,
            "default.ocr_enabled": False,
        },
    }
    with pytest.raises(ProcessConfigBadRequest, match="caption_enabled is invalid"):
        validate_process_overrides(_kb(), overrides, ["pdf"])


def test_image_pipeline_rules_are_skipped_when_multimodal_is_disabled():
    validate_process_overrides(
        _kb(),
        {
            "enable_multimodel": False,
            "image_pipeline": "default",
            "image_pipeline_params": {
                "default.caption_enabled": False,
                "default.ocr_enabled": False,
            },
        },
        ["pdf"],
    )


@pytest.mark.parametrize(
    "parser_overrides",
    [
        {"mineru_endpoint": "https://attacker.example"},
        {"future_option": "true"},
        {"pdf_force_scanned": True},
    ],
)
def test_parser_override_whitelist_and_string_values_are_enforced(parser_overrides):
    with pytest.raises(ProcessConfigBadRequest, match="parser option|parser_engine_overrides"):
        validate_process_overrides(
            _kb(), {"parser_engine_overrides": parser_overrides}, ["pdf"]
        )


def test_safe_parser_overrides_are_accepted():
    validate_process_overrides(
        _kb(),
        {
            "parser_engine_overrides": {
                "pdf_force_scanned": "true",
                "xlsx_percent_as_text": "false",
            }
        },
        ["pdf"],
    )


def test_apply_none_overrides_skips_import_gate_and_preserves_metadata():
    knowledge = {"id": "knowledge-1", "metadata": {"labels": ["a"]}}
    effective = apply_knowledge_process_overrides(
        _kb(vlm_config={}), knowledge, None, ["png"]
    )
    assert not effective.enable_multimodel
    assert knowledge["metadata"] == {"labels": ["a"]}


def test_apply_persists_valid_override_and_preserves_other_metadata():
    knowledge = {
        "id": "knowledge-1",
        "metadata": json.dumps({"labels": ["a"], "unrelated": {"keep": True}}),
    }
    overrides = {
        "summary_enabled": False,
        "parser_engine_rules": [],
        "parser_engine_overrides": {"pdf_force_scanned": "true"},
        "chunking_config": {"chunk_size": 900, "token_limit": 0},
    }
    effective = apply_knowledge_process_overrides(
        _kb(), knowledge, overrides, ["pdf"]
    )

    assert effective.summary_enabled is False
    assert effective.chunking_config.chunk_size == 900
    assert effective.chunking_config.token_limit == 0
    assert knowledge["metadata"]["labels"] == ["a"]
    assert knowledge["metadata"]["unrelated"] == {"keep": True}
    assert knowledge["metadata"]["process_overrides"]["parser_engine_rules"] == []
    restored = process_overrides_from_metadata(knowledge["metadata"])
    assert resolve_process_config(_kb(), restored).chunking_config.token_limit == 0


def test_apply_round_trips_every_override_family_through_metadata_codec():
    knowledge = {"metadata": {"owner_note": "retain"}}
    overrides = {
        "summary_enabled": False,
        "parser_engine_rules": [
            {
                "file_types": [".PDF"],
                "engine": "builtin",
                "xlsx_first_row_as_header": True,
            }
        ],
        "parser_engine_overrides": {"pdf_force_scanned": "true"},
        "chunking_config": {
            "chunk_size": 1200,
            "separators": ["\n\n"],
            "enable_parent_child": True,
            "parent_chunk_size": 2400,
            "child_chunk_size": 600,
            "strategy": "recursive",
            "token_limit": 0,
            "languages": ["vi"],
            "table_metadata_instructions": "retain columns",
        },
        "enable_multimodel": True,
        "vlm_config": {
            "enabled": True,
            "model_id": "vision-custom",
            "description_language": "Vietnamese",
            "custom_instructions": "read diagrams",
        },
        "asr_config": {"enabled": True, "model_id": "speech-custom", "language": "vi"},
        "question_generation_config": {
            "enabled": True,
            "model_id": "chat-custom",
            "question_count": 4,
            "custom_instructions": "ask practical questions",
        },
        "graph_enabled": True,
        "image_attrs_enabled": True,
        "image_pipeline": "smartocr",
        "image_pipeline_params": {"smartocr.ocr_on_unobserved": False},
        "image_vector_enabled": True,
        "image_actions": {
            "ocr": {"on": [{"prop": "contain.text", "is": "block"}]}
        },
        "extract_config": {
            "enabled": True,
            "text": "extract relations",
            "tags": ["Person"],
            "nodes": [{"name": "Person", "chunks": ["c-1"], "id": "drop-me"}],
            "relations": [{"node1": "Person", "node2": "Team", "type": "joins"}],
            "custom_instructions": "use exact names",
        },
    }
    effective = apply_knowledge_process_overrides(
        _kb(), knowledge, overrides, ["pdf"]
    )
    restored = process_overrides_from_metadata(knowledge["metadata"])

    assert knowledge["metadata"]["owner_note"] == "retain"
    assert resolve_process_config(_kb(), restored) == effective
    assert "id" not in knowledge["metadata"]["process_overrides"]["extract_config"]["nodes"][0]


def test_failed_apply_does_not_mutate_metadata():
    knowledge = {"metadata": {"keep": True, "process_overrides": {"summary_enabled": True}}}
    before = json.dumps(knowledge["metadata"], sort_keys=True)
    with pytest.raises(ImportPrerequisiteError):
        apply_knowledge_process_overrides(
            _kb(vlm_config={}), knowledge, {"vlm_config": {"enabled": False}}, ["png"]
        )
    assert json.dumps(knowledge["metadata"], sort_keys=True) == before


def test_legacy_multimodal_argument_only_fills_an_unset_override():
    inherited = apply_knowledge_process_overrides(
        _kb(vlm_config={}), None, {}, ["pdf"], enable_multimodel=True
    )
    explicit = apply_knowledge_process_overrides(
        _kb(),
        None,
        {"enable_multimodel": False},
        ["pdf"],
        enable_multimodel=True,
    )
    assert inherited.enable_multimodel
    assert not explicit.enable_multimodel


@pytest.mark.parametrize(
    ("file_type", "expected_message"),
    [
        ("", "无法确定文件类型"),
        ("unknown", "无法确定文件类型"),
        ("mp4", "暂不支持上传视频文件"),
        ("exe", "不支持的文件类型: exe"),
        ("svg", "不支持的文件类型: svg"),
    ],
)
def test_file_import_rejects_unknown_video_and_unsupported_extensions(
    file_type, expected_message
):
    with pytest.raises(ProcessConfigBadRequest, match=expected_message):
        resolve_file_import_process_config(_kb(), file_type, None)


def test_file_import_normalizes_extension_and_accepts_spreadsheets_without_models():
    effective = resolve_file_import_process_config(
        _kb(vlm_config={}, asr_config={}), " .XLSX ", None
    )
    assert effective.chunking_config.chunk_size == 512


@pytest.mark.parametrize(
    ("file_type", "kb_fields", "expected_message"),
    [
        (".PNG", {"vlm_config": {}}, "上传图片文件需要设置VLM模型"),
        ("MP3", {"asr_config": {}}, "上传音频文件需要设置ASR语音识别模型"),
    ],
)
def test_file_import_without_overrides_checks_kb_model_prerequisite(
    file_type, kb_fields, expected_message
):
    with pytest.raises(ImportPrerequisiteError, match=expected_message):
        resolve_file_import_process_config(_kb(**kb_fields), file_type, None)


def test_file_import_with_overrides_checks_effective_model_prerequisite():
    with pytest.raises(ImportPrerequisiteError):
        resolve_file_import_process_config(
            _kb(vlm_config={}), "png", {"vlm_config": {"enabled": True}}
        )
    resolve_file_import_process_config(
        _kb(vlm_config={}), "png", {"vlm_config": {"enabled": True, "model_id": "vision"}}
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(" XLSX ", "xlsx"), (".PDF", "pdf"), ("..pdf", ".pdf")],
)
def test_import_extension_normalization_matches_go(raw, expected):
    assert normalize_import_extension(raw) == expected
