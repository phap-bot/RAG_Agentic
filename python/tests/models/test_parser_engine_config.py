from rag_agentic.models.parser_engine import (
    ChunkingConfig,
    ParserEngineConfig,
    ParserEngineRule,
    default_parser_engine,
    normalize_parser_file_type,
    resolve_chat_parser_engine,
    resolve_mineru_parse_method,
    resolve_parser_engine,
)


def test_parser_engine_defaults_and_file_type_normalization():
    assert normalize_parser_file_type(" .PDF ") == "pdf"
    assert default_parser_engine(".PPTX") == "markitdown"
    assert default_parser_engine("dps") == "markitdown"
    assert default_parser_engine("pdf") == ""


def test_parser_engine_rules_use_first_match_and_chat_trims_engine():
    rules = [
        ParserEngineRule(file_types=("pdf", ".docx"), engine=" mineru "),
        {"file_types": ["PDF"], "engine": "second"},
    ]
    assert resolve_chat_parser_engine(rules, "PDF") == "mineru"
    assert resolve_chat_parser_engine(rules, "pptx") == "markitdown"
    assert resolve_chat_parser_engine(
        [None, "invalid", {"file_types": "pdf", "engine": "bad"}], "pdf"
    ) == ""
    # ChunkingConfig.ResolveParserEngine returns the configured value verbatim.
    assert resolve_parser_engine(rules, "pdf") == " mineru "


def test_mineru_legacy_ocr_toggle_maps_to_safe_parse_method():
    assert resolve_mineru_parse_method(" AUTO ", None) == "auto"
    assert resolve_mineru_parse_method("ocr", False) == "ocr"
    assert resolve_mineru_parse_method("unknown", False) == "txt"
    assert resolve_mineru_parse_method("unknown", True) == "auto"
    assert resolve_mineru_parse_method("", None) == "auto"


def test_tenant_config_serializes_only_configured_overrides_and_keeps_false():
    config = ParserEngineConfig(
        mineru_endpoint="http://mineru:8000",
        mineru_enable_table=False,
        mineru_enable_ocr=False,
        odl_hybrid_fallback=False,
        paddleocr_vl_cloud_use_chart_recognition=True,
    )
    assert config.to_overrides_map() == {
        "mineru_endpoint": "http://mineru:8000",
        "mineru_enable_table": "false",
        "mineru_enable_ocr": "false",
        "mineru_parse_method": "txt",
        "odl_hybrid_fallback": "false",
        "paddleocr_vl_cloud_use_chart_recognition": "true",
    }


def test_tenant_config_returns_none_when_no_overrides_are_set():
    assert ParserEngineConfig().to_overrides_map() is None


def test_tenant_chat_rules_fall_back_to_type_default():
    config = ParserEngineConfig(
        chat_parser_engine_rules=[ParserEngineRule(file_types=("pdf",), engine="mineru")]
    )
    assert config.resolve_chat_parser_engine(".pdf") == "mineru"
    assert config.resolve_chat_parser_engine("ppt") == "markitdown"
    assert config.resolve_chat_parser_engine("txt") == ""


def test_chunking_config_resolves_engine_and_xlsx_parser_rule():
    config = ChunkingConfig(
        parser_engine_rules=[
            ParserEngineRule(
                file_types=("xlsx", "et"),
                engine="simple",
                xlsx_first_row_as_header=True,
            ),
            ParserEngineRule(file_types=("pdf",), engine="mineru"),
        ]
    )
    rule = config.resolve_parser_engine_rule(".ET")
    assert rule is not None
    assert rule.xlsx_first_row_as_header is True
    assert config.resolve_parser_engine("xlsx") == "simple"
    assert config.resolve_parser_engine(".pdf") == "mineru"
    assert config.resolve_parser_engine("pptx") == "markitdown"
    assert config.resolve_parser_engine_rule("") is None


def test_tenant_config_maps_each_supported_override_key():
    config = ParserEngineConfig(
        mineru_endpoint="m-endpoint",
        mineru_api_key="m-key",
        mineru_server_api_key="m-server-key",
        mineru_tier="advanced",
        mineru_model="hybrid",
        mineru_effort="high",
        mineru_vlm_server_url="vlm-url",
        mineru_enable_formula=True,
        mineru_enable_table=False,
        mineru_parse_method="ocr",
        mineru_enable_ocr=True,
        mineru_language="zh",
        mineru_cloud_model="vlm",
        mineru_cloud_enable_formula=False,
        mineru_cloud_enable_table=True,
        mineru_cloud_enable_ocr=False,
        mineru_cloud_language="en",
        odl_hybrid="docling-fast",
        odl_hybrid_url="odl-url",
        odl_hybrid_mode="full",
        odl_hybrid_fallback=False,
        odl_markdown_with_html=True,
        paddleocr_vl_endpoint="paddle-url",
        paddleocr_vl_use_seal_recognition=False,
        paddleocr_vl_use_chart_recognition=True,
        paddleocr_vl_cloud_token="paddle-token",
        paddleocr_vl_cloud_model="paddle-model",
        paddleocr_vl_cloud_use_seal_recognition=True,
        paddleocr_vl_cloud_use_chart_recognition=False,
    )
    assert config.to_overrides_map() == {
        "mineru_endpoint": "m-endpoint",
        "mineru_api_key": "m-key",
        "mineru_server_api_key": "m-server-key",
        "mineru_tier": "advanced",
        "mineru_model": "hybrid",
        "mineru_effort": "high",
        "mineru_vlm_server_url": "vlm-url",
        "mineru_enable_formula": "true",
        "mineru_enable_table": "false",
        "mineru_parse_method": "ocr",
        "mineru_enable_ocr": "true",
        "mineru_language": "zh",
        "mineru_cloud_model": "vlm",
        "mineru_cloud_enable_formula": "false",
        "mineru_cloud_enable_table": "true",
        "mineru_cloud_enable_ocr": "false",
        "mineru_cloud_language": "en",
        "odl_hybrid": "docling-fast",
        "odl_hybrid_url": "odl-url",
        "odl_hybrid_mode": "full",
        "odl_hybrid_fallback": "false",
        "odl_markdown_with_html": "true",
        "paddleocr_vl_endpoint": "paddle-url",
        "paddleocr_vl_use_seal_recognition": "false",
        "paddleocr_vl_use_chart_recognition": "true",
        "paddleocr_vl_cloud_token": "paddle-token",
        "paddleocr_vl_cloud_model": "paddle-model",
        "paddleocr_vl_cloud_use_seal_recognition": "true",
        "paddleocr_vl_cloud_use_chart_recognition": "false",
    }
