import pytest

from rag_agentic.models.parser_engine import (
    ChunkingConfig,
    ParserEngineConfig,
    ParserEngineInfo,
    ParserEngineRule,
    apply_parser_rule_overrides,
    default_parser_engine,
    merge_parser_engine_overrides,
    merge_parser_engine_catalog,
    local_parser_engine_catalog,
    normalize_parser_file_type,
    resolve_chat_parser_engine,
    resolve_mineru_parse_method,
    resolve_parser_engine,
    parser_engine_config_from_mapping,
    merge_parser_engine_config_for_update,
    validate_parser_engine_override_urls,
    validate_upload_parser_options,
)


def test_parser_engine_defaults_and_file_type_normalization():
    assert normalize_parser_file_type(" .PDF ") == "pdf"
    assert default_parser_engine(".PPTX") == "markitdown"
    assert default_parser_engine("dps") == "markitdown"
    assert default_parser_engine("pdf") == ""


def test_parser_engine_catalog_prefers_nonempty_remote_metadata_but_local_status():
    local = [
        ParserEngineInfo("builtin", "Local description", ("pdf",), False, "offline"),
        ParserEngineInfo("simple", "Simple", ("csv",), True),
    ]
    remote = [
        {
            "Name": "builtin",
            "Description": "Remote description",
            "FileTypes": ["pdf", "docx"],
            "Available": True,
            "UnavailableReason": "",
        },
        {
            "Name": "remote-only",
            "Description": "Remote engine",
            "FileTypes": ["xlsx"],
            "Available": True,
            "UnavailableReason": "",
        },
    ]

    result = merge_parser_engine_catalog(local, remote)

    assert result == [
        ParserEngineInfo(
            "builtin", "Remote description", ("pdf", "docx"), False, "offline"
        ),
        local[1],
        ParserEngineInfo("remote-only", "Remote engine", ("xlsx",), True, ""),
    ]


def test_parser_engine_catalog_falls_back_to_local_metadata_and_keeps_remote_order():
    local = [ParserEngineInfo("a", "Local A", ("txt",), True)]
    remote = [
        ParserEngineInfo("a", "", (), False, "remote offline"),
        ParserEngineInfo("z", "Z", ("z",), True),
        ParserEngineInfo("z", "Duplicate Z", ("zz",), False),
        {"Name": "b", "Description": "B", "FileTypes": [], "Available": False},
    ]

    result = merge_parser_engine_catalog(local, remote)

    assert result == [
        local[0],
        ParserEngineInfo("z", "Z", ("z",), True),
        ParserEngineInfo("z", "Duplicate Z", ("zz",), False),
        ParserEngineInfo("b", "B", (), False),
    ]


def test_local_parser_engine_catalog_matches_registered_engine_order_and_formats():
    engines = local_parser_engine_catalog(False)

    assert [engine.name for engine in engines] == [
        "builtin", "simple", "anydoc", "weknoracloud", "mineru",
        "mineru_cloud", "paddleocr_vl", "paddleocr_vl_cloud",
    ]
    assert engines[0].available is False
    assert engines[1].available is True
    assert engines[2].file_types == (
        "csv", "doc", "docm", "docx", "dps", "epub", "et", "odp", "ods",
        "pdf", "ppt", "pptm", "pptx", "rtf", "wps", "xls", "xlsm", "xlsx",
    )
    assert engines[2].available is False
    assert engines[3].unavailable_reason.startswith("WeKnora Cloud credentials not configured")
    assert engines[4].unavailable_reason == "MinerU service not configured"
    assert engines[5].unavailable_reason == "MinerU API Key not configured"
    assert engines[6].unavailable_reason == "PaddleOCR-VL service not configured"
    assert engines[7].unavailable_reason == "PaddleOCR-VL Cloud Token not configured"


def test_local_parser_engine_catalog_uses_config_and_injected_network_probe():
    received = []

    def mineru_probe(overrides):
        received.append(overrides["mineru_endpoint"])
        return False, "MinerU API Key invalid"

    engines = local_parser_engine_catalog(
        True,
        {
            "weknoracloud_app_id": "app-1",
            "mineru_endpoint": "https://mineru.example",
            "mineru_api_key": "key-1",
            "paddleocr_vl_cloud_token": "token-1",
        },
        anydoc_available=True,
        availability_probes={"mineru": mineru_probe},
    )
    by_name = {engine.name: engine for engine in engines}

    assert by_name["builtin"].available is True
    assert by_name["weknoracloud"].available is True
    assert by_name["anydoc"].available is True
    assert by_name["mineru"].available is False
    assert by_name["mineru"].unavailable_reason == "MinerU API Key invalid"
    assert by_name["mineru_cloud"].unavailable_reason == (
        "mineru_cloud availability probe is not configured in Python"
    )
    assert by_name["paddleocr_vl_cloud"].available is True
    assert received == ["https://mineru.example"]


def test_local_parser_engine_catalog_uses_default_ssrf_safe_probes(monkeypatch):
    import rag_agentic.models.parser_engine_availability as availability

    received = []

    def probe(overrides):
        received.append(overrides["mineru_api_key"])
        return True, ""

    monkeypatch.setattr(
        availability,
        "default_parser_engine_availability_probes",
        lambda: {"mineru_cloud": probe},
    )
    engines = local_parser_engine_catalog(
        True,
        {"mineru_api_key": "configured"},
    )

    assert next(engine for engine in engines if engine.name == "mineru_cloud").available
    assert received == ["configured"]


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


def test_default_parser_config_preserves_existing_chat_rules_on_update():
    existing = ParserEngineConfig(
        chat_parser_engine_rules=[ParserEngineRule(("pdf",), "mineru")]
    )

    merged = merge_parser_engine_config_for_update(ParserEngineConfig(), existing)

    assert merged.chat_parser_engine_rules == existing.chat_parser_engine_rules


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


def test_xlsx_parser_rule_adds_header_option_only_for_builtin_spreadsheet_engines():
    config = ChunkingConfig(
        parser_engine_rules=[
            ParserEngineRule(
                file_types=("xlsx", "xls", "et"),
                engine=" builtin ",
                xlsx_first_row_as_header=False,
            )
        ]
    )
    for file_type in (".XLSX", "xls", "et"):
        overrides = {"mineru_endpoint": "https://keep.example"}
        apply_parser_rule_overrides(overrides, config, file_type)
        assert overrides == {
            "mineru_endpoint": "https://keep.example",
            "xlsx_first_row_as_header": "false",
        }

    ignored = ChunkingConfig(
        parser_engine_rules=[
            ParserEngineRule(
                file_types=("xlsx",),
                engine="markitdown",
                xlsx_first_row_as_header=True,
            )
        ]
    )
    overrides = {}
    apply_parser_rule_overrides(overrides, ignored, "xlsx")
    assert overrides == {}


def test_upload_parser_options_are_allowlisted_and_merged_without_mutating_inputs():
    tenant = {"mineru_endpoint": "https://tenant.example", "pdf_force_scanned": "false"}
    upload = {"pdf_force_scanned": "true", "xlsx_percent_as_text": "true"}
    merged = merge_parser_engine_overrides(tenant, upload)

    assert merged == {
        "mineru_endpoint": "https://tenant.example",
        "pdf_force_scanned": "true",
        "xlsx_percent_as_text": "true",
    }
    assert tenant["pdf_force_scanned"] == "false"
    assert merge_parser_engine_overrides(None, None) == {}

    for key in (
        "mineru_endpoint",
        "mineru_vlm_server_url",
        "paddleocr_vl_cloud_base_url",
        "paddleocr_vl_cloud_token",
        "odl_hybrid_url",
        "future_endpoint",
    ):
        with pytest.raises(ValueError, match="Configure connections and credentials"):
            validate_upload_parser_options({key: "https://untrusted.example"})

    with pytest.raises(ValueError, match="string map"):
        validate_upload_parser_options({"pdf_force_scanned": True})
    with pytest.raises(ValueError, match="string map"):
        merge_parser_engine_overrides({"mineru_endpoint": None}, None)


def test_parser_endpoint_overrides_use_shared_ssrf_policy(monkeypatch):
    import rag_agentic.models.parser_engine as parser_engine

    seen = []

    def validate(url):
        seen.append(url)
        if "private" in url:
            raise ValueError("host is private")

    monkeypatch.setattr(parser_engine, "validate_url_for_ssrf", validate)
    with pytest.raises(ValueError, match="mineru_endpoint failed SSRF validation"):
        validate_parser_engine_override_urls(
            {
                "mineru_endpoint": "  http://private.example ",
                "odl_hybrid_url": "https://public.example",
            }
        )
    assert seen == ["http://private.example"]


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


def test_parser_engine_json_mapping_and_update_preserve_contract():
    existing = ParserEngineConfig(
        mineru_api_key="secret",
        mineru_server_api_key="server-secret",
        paddleocr_vl_cloud_token="cloud-secret",
        chat_parser_engine_rules=[ParserEngineRule(("pdf",), "mineru")],
    )
    incoming = parser_engine_config_from_mapping(
        {
            "mineru_api_key": "***",
            "mineru_server_api_key": "***",
            "paddleocr_vl_cloud_token": "***",
            "ignored_future_field": "ignored",
        }
    )
    merged = merge_parser_engine_config_for_update(incoming, existing)
    assert merged.mineru_api_key == "secret"
    assert merged.mineru_server_api_key == "server-secret"
    assert merged.paddleocr_vl_cloud_token == "cloud-secret"
    assert merged.chat_parser_engine_rules == existing.chat_parser_engine_rules

    clear_rules = parser_engine_config_from_mapping({"chat_parser_engine_rules": []})
    assert merge_parser_engine_config_for_update(clear_rules, existing).chat_parser_engine_rules == []


@pytest.mark.parametrize(
    "body",
    [
        {"mineru_enable_formula": "yes"},
        {"chat_parser_engine_rules": {}},
        {"chat_parser_engine_rules": [{"file_types": [1]}]},
    ],
)
def test_parser_engine_json_mapping_rejects_type_mismatches(body):
    with pytest.raises(ValueError):
        parser_engine_config_from_mapping(body)
