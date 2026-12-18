"""Parser-engine rules and tenant overrides shared by Python BE entry points.

Ports the corresponding parser configuration helpers from Tencent/WeKnora's
``internal/types``. Attribution and license terms remain in the repository
LICENSE.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_agentic.models.security import validate_url_for_ssrf

MINERU_PARSE_METHOD_AUTO = "auto"
MINERU_PARSE_METHOD_OCR = "ocr"
MINERU_PARSE_METHOD_TEXT = "txt"
XLSX_FIRST_ROW_AS_HEADER_OVERRIDE = "xlsx_first_row_as_header"

UPLOAD_PARSER_OPTION_KEYS = frozenset(
    {
        "pdf_force_scanned",
        XLSX_FIRST_ROW_AS_HEADER_OVERRIDE,
        "xlsx_percent_as_text",
        "mineru_enable_formula",
        "mineru_enable_table",
        "mineru_enable_ocr",
        "mineru_parse_method",
        "mineru_language",
        "mineru_cloud_enable_formula",
        "mineru_cloud_enable_table",
        "mineru_cloud_enable_ocr",
        "mineru_cloud_language",
        "odl_markdown_with_html",
        "paddleocr_vl_use_seal_recognition",
        "paddleocr_vl_use_chart_recognition",
        "paddleocr_vl_cloud_use_seal_recognition",
        "paddleocr_vl_cloud_use_chart_recognition",
    }
)

PARSER_OUTBOUND_URL_KEYS = (
    "mineru_endpoint",
    "mineru_vlm_server_url",
    "odl_hybrid_url",
    "paddleocr_vl_endpoint",
    "paddleocr_vl_cloud_base_url",
)

_DEFAULT_ENGINE_BY_FILE_TYPE = {
    "ppt": "markitdown",
    "pptx": "markitdown",
    "dps": "markitdown",
}


def normalize_parser_file_type(file_type: str) -> str:
    """Normalize a filename suffix in the same way as the Go config layer."""
    return file_type.strip().lower().removeprefix(".")


def default_parser_engine(file_type: str) -> str:
    """Return a type-level parser default, or empty for builtin routing."""
    return _DEFAULT_ENGINE_BY_FILE_TYPE.get(normalize_parser_file_type(file_type), "")


def resolve_mineru_parse_method(method: str, legacy_ocr_enabled: bool | None) -> str:
    """Normalize MinerU's method and map old OCR toggles to safe behavior."""
    normalized = method.strip().lower()
    if normalized in {
        MINERU_PARSE_METHOD_AUTO,
        MINERU_PARSE_METHOD_OCR,
        MINERU_PARSE_METHOD_TEXT,
    }:
        return normalized
    if legacy_ocr_enabled is False:
        return MINERU_PARSE_METHOD_TEXT
    return MINERU_PARSE_METHOD_AUTO


@dataclass(frozen=True)
class ParserEngineRule:
    file_types: tuple[str, ...] = ()
    engine: str = ""
    xlsx_first_row_as_header: bool | None = None


@dataclass(frozen=True, slots=True)
class ParserEngineInfo:
    """Parser metadata returned by the Go engine catalog contract."""

    name: str
    description: str
    file_types: tuple[str, ...]
    available: bool
    unavailable_reason: str = ""


def local_parser_engine_catalog(
    docreader_connected: bool,
    overrides: Mapping[str, str] | None = None,
    *,
    anydoc_available: bool = False,
    anydoc_unavailable_reason: str = (
        "anydoc engine not built into this binary "
        "(rebuild with `make build-anydoc` / `-tags anydoc`; "
        "Docker images need `--build-arg WITH_ANYDOC=1`)"
    ),
    availability_probes: Mapping[
        str, Callable[[Mapping[str, str]], tuple[bool, str]]
    ] | None = None,
) -> list[ParserEngineInfo]:
    """Describe engines registered locally by Go ``docparser.engines``.

    Network-dependent checks are injected because their SSRF-safe probes are
    separate engine responsibilities. A configured network engine with no
    probe is reported unavailable with an explicit reason, never optimistic.
    """
    settings = overrides or {}
    if availability_probes is None:
        from rag_agentic.models.parser_engine_availability import (
            default_parser_engine_availability_probes,
        )

        probes = default_parser_engine_availability_probes()
    else:
        probes = availability_probes
    definitions = (
        ("builtin", "DocReader built-in parser engine", (
            "docx", "doc", "wps", "pdf", "md", "markdown", "xlsx", "xls", "et",
            "pptx", "ppt", "dps", "epub", "html", "htm", "mhtml", "xmind",
            "jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp",
            "mp3", "wav", "m4a", "flac", "ogg",
        )),
        ("simple", "Simple format & image parsing (no external service required)", (
            "md", "markdown", "txt", "csv", "json", "jpg", "jpeg", "png", "gif",
            "bmp", "tiff", "webp", "mp3", "wav", "m4a", "flac", "ogg",
        )),
        ("anydoc", "anydoc in-process office document converter (no external service required)", (
            "csv", "doc", "docm", "docx", "dps", "epub", "et", "odp", "ods", "pdf",
            "ppt", "pptm", "pptx", "rtf", "wps", "xls", "xlsm", "xlsx",
        )),
        ("weknoracloud", "WeKnoraCloud document reader", (
            "docx", "doc", "pdf", "md", "markdown", "xlsx", "xls", "pptx", "ppt",
        )),
        ("mineru", "MinerU self-hosted service", (
            "pdf", "jpg", "jpeg", "png", "bmp", "tiff", "doc", "docx", "ppt", "pptx", "xlsx",
        )),
        ("mineru_cloud", "MinerU Cloud API", (
            "pdf", "jpg", "jpeg", "png", "bmp", "tiff", "doc", "docx", "ppt", "pptx",
        )),
        ("paddleocr_vl", "PaddleOCR-VL self-hosted service", (
            "pdf", "jpg", "jpeg", "png", "bmp", "tiff",
        )),
        ("paddleocr_vl_cloud", "PaddleOCR-VL Cloud API", (
            "pdf", "jpg", "jpeg", "png", "bmp", "tiff",
        )),
    )

    engines: list[ParserEngineInfo] = []
    for name, description, file_types in definitions:
        available, reason = _local_engine_availability(
            name,
            docreader_connected,
            settings,
            anydoc_available,
            anydoc_unavailable_reason,
            probes,
        )
        engines.append(
            ParserEngineInfo(name, description, file_types, available, reason)
        )
    return engines


def _local_engine_availability(
    name: str,
    docreader_connected: bool,
    overrides: Mapping[str, str],
    anydoc_available: bool,
    anydoc_unavailable_reason: str,
    probes: Mapping[str, Callable[[Mapping[str, str]], tuple[bool, str]]],
) -> tuple[bool, str]:
    if name == "builtin":
        return (True, "") if docreader_connected else (False, "DocReader service not connected")
    if name == "simple":
        return True, ""
    if name == "anydoc":
        return (True, "") if anydoc_available else (False, anydoc_unavailable_reason)
    if name == "weknoracloud":
        if overrides.get("weknoracloud_app_id", ""):
            return True, ""
        return False, (
            "WeKnora Cloud credentials not configured. "
            "Go to Settings → WeKnora Cloud to set up."
        )

    config_keys = {
        "mineru": ("mineru_endpoint", "MinerU service not configured"),
        "mineru_cloud": ("mineru_api_key", "MinerU API Key not configured"),
        "paddleocr_vl": ("paddleocr_vl_endpoint", "PaddleOCR-VL service not configured"),
        "paddleocr_vl_cloud": (
            "paddleocr_vl_cloud_token", "PaddleOCR-VL Cloud Token not configured"
        ),
    }
    config_key, missing_reason = config_keys[name]
    if not overrides.get(config_key, "").strip():
        return False, missing_reason
    if name == "paddleocr_vl_cloud":
        return True, ""
    probe = probes.get(name)
    if probe is None:
        return False, f"{name} availability probe is not configured in Python"
    return probe(overrides)


def merge_parser_engine_catalog(
    local_engines: Sequence[ParserEngineInfo | Mapping[str, Any]],
    remote_engines: Sequence[ParserEngineInfo | Mapping[str, Any]],
) -> list[ParserEngineInfo]:
    """Merge local engine state with DocReader discovery in Go registry order.

    A matching remote engine may supply a nonempty description and file-type
    list, while local availability remains authoritative. Unknown remote
    engines are appended as-is; duplicate unknown names remain duplicated to
    preserve the Go registry's iteration semantics.
    """
    remote_by_name = {_engine_field(engine, "name"): engine for engine in remote_engines}
    local_names: set[str] = set()
    merged: list[ParserEngineInfo] = []

    for local in local_engines:
        local_info = _engine_info(local)
        local_names.add(local_info.name)
        remote = remote_by_name.get(local_info.name)
        if remote is None:
            merged.append(local_info)
            continue
        remote_info = _engine_info(remote)
        merged.append(
            ParserEngineInfo(
                name=local_info.name,
                description=remote_info.description or local_info.description,
                file_types=remote_info.file_types or local_info.file_types,
                available=local_info.available,
                unavailable_reason=local_info.unavailable_reason,
            )
        )

    merged.extend(_engine_info(engine) for engine in remote_engines
                  if _engine_field(engine, "name") not in local_names)
    return merged


def _engine_field(engine: ParserEngineInfo | Mapping[str, Any], name: str) -> Any:
    if isinstance(engine, Mapping):
        go_name = "".join(part.capitalize() for part in name.split("_"))
        return engine.get(name, engine.get(go_name))
    return getattr(engine, name)


def _engine_info(engine: ParserEngineInfo | Mapping[str, Any]) -> ParserEngineInfo:
    if isinstance(engine, ParserEngineInfo):
        return engine
    file_types = _engine_field(engine, "file_types") or ()
    return ParserEngineInfo(
        name=str(_engine_field(engine, "name") or ""),
        description=str(_engine_field(engine, "description") or ""),
        file_types=tuple(file_types),
        available=bool(_engine_field(engine, "available")),
        unavailable_reason=str(_engine_field(engine, "unavailable_reason") or ""),
    )


def resolve_parser_engine_rule(
    rules: Sequence[ParserEngineRule | Mapping[str, Any]], file_type: str
) -> ParserEngineRule | Mapping[str, Any] | None:
    """Return the first matching rule; rule order is configuration priority."""
    normalized = normalize_parser_file_type(file_type)
    if not normalized:
        return None
    for rule in rules:
        if isinstance(rule, ParserEngineRule):
            candidates = rule.file_types
        elif isinstance(rule, Mapping):
            candidates = rule.get("file_types", ())
        else:
            continue
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
            continue
        for candidate in candidates or ():
            if isinstance(candidate, str) and normalize_parser_file_type(candidate) == normalized:
                return rule
    return None


def resolve_parser_engine(
    rules: Sequence[ParserEngineRule | Mapping[str, Any]], file_type: str
) -> str:
    """Resolve a chunking rule, then its type-level default (without trimming)."""
    rule = resolve_parser_engine_rule(rules, file_type)
    if rule is None:
        return default_parser_engine(file_type)
    engine = rule.engine if isinstance(rule, ParserEngineRule) else rule.get("engine", "")
    return engine if isinstance(engine, str) else ""


def resolve_chat_parser_engine(
    rules: Sequence[ParserEngineRule | Mapping[str, Any]], file_type: str
) -> str:
    """Resolve tenant chat rules, trimming the selected engine like Go does."""
    rule = resolve_parser_engine_rule(rules, file_type)
    if rule is None:
        return default_parser_engine(file_type)
    engine = rule.engine if isinstance(rule, ParserEngineRule) else rule.get("engine", "")
    return engine.strip() if isinstance(engine, str) else ""


def apply_parser_rule_overrides(
    overrides: dict[str, str], config: ChunkingConfig, file_type: str
) -> None:
    """Pass the XLSX header flag only to the builtin spreadsheet parser."""
    normalized = normalize_parser_file_type(file_type)
    if normalized not in {"xlsx", "xls", "et"}:
        return
    rule = config.resolve_parser_engine_rule(normalized)
    if rule is None:
        return
    engine = rule.engine if isinstance(rule, ParserEngineRule) else rule.get("engine", "")
    first_row = (
        rule.xlsx_first_row_as_header
        if isinstance(rule, ParserEngineRule)
        else rule.get("xlsx_first_row_as_header")
    )
    if first_row is None or not isinstance(first_row, bool):
        return
    engine = engine.strip() if isinstance(engine, str) else ""
    if engine not in {"", "builtin"}:
        return
    overrides[XLSX_FIRST_ROW_AS_HEADER_OVERRIDE] = "true" if first_row else "false"


def validate_upload_parser_options(options: Mapping[str, str] | None) -> None:
    """Reject document-level options that can change workspace connections."""
    if options is None:
        return
    if not isinstance(options, Mapping):
        raise ValueError("per-document parser options must be a string map")
    for key, value in options.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("per-document parser options must be a string map")
        if key not in UPLOAD_PARSER_OPTION_KEYS:
            raise ValueError(
                "Unsupported per-document parser option. Configure connections "
                "and credentials in workspace settings."
            )


def merge_parser_engine_overrides(
    tenant_overrides: Mapping[str, str] | None,
    upload_overrides: Mapping[str, str] | None,
) -> dict[str, str]:
    """Copy workspace settings, then apply only the upload-safe overrides."""
    validate_upload_parser_options(upload_overrides)
    if tenant_overrides is not None and (
        not isinstance(tenant_overrides, Mapping)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in tenant_overrides.items()
        )
    ):
        raise ValueError("tenant parser options must be a string map")
    merged = dict(tenant_overrides or {})
    merged.update(upload_overrides or {})
    return merged


def validate_parser_engine_override_urls(overrides: Mapping[str, str] | None) -> None:
    """Validate all parser endpoints that can trigger outbound network calls."""
    if not overrides:
        return
    for key in PARSER_OUTBOUND_URL_KEYS:
        raw_url = overrides.get(key, "").strip()
        if not raw_url:
            continue
        try:
            validate_url_for_ssrf(raw_url)
        except ValueError as error:
            raise ValueError(f"{key} failed SSRF validation: {error}") from error


@dataclass
class ParserEngineConfig:
    """Tenant overrides for parser engines, preserving Go pointer bools as ``None``."""

    chat_parser_engine_rules: list[ParserEngineRule | Mapping[str, Any]] | None = field(
        default_factory=list
    )
    mineru_endpoint: str = ""
    mineru_api_key: str = ""
    mineru_server_api_key: str = ""
    mineru_tier: str = ""
    mineru_model: str = ""
    mineru_effort: str = ""
    mineru_vlm_server_url: str = ""
    mineru_enable_formula: bool | None = None
    mineru_enable_table: bool | None = None
    mineru_parse_method: str = ""
    mineru_enable_ocr: bool | None = None
    mineru_language: str = ""
    mineru_cloud_model: str = ""
    mineru_cloud_enable_formula: bool | None = None
    mineru_cloud_enable_table: bool | None = None
    mineru_cloud_enable_ocr: bool | None = None
    mineru_cloud_language: str = ""
    odl_hybrid: str = ""
    odl_hybrid_url: str = ""
    odl_hybrid_mode: str = ""
    odl_hybrid_fallback: bool | None = None
    odl_markdown_with_html: bool | None = None
    paddleocr_vl_endpoint: str = ""
    paddleocr_vl_use_seal_recognition: bool | None = None
    paddleocr_vl_use_chart_recognition: bool | None = None
    paddleocr_vl_cloud_token: str = ""
    paddleocr_vl_cloud_model: str = ""
    paddleocr_vl_cloud_use_seal_recognition: bool | None = None
    paddleocr_vl_cloud_use_chart_recognition: bool | None = None

    def resolve_chat_parser_engine(self, file_type: str) -> str:
        """Resolve a chat attachment engine, preserving first-match semantics."""
        return resolve_chat_parser_engine(self.chat_parser_engine_rules or (), file_type)

    def to_overrides_map(self) -> dict[str, str] | None:
        """Return non-empty tenant settings as the docreader wire string map."""
        overrides: dict[str, str] = {}
        string_fields = (
            "mineru_endpoint",
            "mineru_api_key",
            "mineru_server_api_key",
            "mineru_tier",
            "mineru_model",
            "mineru_effort",
            "mineru_vlm_server_url",
            "mineru_language",
            "mineru_cloud_model",
            "mineru_cloud_language",
            "odl_hybrid",
            "odl_hybrid_url",
            "odl_hybrid_mode",
            "paddleocr_vl_endpoint",
            "paddleocr_vl_cloud_token",
            "paddleocr_vl_cloud_model",
        )
        for name in string_fields:
            value = getattr(self, name)
            if value:
                overrides[name] = value

        bool_fields = (
            "mineru_enable_formula",
            "mineru_enable_table",
            "mineru_enable_ocr",
            "mineru_cloud_enable_formula",
            "mineru_cloud_enable_table",
            "mineru_cloud_enable_ocr",
            "odl_hybrid_fallback",
            "odl_markdown_with_html",
            "paddleocr_vl_use_seal_recognition",
            "paddleocr_vl_use_chart_recognition",
            "paddleocr_vl_cloud_use_seal_recognition",
            "paddleocr_vl_cloud_use_chart_recognition",
        )
        for name in bool_fields:
            value = getattr(self, name)
            if value is not None:
                overrides[name] = "true" if value else "false"

        if self.mineru_parse_method or self.mineru_enable_ocr is not None:
            overrides["mineru_parse_method"] = resolve_mineru_parse_method(
                self.mineru_parse_method, self.mineru_enable_ocr
            )
        return overrides or None


def parser_engine_config_from_mapping(value: Mapping[str, Any]) -> ParserEngineConfig:
    """Parse the JSON fields accepted by Go ``ParserEngineConfig``.

    Unknown fields are ignored like ``encoding/json``. Type mismatches fail
    the whole request, and an omitted chat-rule field stays ``None`` so update
    merging can distinguish omission from an explicit empty list.
    """
    string_fields = {
        "mineru_endpoint", "mineru_api_key", "mineru_server_api_key", "mineru_tier",
        "mineru_model", "mineru_effort", "mineru_vlm_server_url", "mineru_parse_method",
        "mineru_language", "mineru_cloud_model", "mineru_cloud_language", "odl_hybrid",
        "odl_hybrid_url", "odl_hybrid_mode", "paddleocr_vl_endpoint",
        "paddleocr_vl_cloud_token", "paddleocr_vl_cloud_model",
    }
    bool_fields = {
        "mineru_enable_formula", "mineru_enable_table", "mineru_enable_ocr",
        "mineru_cloud_enable_formula", "mineru_cloud_enable_table",
        "mineru_cloud_enable_ocr", "odl_hybrid_fallback", "odl_markdown_with_html",
        "paddleocr_vl_use_seal_recognition", "paddleocr_vl_use_chart_recognition",
        "paddleocr_vl_cloud_use_seal_recognition", "paddleocr_vl_cloud_use_chart_recognition",
    }
    values: dict[str, Any] = {}
    for name in string_fields:
        item = value.get(name, "")
        if not isinstance(item, str):
            raise ValueError(f"{name} must be a string")
        values[name] = item
    for name in bool_fields:
        item = value.get(name)
        if item is not None and not isinstance(item, bool):
            raise ValueError(f"{name} must be a boolean")
        values[name] = item

    rules = value.get("chat_parser_engine_rules")
    if "chat_parser_engine_rules" not in value:
        values["chat_parser_engine_rules"] = None
    elif rules is None:
        values["chat_parser_engine_rules"] = None
    elif not isinstance(rules, list):
        raise ValueError("chat_parser_engine_rules must be an array")
    else:
        values["chat_parser_engine_rules"] = [
            _parser_engine_rule_from_mapping(rule, index)
            for index, rule in enumerate(rules)
        ]
    return ParserEngineConfig(**values)


def _parser_engine_rule_from_mapping(value: Any, index: int) -> ParserEngineRule:
    if not isinstance(value, Mapping):
        raise ValueError(f"chat_parser_engine_rules[{index}] must be an object")
    file_types = value.get("file_types")
    if file_types is None:
        file_types = ()
    if not isinstance(file_types, (list, tuple)) or any(
        not isinstance(item, str) for item in file_types
    ):
        raise ValueError(f"chat_parser_engine_rules[{index}].file_types must be an array of strings")
    engine = value.get("engine", "")
    if not isinstance(engine, str):
        raise ValueError(f"chat_parser_engine_rules[{index}].engine must be a string")
    first_row = value.get("xlsx_first_row_as_header")
    if first_row is not None and not isinstance(first_row, bool):
        raise ValueError(
            f"chat_parser_engine_rules[{index}].xlsx_first_row_as_header must be a boolean"
        )
    return ParserEngineRule(tuple(file_types), engine, first_row)


def merge_parser_engine_config_for_update(
    incoming: ParserEngineConfig,
    existing: ParserEngineConfig | None,
) -> ParserEngineConfig:
    """Keep Go's redacted-secret and omitted chat-rule update semantics."""
    merged = ParserEngineConfig(**vars(incoming))
    previous = existing or ParserEngineConfig()
    for field_name in (
        "mineru_api_key", "mineru_server_api_key", "paddleocr_vl_cloud_token"
    ):
        if getattr(merged, field_name) == "***":
            setattr(merged, field_name, getattr(previous, field_name))
    if incoming.chat_parser_engine_rules is None and existing is not None:
        rules = existing.chat_parser_engine_rules
        merged.chat_parser_engine_rules = list(rules) if rules is not None else None
    return merged


@dataclass
class ChunkingConfig:
    """Python counterpart of the parser/chunk fields in Go ChunkingConfig."""

    chunk_size: int = 0
    chunk_overlap: int = 0
    separators: list[str] = field(default_factory=list)
    parser_engine_rules: list[ParserEngineRule | Mapping[str, Any]] = field(
        default_factory=list
    )
    enable_parent_child: bool = False
    parent_chunk_size: int = 0
    child_chunk_size: int = 0
    strategy: str = ""
    token_limit: int = 0
    languages: list[str] = field(default_factory=list)
    table_metadata_instructions: str = ""

    def resolve_parser_engine_rule(
        self, file_type: str
    ) -> ParserEngineRule | Mapping[str, Any] | None:
        return resolve_parser_engine_rule(self.parser_engine_rules, file_type)

    def resolve_parser_engine(self, file_type: str) -> str:
        return resolve_parser_engine(self.parser_engine_rules, file_type)


__all__ = [
    "MINERU_PARSE_METHOD_AUTO",
    "MINERU_PARSE_METHOD_OCR",
    "MINERU_PARSE_METHOD_TEXT",
    "PARSER_OUTBOUND_URL_KEYS",
    "ParserEngineInfo",
    "UPLOAD_PARSER_OPTION_KEYS",
    "XLSX_FIRST_ROW_AS_HEADER_OVERRIDE",
    "ChunkingConfig",
    "ParserEngineConfig",
    "ParserEngineRule",
    "default_parser_engine",
    "local_parser_engine_catalog",
    "apply_parser_rule_overrides",
    "merge_parser_engine_config_for_update",
    "merge_parser_engine_overrides",
    "merge_parser_engine_catalog",
    "normalize_parser_file_type",
    "parser_engine_config_from_mapping",
    "resolve_mineru_parse_method",
    "resolve_chat_parser_engine",
    "resolve_parser_engine",
    "resolve_parser_engine_rule",
    "validate_parser_engine_override_urls",
    "validate_upload_parser_options",
]
