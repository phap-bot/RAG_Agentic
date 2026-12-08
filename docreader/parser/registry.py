import logging
from typing import Callable, Dict, List, Optional, Tuple, Type

from docreader.parser.base_parser import BaseParser
from docreader.parser.audio_parser import AUDIO_FORMATS, AudioParser
from docreader.parser.csv_parser import CSVParser
from docreader.parser.doc_parser import DocParser
from docreader.parser.docx2_parser import Docx2Parser
from docreader.parser.epub_parser import EPUBParser
from docreader.parser.excel_parser import ExcelParser
from docreader.parser.html_parser import HTMLParser
from docreader.parser.image_parser import ImageParser
from docreader.parser.json_parser import JSONParser
from docreader.parser.markdown_parser import MarkdownParser
from docreader.parser.markitdown_parser import MarkitdownParser
from docreader.parser.mhtml_parser import MHTMLParser
from docreader.parser.mineru_cloud_reader import ping_mineru_cloud
from docreader.parser.mineru_parser import MinerUCloudParser, MinerUParser
from docreader.parser.mineru_reader import ping_mineru
from docreader.parser.paddleocr_vl_parser import (
    PaddleOCRVLCloudParser,
    PaddleOCRVLParser,
)
from docreader.parser.paddleocr_vl_cloud_reader import ping_paddleocr_vl_cloud
from docreader.parser.paddleocr_vl_reader import ping_paddleocr_vl
from docreader.parser.opendataloader_parser import (
    OpenDataLoaderParser,
    opendataloader_available,
)
from docreader.parser.pdf_parser import PDFParser
from docreader.parser.text_parser import TEXT_FORMATS, TextParser
from docreader.parser.weknoracloud_parser import WeKnoraCloudParser
from docreader.parser.xmind_parser import XMindParser

logger = logging.getLogger(__name__)

BUILTIN_ENGINE = "builtin"
SIMPLE_ENGINE = "simple"
MINERU_ENGINE = "mineru"
MINERU_CLOUD_ENGINE = "mineru_cloud"
WEKNORA_CLOUD_ENGINE = "weknoracloud"
PADDLEOCR_VL_ENGINE = "paddleocr_vl"
PADDLEOCR_VL_CLOUD_ENGINE = "paddleocr_vl_cloud"

_MINERU_FILE_TYPES = {
    extension: MinerUParser
    for extension in ("pdf", "jpg", "jpeg", "png", "bmp", "tiff", "doc", "docx", "ppt", "pptx")
}
_MINERU_CLOUD_FILE_TYPES = {
    extension: MinerUCloudParser
    for extension in _MINERU_FILE_TYPES
}
_WEKNORA_CLOUD_FILE_TYPES = {
    extension: WeKnoraCloudParser
    for extension in (
        "docx",
        "doc",
        "pdf",
        "md",
        "markdown",
        "xlsx",
        "xls",
        "pptx",
        "ppt",
    )
}
_PADDLEOCR_VL_FILE_TYPES = {
    extension: PaddleOCRVLParser
    for extension in ("pdf", "jpg", "jpeg", "png", "bmp", "tiff")
}
_PADDLEOCR_VL_CLOUD_FILE_TYPES = {
    extension: PaddleOCRVLCloudParser
    for extension in ("pdf", "jpg", "jpeg", "png", "bmp", "tiff")
}

# File types that builtin does not implement natively. When the requested
# engine (including empty / builtin) cannot parse them, route to this engine
# instead of raising ValueError — PPT/PPTX/CSV remain available through
# MarkItDown when a registry has no native parser for the type.
_DEFAULT_ENGINE_BY_TYPE = {
    "ppt": "markitdown",
    "pptx": "markitdown",
    "dps": "markitdown",
    "csv": "markitdown",
}


class ParserEngineRegistry:
    """Registry for parser engines.

    Each engine maps file extensions to parser classes.
    When a requested engine doesn't support a file type, the registry
    tries a type-level default engine, then builtin. The native ``simple``
    engine rejects unsupported types instead of silently switching engines.
    """

    def __init__(self):
        self._engines: Dict[str, Dict[str, Type[BaseParser]]] = {}
        self._descriptions: Dict[str, str] = {}
        self._check_available: Dict[str, Callable[..., Tuple[bool, str]]] = {}
        self._unavailable_hint: Dict[str, str] = {}

    def register(
        self,
        name: str,
        file_types: Dict[str, Type[BaseParser]],
        description: str = "",
        check_available: Callable[..., Tuple[bool, str]] | None = None,
        unavailable_hint: str = "",
    ):
        self._engines[name] = file_types
        self._descriptions[name] = description
        if check_available is not None:
            self._check_available[name] = check_available
            self._unavailable_hint[name] = unavailable_hint
        logger.info(
            "Registered parser engine '%s' with file types: %s",
            name,
            ", ".join(file_types.keys()),
        )

    def get_parser_class(self, engine: str, file_type: str) -> Type[BaseParser]:
        """Resolve parser class for the given engine and file type.

        Fallback order when the requested engine is empty or does not
        support the type: builtin, then a type-level default (e.g. ppt →
        markitdown). Raises an actionable error listing engines that do
        support the type.
        """
        ft = file_type.lower().lstrip(".")

        if engine and engine in self._engines:
            cls = self._engines[engine].get(ft)
            if cls:
                logger.info("Using engine '%s' for file type '%s'", engine, ft)
                return cls
            if engine == SIMPLE_ENGINE:
                raise ValueError(
                    f"Unsupported file type {file_type!r} for engine {engine!r}"
                )
            logger.info(
                "Engine '%s' does not support '%s', falling back",
                engine,
                ft,
            )

        builtin = self._engines.get(BUILTIN_ENGINE, {})
        cls = builtin.get(ft)
        if cls:
            return cls

        default_engine = _DEFAULT_ENGINE_BY_TYPE.get(ft)
        if default_engine:
            cls = self._engines.get(default_engine, {}).get(ft)
            if cls:
                logger.info(
                    "Using default engine '%s' for file type '%s'",
                    default_engine,
                    ft,
                )
                return cls

        supported = sorted(
            name for name, parsers in self._engines.items() if ft in parsers
        )
        engine_label = engine or BUILTIN_ENGINE
        if supported:
            raise ValueError(
                f"Unsupported file type {file_type!r} for engine {engine_label!r}. "
                f"Configure one of: {', '.join(supported)}"
            )
        raise ValueError(f"Unsupported file type: {file_type}")

    def list_engines(self, overrides: Optional[Dict[str, str]] = None) -> List[Dict]:
        """Return metadata for all registered engines, including availability.

        Args:
            overrides: tenant-level config overrides (e.g. mineru_endpoint, mineru_api_key)
                       forwarded to each engine's check_available function.
        """
        result = []
        for name, parsers in self._engines.items():
            available = True
            unavailable_reason = ""
            check = self._check_available.get(name)
            if check is not None:
                try:
                    available, unavailable_reason = check(overrides)
                except Exception as e:
                    available = False
                    unavailable_reason = str(e) or self._unavailable_hint.get(name, "")
            if not available and not unavailable_reason:
                unavailable_reason = self._unavailable_hint.get(name, "不可用")
            result.append(
                {
                    "name": name,
                    "description": self._descriptions.get(name, ""),
                    "file_types": sorted(parsers.keys()),
                    "available": available,
                    "unavailable_reason": unavailable_reason,
                }
            )
        return result

    def get_engine_names(self) -> List[str]:
        return list(self._engines.keys())


def _build_default_registry() -> ParserEngineRegistry:
    """Create and populate the default registry with all known engines."""
    reg = ParserEngineRegistry()

    _image_types = {
        ext: ImageParser for ext in ("jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp")
    }
    _audio_types = {ext: AudioParser for ext in AUDIO_FORMATS}
    _text_types = {ext: TextParser for ext in TEXT_FORMATS}
    _simple_types = {
        "md": MarkdownParser,
        "markdown": MarkdownParser,
        "csv": CSVParser,
        "json": JSONParser,
        **_image_types,
        **_audio_types,
        **_text_types,
    }

    reg.register(
        BUILTIN_ENGINE,
        {
            "docx": Docx2Parser,
            "doc": DocParser,
            "wps": DocParser,
            "pdf": PDFParser,
            "md": MarkdownParser,
            "markdown": MarkdownParser,
            "csv": CSVParser,
            "xlsx": ExcelParser,
            "xls": ExcelParser,
            "et": ExcelParser,
            "pptx": MarkitdownParser,
            "ppt": MarkitdownParser,
            "dps": MarkitdownParser,
            "epub": EPUBParser,
            "html": HTMLParser,
            "htm": HTMLParser,
            "mhtml": MHTMLParser,
            "xmind": XMindParser,
            "json": JSONParser,
            **_image_types,
            **_audio_types,
            **_text_types,
        },
        description="内置解析引擎",
    )

    reg.register(
        SIMPLE_ENGINE,
        _simple_types,
        description="Simple format & image parsing (no external service required)",
    )

    reg.register(
        "markitdown",
        {
            "md": MarkitdownParser,
            "markdown": MarkitdownParser,
            "pdf": MarkitdownParser,
            "docx": MarkitdownParser,
            "doc": MarkitdownParser,
            "wps": MarkitdownParser,
            "pptx": MarkitdownParser,
            "ppt": MarkitdownParser,
            "dps": MarkitdownParser,
            "xlsx": MarkitdownParser,
            "xls": MarkitdownParser,
            "et": MarkitdownParser,
            "csv": MarkitdownParser,
        },
        description="MarkItDown 解析引擎（微软 MarkItDown 库）",
    )

    reg.register(
        "opendataloader",
        {"pdf": OpenDataLoaderParser},
        description="OpenDataLoader PDF（版面分析，需 Java 11+）",
        check_available=lambda overrides: opendataloader_available(
            overrides, quick=True
        ),
        unavailable_hint="请安装 opendataloader-pdf 与 Java 11+",
    )

    def mineru_available(overrides: Optional[Dict[str, str]]) -> Tuple[bool, str]:
        values = overrides or {}
        endpoint = str(values.get("mineru_endpoint", "")).strip()
        if not endpoint:
            return False, "MinerU service not configured"
        return ping_mineru(endpoint, str(values.get("mineru_server_api_key", "")))

    def mineru_cloud_available(
        overrides: Optional[Dict[str, str]],
    ) -> Tuple[bool, str]:
        values = overrides or {}
        api_key = str(values.get("mineru_api_key", "")).strip()
        if not api_key:
            return False, "MinerU API Key not configured"
        return ping_mineru_cloud(api_key)

    def weknora_cloud_available(
        overrides: Optional[Dict[str, str]],
    ) -> Tuple[bool, str]:
        values = overrides or {}
        app_id = str(values.get("weknoracloud_app_id", "")).strip()
        api_key = str(
            values.get("weknoracloud_api_key")
            or values.get("weknoracloud_app_secret", "")
        ).strip()
        if not app_id or not api_key:
            return False, "WeKnoraCloud credentials not configured"
        return True, ""

    def paddleocr_vl_available(
        overrides: Optional[Dict[str, str]],
    ) -> Tuple[bool, str]:
        endpoint = str((overrides or {}).get("paddleocr_vl_endpoint", "")).strip()
        if not endpoint:
            return False, "PaddleOCR-VL service not configured"
        return ping_paddleocr_vl(endpoint)

    def paddleocr_vl_cloud_available(
        overrides: Optional[Dict[str, str]],
    ) -> Tuple[bool, str]:
        token = str((overrides or {}).get("paddleocr_vl_cloud_token", "")).strip()
        return ping_paddleocr_vl_cloud(token)

    reg.register(
        MINERU_ENGINE,
        _MINERU_FILE_TYPES,
        description="MinerU self-hosted service",
        check_available=mineru_available,
    )
    reg.register(
        MINERU_CLOUD_ENGINE,
        _MINERU_CLOUD_FILE_TYPES,
        description="MinerU Cloud API",
        check_available=mineru_cloud_available,
    )
    reg.register(
        WEKNORA_CLOUD_ENGINE,
        _WEKNORA_CLOUD_FILE_TYPES,
        description="WeKnoraCloud signed docreader",
        check_available=weknora_cloud_available,
    )
    reg.register(
        PADDLEOCR_VL_ENGINE,
        _PADDLEOCR_VL_FILE_TYPES,
        description="PaddleOCR-VL self-hosted service",
        check_available=paddleocr_vl_available,
    )
    reg.register(
        PADDLEOCR_VL_CLOUD_ENGINE,
        _PADDLEOCR_VL_CLOUD_FILE_TYPES,
        description="PaddleOCR-VL Cloud API",
        check_available=paddleocr_vl_cloud_available,
    )

    return reg


registry = _build_default_registry()
