"""
Parser module for WeKnora document processing system.

This module provides document parsers for various file formats including:
- Microsoft Word documents (.doc, .docx)
- PDF documents
- Markdown files
- Plain text files
- Images with text content
- Web pages

The parsers extract content from documents and can split them into
meaningful chunks for further processing and indexing.
"""

from .doc_parser import DocParser
from .audio_parser import AudioParser
from .csv_parser import CSVParser
from .docx2_parser import Docx2Parser
from .excel_parser import ExcelParser
from .html_parser import HTMLParser
from .html_table_normalizer import normalize_html_tables
from .image_parser import ImageParser
from .json_parser import JSONParser
from .markdown_parser import MarkdownParser
from .mineru_result import (
    normalize_mineru_markdown,
    parse_mineru_file_parse_response,
    process_mineru_images,
)
from .mineru_reader import (
    MinerUReader,
    MinerUReaderError,
    MinerUTimeoutError,
    MinerUV1Client,
    detect_mineru_protocol,
    extract_markdown_zip,
    ping_mineru,
    resolve_mineru_tier,
)
from .mineru_layout import (
    align_mineru_units,
    extract_mineru_content_list_from_response,
    extract_mineru_content_list_from_zip,
    mineru_source_blocks,
)
from .mineru_cloud_reader import (
    DEFAULT_MINERU_CLOUD_BASE_URL,
    DEFAULT_MINERU_CLOUD_TIMEOUT,
    MinerUCloudReader,
    MinerUCloudReaderError,
    ping_mineru_cloud,
)
from .mineru_parser import MinerUCloudParser, MinerUParser
from .weknoracloud_parser import WeKnoraCloudParser
from .paddleocr_vl_parser import PaddleOCRVLCloudParser, PaddleOCRVLParser
from .paddleocr_vl_cloud_reader import (
    DEFAULT_PADDLEOCR_VL_CLOUD_BASE_URL,
    DEFAULT_PADDLEOCR_VL_CLOUD_MODEL,
    DEFAULT_PADDLEOCR_VL_CLOUD_TIMEOUT,
    PaddleOCRVLCloudReader,
    PaddleOCRVLCloudReaderError,
    ping_paddleocr_vl_cloud,
)
from .paddleocr_vl_reader import (
    DEFAULT_PADDLEOCR_VL_TIMEOUT,
    PADDLEOCR_VL_API_TIMEOUT,
    PaddleOCRVLReader,
    PaddleOCRVLReaderError,
    PaddleOCRVLTimeoutError,
    ping_paddleocr_vl,
)
from .paddleocr_vl_layout import paddleocr_vl_source_blocks
from .parser import Parser
from .pdf_parser import PDFParser
from .registry import (
    MINERU_CLOUD_ENGINE,
    MINERU_ENGINE,
    PADDLEOCR_VL_ENGINE,
    PADDLEOCR_VL_CLOUD_ENGINE,
    SIMPLE_ENGINE,
    WEKNORA_CLOUD_ENGINE,
    ParserEngineRegistry,
    registry,
)
from .text_parser import TextParser
from .web_parser import WebParser

# Export public classes and modules
__all__ = [
    "Docx2Parser",
    "AudioParser",
    "TextParser",
    "CSVParser",
    "DocParser",
    "PDFParser",
    "MarkdownParser",
    "ImageParser",
    "JSONParser",
    "WebParser",
    "Parser",
    "ExcelParser",
    "HTMLParser",
    "normalize_html_tables",
    "normalize_mineru_markdown",
    "parse_mineru_file_parse_response",
    "process_mineru_images",
    "MinerUReader",
    "MinerUReaderError",
    "MinerUTimeoutError",
    "MinerUV1Client",
    "detect_mineru_protocol",
    "extract_markdown_zip",
    "ping_mineru",
    "resolve_mineru_tier",
    "align_mineru_units",
    "extract_mineru_content_list_from_response",
    "extract_mineru_content_list_from_zip",
    "mineru_source_blocks",
    "DEFAULT_MINERU_CLOUD_BASE_URL",
    "DEFAULT_MINERU_CLOUD_TIMEOUT",
    "MinerUCloudReader",
    "MinerUCloudReaderError",
    "ping_mineru_cloud",
    "MinerUParser",
    "MinerUCloudParser",
    "WeKnoraCloudParser",
    "PaddleOCRVLParser",
    "PaddleOCRVLCloudParser",
    "PaddleOCRVLCloudReader",
    "PaddleOCRVLCloudReaderError",
    "DEFAULT_PADDLEOCR_VL_CLOUD_BASE_URL",
    "DEFAULT_PADDLEOCR_VL_CLOUD_MODEL",
    "DEFAULT_PADDLEOCR_VL_CLOUD_TIMEOUT",
    "ping_paddleocr_vl_cloud",
    "PaddleOCRVLReader",
    "PaddleOCRVLReaderError",
    "PaddleOCRVLTimeoutError",
    "DEFAULT_PADDLEOCR_VL_TIMEOUT",
    "PADDLEOCR_VL_API_TIMEOUT",
    "ping_paddleocr_vl",
    "paddleocr_vl_source_blocks",
    "ParserEngineRegistry",
    "MINERU_ENGINE",
    "PADDLEOCR_VL_ENGINE",
    "PADDLEOCR_VL_CLOUD_ENGINE",
    "MINERU_CLOUD_ENGINE",
    "WEKNORA_CLOUD_ENGINE",
    "SIMPLE_ENGINE",
    "registry",
]
