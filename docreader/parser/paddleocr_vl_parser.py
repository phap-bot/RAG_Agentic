"""Parser adapter for the self-hosted PaddleOCR-VL reader."""

from __future__ import annotations

from .mineru_parser import MinerUParser
from .paddleocr_vl_cloud_reader import PaddleOCRVLCloudReader
from .paddleocr_vl_reader import PaddleOCRVLReader


class PaddleOCRVLParser(MinerUParser):
    """Expose PaddleOCR-VL through the common parser facade."""

    engine_name = "paddleocr_vl"
    reader_cls = PaddleOCRVLReader


class PaddleOCRVLCloudParser(MinerUParser):
    """Adapt the PaddleOCR-VL Cloud job reader to the parser facade."""

    engine_name = "paddleocr_vl_cloud"
    reader_cls = PaddleOCRVLCloudReader


__all__ = ["PaddleOCRVLCloudParser", "PaddleOCRVLParser"]
