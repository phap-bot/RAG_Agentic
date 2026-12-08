"""PaddleOCR-VL page layout decoding and source-block alignment."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from .mineru_layout import _Unit, align_mineru_units


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_IMAGE_FORMATS = frozenset({"jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"})


def _page_only(page_number: int) -> dict[str, Any]:
    return {"type": "pdf", "page": page_number}


def _decode_pruned_result(raw: Any) -> Mapping[str, Any] | None:
    if isinstance(raw, Mapping):
        return raw
    return None


def _page_units(page_number: int, page: Mapping[str, Any]) -> list[_Unit]:
    page_locator = _page_only(page_number)
    layout = _decode_pruned_result(page.get("prunedResult"))
    width = layout.get("width") if layout else None
    height = layout.get("height") if layout else None
    blocks = layout.get("parsing_res_list") if layout else None
    if (
        isinstance(width, (int, float))
        and not isinstance(width, bool)
        and isinstance(height, (int, float))
        and not isinstance(height, bool)
        and math.isfinite(float(width))
        and math.isfinite(float(height))
        and width > 0
        and height > 0
        and isinstance(blocks, list)
        and blocks
    ):
        units: list[_Unit] = []
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            text = _HTML_TAG_RE.sub(" ", str(block.get("block_content") or ""))
            bbox = block.get("block_bbox")
            locator = dict(page_locator)
            if isinstance(bbox, list) and len(bbox) == 4:
                try:
                    values = [float(value) for value in bbox]
                except (TypeError, ValueError):
                    values = []
                if (
                    len(values) == 4
                    and all(math.isfinite(value) for value in values)
                    and values[2] > values[0]
                    and values[3] > values[1]
                ):
                    locator["bbox"] = [
                        max(0.0, min(1.0, values[0] / float(width))),
                        max(0.0, min(1.0, values[1] / float(height))),
                        max(0.0, min(1.0, values[2] / float(width))),
                        max(0.0, min(1.0, values[3] / float(height))),
                    ]
            units.append(_Unit(text=text, locator=locator))
        return units

    markdown = page.get("markdown")
    text = str(markdown.get("text") or "") if isinstance(markdown, Mapping) else ""
    return [
        _Unit(text=paragraph, locator=dict(page_locator))
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]


def paddleocr_vl_source_blocks(
    markdown: str, pages: list[Mapping[str, Any]], file_type: str
) -> list[dict[str, Any]]:
    """Align PaddleOCR-VL page/layout units for PDF and image inputs."""

    normalized_type = (file_type or "").strip().lower().lstrip(".")
    if normalized_type != "pdf" and normalized_type not in _IMAGE_FORMATS:
        return []
    units: list[_Unit] = []
    for index, page in enumerate(pages, start=1):
        if isinstance(page, Mapping):
            units.extend(_page_units(index, page))
    return align_mineru_units(markdown, units)


__all__ = ["paddleocr_vl_source_blocks"]
