"""CSV-to-Markdown parser matching the Go simple-format reader."""

from __future__ import annotations

import csv
import io

from docreader.models.document import Document
from docreader.parser.base_parser import BaseParser
from docreader.utils.endecode import decode_simple_text

MAX_CSV_MARKDOWN_BYTES = 64 * 1024 * 1024


def _csv_reader(text: str):
    return csv.reader(
        io.StringIO(text, newline=""),
        skipinitialspace=True,
        strict=False,
    )


def _escape_cell(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r\n", "<br />")
        .replace("\n", "<br />")
        .replace("\r", "<br />")
    )


def _rendered_size(rows: int, width: int, content_bytes: int, limit: int) -> int:
    if limit < 2 or width > (limit - 2) // 6:
        raise ValueError(
            "csv conversion failed: table would render beyond the limit "
            f"({limit} bytes); reduce the number of rows or columns"
        )
    size = 6 * width + 2 + content_bytes
    row_bytes = 3 * width + 2
    if size > limit or rows > (limit - size) // row_bytes:
        raise ValueError(
            "csv conversion failed: table would render beyond the limit "
            f"({limit} bytes); reduce the number of rows or columns"
        )
    return size + rows * row_bytes


def csv_to_markdown(data: bytes, *, limit: int = MAX_CSV_MARKDOWN_BYTES) -> str:
    """Render CSV records as the Markdown table emitted by Go.

    The Go reader uses ``LazyQuotes`` and ``TrimLeadingSpace`` and keeps the
    default field-count contract: the first record establishes the expected
    number of columns and later records must match it.
    """

    text = decode_simple_text(data.removeprefix(b"\xef\xbb\xbf"))
    rows = 0
    width = 0
    content_bytes = 0
    try:
        for row in _csv_reader(text):
            if row:
                rows += 1
                width = max(width, len(row))
                content_bytes += sum(len(_escape_cell(cell).encode("utf-8")) for cell in row)
    except csv.Error as exc:
        raise ValueError(f"csv conversion failed: {exc}") from exc

    if not rows:
        return ""

    _rendered_size(rows, width, content_bytes, limit)
    lines = []
    try:
        record_index = 0
        for row in _csv_reader(text):
            if not row:
                continue
            cells = [_escape_cell(row[index]) if index < len(row) else "" for index in range(width)]
            lines.append(f"| {' | '.join(cells)} |")
            if record_index == 0:
                lines.append("|" + " --- |" * width)
            record_index += 1
    except csv.Error as exc:
        raise ValueError(f"csv conversion failed: {exc}") from exc
    return "\n".join(lines) + "\n"


class CSVParser(BaseParser):
    """Parse CSV bytes into the simple Markdown table representation."""

    def parse_into_text(self, content: bytes) -> Document:
        return Document(content=csv_to_markdown(content))


__all__ = ["CSVParser", "csv_to_markdown"]
