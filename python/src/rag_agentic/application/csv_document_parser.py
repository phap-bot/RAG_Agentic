"""Convert simple CSV documents to bounded GitHub-flavored Markdown tables."""

from __future__ import annotations

import csv
from io import StringIO


MAX_CSV_MARKDOWN_BYTES = 64 << 20
_CELL_ESCAPES = (("\\", "\\\\"), ("|", "\\|"), ("\r\n", "<br />"), ("\n", "<br />"), ("\r", "<br />"))


class CSVMarkdownTooLargeError(ValueError):
    """Raised when a CSV would expand beyond the parser output budget."""


def csv_to_markdown(data: bytes | str) -> str:
    """Render CSV records as a rectangular Markdown table.

    Ragged records are padded to the widest row. The full output size is
    checked before allocating the rendered table, including padding and cell
    escaping, to prevent small wide inputs from expanding without bound.
    """
    text = _decode_text(data)
    if text.startswith("\ufeff"):
        text = text[1:]

    row_count = 0
    width = 0
    escaped_size = 0
    for row in _read_rows(text):
        row_count += 1
        width = max(width, len(row))
        escaped_size += sum(
            len(_escape_cell(cell).encode("utf-8")) for cell in row
        )
        _markdown_size(row_count, width, escaped_size)
    if row_count == 0:
        return ""

    lines: list[str] = []
    for row_index, row in enumerate(_read_rows(text)):
        cells = [_escape_cell(row[col]) if col < len(row) else "" for col in range(width)]
        lines.append("| " + " | ".join(cells) + " |\n")
        if row_index == 0:
            lines.append("|" + " --- |" * width + "\n")
    return "".join(lines)


def _read_rows(text: str):
    return csv.reader(StringIO(text, newline=""), skipinitialspace=True)


def _decode_text(data: bytes | str) -> str:
    if isinstance(data, str):
        return data
    if not isinstance(data, bytes):
        raise TypeError("CSV content must be bytes or string")

    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass

    for encoding in ("gb18030", "cp1252"):
        try:
            decoded = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\ufffd" not in decoded:
            return decoded
    return data.decode("latin-1")


def _escape_cell(value: str) -> str:
    for source, replacement in _CELL_ESCAPES:
        value = value.replace(source, replacement)
    return value


def _markdown_size(rows: int, width: int, content_bytes: int) -> int:
    # Match the Go converter's exact framing: each data row is 3*w+2 bytes;
    # the separator is 6*w+2 bytes. Python integers do not overflow.
    if width > (MAX_CSV_MARKDOWN_BYTES - 2) // 6:
        raise _too_large_error()
    size = 6 * width + 2 + content_bytes
    row_size = 3 * width + 2
    if size > MAX_CSV_MARKDOWN_BYTES or rows > (MAX_CSV_MARKDOWN_BYTES - size) // row_size:
        raise _too_large_error()
    return size + rows * row_size


def _too_large_error() -> CSVMarkdownTooLargeError:
    return CSVMarkdownTooLargeError(
        "CSV conversion exceeds maximum Markdown size: table would render beyond "
        f"the limit ({MAX_CSV_MARKDOWN_BYTES} bytes); reduce the number of rows or columns"
    )


__all__ = ["CSVMarkdownTooLargeError", "MAX_CSV_MARKDOWN_BYTES", "csv_to_markdown"]
