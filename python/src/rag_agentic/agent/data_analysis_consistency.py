"""Advisory checks for inconsistent totals and share columns in query results."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence

from sqlglot import exp, parse
from sqlglot.errors import ParseError

EXCEL_SHEET_NAME_COLUMN = "__sheet_name"
_GRAND_TOTAL_LABELS = frozenset(
    {"合计", "总计", "总合计", "汇总", "total", "grand total"}
)
_NON_ADDITIVE_TOKENS = (
    "avg",
    "mean",
    "median",
    "rate",
    "ratio",
    "margin",
    "growth",
    "price",
    "min",
    "max",
    "yoy",
    "mom",
    "discount",
    "tax",
    "均",
    "单价",
    "最小",
    "最大",
    "增长",
    "同比",
    "环比",
    "利率",
    "税率",
    "折扣",
    "毛利",
    "净利",
)
_SHARE_EXCLUDED_TOKENS = (
    "rate",
    "ratio",
    "margin",
    "growth",
    "change",
    "yoy",
    "mom",
    "avg",
    "mean",
    "discount",
    "tax",
    "price",
    "count",
    "qty",
    "num",
    "holder",
    "stock",
    "link",
    "url",
    "code",
    "name",
    "interest",
    "fee",
    "error",
    "pass",
    "fail",
    "win",
    "hit",
    "completion",
    "utilization",
    "occupancy",
    "conversion",
    "retention",
    "churn",
    "同比",
    "环比",
    "增长",
    "利率",
    "税率",
    "折扣",
    "毛利",
    "净利",
    "均",
    "变化",
    "涨幅",
    "跌幅",
    "单价",
    "股价",
    "股数",
)
_SHARE_NAME_TOKENS = (
    "占比",
    "比重",
    "份额",
    "百分比",
    "share",
    "proportion",
    "pct",
    "percent",
)
_NUMBER_GROUP_SEPARATOR = re.compile(",")


def check_query_result_consistency(
    sql: str, results: Sequence[Mapping[str, str]]
) -> list[str]:
    """Report likely total/share inconsistencies without failing the query.

    Filtered results are not treated as complete share partitions. Limited
    results are skipped entirely because they cannot safely be reconciled.
    """
    if len(results) < 2:
        return []
    scope = _inspect_query_scope(sql)
    if scope is None:
        return []
    has_limit, has_where = scope
    if has_limit:
        return []

    columns = sorted(
        column for column in results[0] if column != EXCEL_SHEET_NAME_COLUMN
    )
    if not columns:
        return []
    total_rows, total_label = _find_grand_total_rows(results, columns)
    warnings: list[str] = []

    if len(results) >= 3 and len(total_rows) == 1:
        warnings.extend(
            _check_grand_total_row(results, columns, total_rows[0], total_label)
        )

    if not has_where and len(total_rows) <= 1:
        if total_rows:
            total_index = total_rows[0]
            detail_rows = [
                row for index, row in enumerate(results) if index != total_index
            ]
        else:
            detail_rows = results
        if len(detail_rows) >= 2:
            warnings.extend(_check_share_column_sums(detail_rows, columns))
    return warnings


def _inspect_query_scope(sql: str) -> tuple[bool, bool] | None:
    try:
        statements = parse(sql, read="duckdb")
    except ParseError:
        return None
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        return None
    selects = [statements[0], *statements[0].find_all(exp.Select)]
    has_limit = False
    has_where = False
    for select in selects:
        has_limit |= select.args.get("limit") is not None
        has_limit |= select.args.get("offset") is not None
        has_where |= select.args.get("where") is not None
    return has_limit, has_where


def _find_grand_total_rows(
    results: Sequence[Mapping[str, str]], columns: Sequence[str]
) -> tuple[list[int], str]:
    indices: list[int] = []
    label = ""
    for index, row in enumerate(results):
        for column in columns:
            value = str(row.get(column, "") or "").strip()
            if _is_grand_total_label(value):
                indices.append(index)
                if not label:
                    label = value
                break
    return indices, label


def _is_grand_total_label(value: str) -> bool:
    return value.strip().casefold() in _GRAND_TOTAL_LABELS


def _check_grand_total_row(
    results: Sequence[Mapping[str, str]],
    columns: Sequence[str],
    total_index: int,
    total_label: str,
) -> list[str]:
    warnings: list[str] = []
    for column in columns:
        if _is_non_additive_column_name(column):
            continue
        total = _parse_consistency_number(results[total_index].get(column, ""))
        if total is None:
            continue
        total_value, total_is_percent = total
        detail_sum = 0.0
        valid = True
        for index, row in enumerate(results):
            if index == total_index:
                continue
            parsed = _parse_consistency_number(row.get(column, ""))
            if parsed is None or parsed[1] != total_is_percent:
                valid = False
                break
            detail_sum += parsed[0]
        if not valid:
            continue

        tolerance = max(0.01, 1e-4 * abs(total_value))
        if total_is_percent:
            tolerance = max(0.1, 1e-3 * abs(total_value))
        if abs(detail_sum - total_value) > tolerance:
            suffix = "%" if total_is_percent else ""
            warnings.append(
                f"Column {_quoted(column)}: sum of detail rows "
                f"({_format_number(detail_sum)}{suffix}) does not match the "
                f"{_quoted(total_label)} row ({_format_number(total_value)}{suffix}); "
                "check for missing rows, subtotals, or double counting."
            )
    return warnings


def _check_share_column_sums(
    detail_rows: Sequence[Mapping[str, str]], columns: Sequence[str]
) -> list[str]:
    warnings: list[str] = []
    for column in columns:
        if not _is_share_column_name(column):
            continue
        total = 0.0
        max_value = 0.0
        count = 0
        percent_mode: bool | None = None
        valid = True
        for row in detail_rows:
            raw = str(row.get(column, "") or "").strip()
            if not raw or raw.casefold() in {"<nil>", "null"}:
                continue
            parsed = _parse_consistency_number(raw)
            if parsed is None or parsed[0] < 0:
                valid = False
                break
            value, is_percent = parsed
            if percent_mode is None:
                percent_mode = is_percent
            elif is_percent != percent_mode:
                valid = False
                break
            total += value
            max_value = max(max_value, value)
            count += 1
        if not valid or count < 2 or max_value == 0:
            continue

        target = 1.0
        tolerance = 0.01
        expected = "~1.00"
        suffix = ""
        if percent_mode:
            target, tolerance, expected, suffix = 100.0, 1.0, "~100%", "%"
        elif max_value > 1.0 + 1e-6:
            target, tolerance, expected = 100.0, 1.0, "~100"
        if abs(total - target) > tolerance:
            warnings.append(
                f"Column {_quoted(column)}: values sum to "
                f"{_format_number(total)}{suffix} (expected {expected} for a complete "
                "share breakdown); verify whether rows span multiple periods, are "
                "filtered, or include subtotals/totals."
            )
    return warnings


def _parse_consistency_number(raw: str) -> tuple[float, bool] | None:
    cleaned = str(raw or "").strip()
    if not cleaned or cleaned.casefold() in {"<nil>", "null"}:
        return None
    is_percent = cleaned.endswith("%")
    if is_percent:
        cleaned = cleaned[:-1].strip()
    cleaned = _NUMBER_GROUP_SEPARATOR.sub("", cleaned)
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value, is_percent


def _is_non_additive_column_name(column: str) -> bool:
    lower = column.strip().casefold()
    if not lower or _is_share_column_name(column):
        return False
    return lower.endswith("率") or any(token in lower for token in _NON_ADDITIVE_TOKENS)


def _is_share_column_name(column: str) -> bool:
    lower = column.strip().casefold()
    if not lower:
        return False
    if any(token in lower for token in _SHARE_EXCLUDED_TOKENS):
        return False
    return any(token in lower for token in _SHARE_NAME_TOKENS)


def _format_number(value: float) -> str:
    return format(value, ".4g")


def _quoted(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


__all__ = [
    "EXCEL_SHEET_NAME_COLUMN",
    "check_query_result_consistency",
]
