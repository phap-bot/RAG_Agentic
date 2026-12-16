"""Per-tool budgets from Tencent/WeKnora ``internal/agent/const.go``; see repository LICENSE."""

from __future__ import annotations

import json
import math
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping


DEFAULT_TOOL_EXECUTION_TIMEOUT = 60.0
SHELL_EXECUTION_TIMEOUT = 10 * 60 + 5.0
HUMAN_BROWSER_STEP_TIMEOUT = 5 * 60 + 15.0
WEB_FETCH_TIMEOUT_SLACK = 5.0
WORK_WAIT_TIMEOUT_SLACK = 30.0
DEFAULT_PAGE_FETCH_TIMEOUT = 30.0
DEFAULT_WORK_WAIT_SECONDS = 60
MAX_WORK_WAIT_SECONDS = 300

_GO_DURATION_TOKEN = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|us|µs|ms|s|m|h)")
_GO_DURATION_SCALE = {
    "ns": Decimal("0.000000001"),
    "us": Decimal("0.000001"),
    "µs": Decimal("0.000001"),
    "ms": Decimal("0.001"),
    "s": Decimal(1),
    "m": Decimal(60),
    "h": Decimal(3600),
}


def tool_execution_timeout(
    tool_name: str,
    arguments: Mapping[str, Any] | str | bytes = "",
    *,
    page_fetch_timeout: float | None = None,
) -> float:
    """Return the engine deadline for a tool call, in seconds.

    Tool-specific windows leave enough time for handlers to return their own
    timeout result. Unknown tools use the same one-minute ceiling as Go.
    """
    args = _arguments(arguments)
    if tool_name == "local_browser" and args.get("method") in {
        "request_help",
        "tab_borrow",
    }:
        return HUMAN_BROWSER_STEP_TIMEOUT
    if tool_name == "work_wait":
        wait_seconds = args.get("wait_sec", DEFAULT_WORK_WAIT_SECONDS)
        if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, int):
            wait_seconds = DEFAULT_WORK_WAIT_SECONDS
        wait_seconds = min(max(wait_seconds, 0), MAX_WORK_WAIT_SECONDS)
        return wait_seconds + WORK_WAIT_TIMEOUT_SLACK
    if tool_name == "wait_agent":
        timeout_ms = args.get("timeout_ms", 30_000)
        if (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, int)
            or not 1_000 <= timeout_ms <= 60_000
        ):
            timeout_ms = 30_000
        return timeout_ms / 1000 + WORK_WAIT_TIMEOUT_SLACK
    if tool_name == "shell_exec":
        return SHELL_EXECUTION_TIMEOUT
    if tool_name == "web_fetch":
        budget = page_fetch_timeout
        if budget is None:
            budget = _page_fetch_timeout_from_environment()
        if not math.isfinite(budget) or budget <= 0:
            budget = DEFAULT_PAGE_FETCH_TIMEOUT
        return budget + WEB_FETCH_TIMEOUT_SLACK
    return DEFAULT_TOOL_EXECUTION_TIMEOUT


def _arguments(value: Mapping[str, Any] | str | bytes) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeError:
            return {}
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return {}
        return decoded if isinstance(decoded, Mapping) else {}
    return {}


def _page_fetch_timeout_from_environment() -> float:
    raw = os.getenv("WEKNORA_WEB_FETCH_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_PAGE_FETCH_TIMEOUT
    seconds = _parse_go_duration(raw)
    return (
        seconds if seconds is not None and seconds > 0 else DEFAULT_PAGE_FETCH_TIMEOUT
    )


def _parse_go_duration(raw: str) -> float | None:
    """Parse Go duration forms used by ``WEKNORA_WEB_FETCH_TIMEOUT``."""
    try:
        bare_seconds = Decimal(raw)
    except InvalidOperation:
        bare_seconds = None
    if bare_seconds is not None:
        seconds = float(bare_seconds)
        return seconds if math.isfinite(seconds) else None

    sign = 1
    if raw.startswith(("+", "-")):
        if raw[0] == "-":
            sign = -1
        raw = raw[1:]

    offset = 0
    total = Decimal(0)
    for match in _GO_DURATION_TOKEN.finditer(raw):
        if match.start() != offset:
            return None
        try:
            total += Decimal(match.group(1)) * _GO_DURATION_SCALE[match.group(2)]
        except InvalidOperation:
            return None
        offset = match.end()
    if offset != len(raw) or offset == 0:
        return None
    seconds = float(total * sign)
    return seconds if math.isfinite(seconds) else None
