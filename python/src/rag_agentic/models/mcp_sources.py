"""Index literal links from external MCP results for precise citations.

External MCP schemas and IDs remain opaque. This sidecar records only HTTP(S)
URLs that actually appeared in a successful result; it never treats foreign IDs
as knowledge chunks or constructs links from them. Ported from
Tencent/WeKnora's ``internal/modelcontext/mcp_sources.go``; see the repository
``LICENSE`` for original attribution and terms.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable
from urllib.parse import urlsplit

from rag_agentic.models.model_context import _escape_attribute

MAX_MCP_SOURCE_CANDIDATES = 50
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_URL = re.compile(r"https?://[^\s<>\"'`\\，。；！？、（）【】]+", re.IGNORECASE)
_TRAILING_URL_PUNCTUATION = ".,;!?"
_CLOSING_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"))


def mcp_source_candidates(output: str, register_web: Callable[[str], str]) -> str:
    """Return a bounded candidate directory and register each valid URL."""
    if not output:
        return ""
    scan = _JSON_STRING.sub(_decode_json_string, output)
    seen_handles: set[str] = set()
    rows = []
    for match in _URL.findall(scan):
        raw_url = _strip_url_punctuation(html.unescape(match))
        if not _is_public_http_url(raw_url):
            continue
        handle = register_web(raw_url)
        if not handle or handle in seen_handles:
            continue
        seen_handles.add(handle)
        rows.append(f'<source id="{_escape_attribute(handle)}" url="{_escape_attribute(raw_url)}"/>')
        if len(rows) >= MAX_MCP_SOURCE_CANDIDATES:
            break
    if not rows:
        return ""
    return (
        "\n\n<external_source_candidates>\n"
        "System-indexed links from this MCP result. Cite the matching url://N "
        "only when the result supports the claim; "
        "a link alone does not mean the linked page was read. Do not use KB "
        "chunk handles for this external content.\n"
        + "\n".join(rows)
        + "\n</external_source_candidates>"
    )


def _decode_json_string(match: re.Match[str]) -> str:
    try:
        decoded = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return match.group(0)
    return '"' + decoded + '"' if isinstance(decoded, str) else match.group(0)


def _strip_url_punctuation(raw_url: str) -> str:
    raw_url = raw_url.rstrip(_TRAILING_URL_PUNCTUATION)
    for opening, closing in _CLOSING_PAIRS:
        while raw_url.endswith(closing) and raw_url.count(closing) > raw_url.count(opening):
            raw_url = raw_url[:-1]
    return raw_url


def _is_public_http_url(raw_url: str) -> bool:
    try:
        parsed = urlsplit(raw_url)
        return (
            parsed.scheme.lower() in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False
