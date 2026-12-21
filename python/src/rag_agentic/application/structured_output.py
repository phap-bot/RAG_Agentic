"""Provider error checks for carefully scoped structured-output fallbacks."""

from __future__ import annotations

import json
import re

from rag_agentic.models.http_transport import HTTPError

_UNSUPPORTED_RESPONSE_FORMAT = re.compile(
    r"\b(?:unsupported|unknown|unrecognized|does not support)"
    r"(?: (?:parameter|field|argument))?[: '\"`]+response_format\b"
    r"|\bresponse_format['\"` ]+(?:is )?(?:not supported|unsupported)\b",
    re.IGNORECASE,
)


def response_format_unsupported(error: BaseException) -> bool:
    """Return true only for explicit 400/422 response_format capability errors."""
    if not isinstance(error, HTTPError) or error.status not in {400, 422}:
        return False
    try:
        payload = json.loads(error.body)
    except (TypeError, json.JSONDecodeError):
        payload = None
    details = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(details, dict):
        parameter = details.get("param")
        if parameter and parameter != "response_format":
            return False
        if parameter == "response_format" and details.get("code") == "unsupported_parameter":
            return True
        message = details.get("message")
        if isinstance(message, str) and message:
            return bool(_UNSUPPORTED_RESPONSE_FORMAT.search(message))
    return bool(_UNSUPPORTED_RESPONSE_FORMAT.search(error.body))


__all__ = ["response_format_unsupported"]
