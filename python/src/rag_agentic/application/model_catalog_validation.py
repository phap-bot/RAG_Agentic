"""Validate portable overlays edited by the system model-catalog console.

The console overlay has a smaller trust boundary than deployment
``models.json``: it may describe models and presentation metadata, but must
not read server files, expose deployment credentials, or redirect requests.
This ports ``validateConsoleOverlay`` and duplicate-key rejection from Go.
"""

from __future__ import annotations

import json
from typing import Any


MAX_CATALOG_OVERLAY_BYTES = 1024 * 1024
_DEPLOYMENT_OWNED_FIELDS = frozenset(
    {"api_key", "headers", "base_url", "base_urls", "url_patterns", "auth"}
)


class InvalidModelCatalogOverlayError(ValueError):
    """A console overlay is malformed or contains deployment-owned fields."""


def validate_console_catalog_overlay(raw: bytes | str) -> bytes:
    """Reject unsafe console fields and return canonical compact JSON bytes."""
    encoded = raw if isinstance(raw, bytes) else raw.encode("utf-8")
    if len(encoded) > MAX_CATALOG_OVERLAY_BYTES:
        raise InvalidModelCatalogOverlayError("catalog overlay exceeds 1 MiB")

    try:
        root = json.loads(encoded, object_pairs_hook=_unique_object)
    except _DuplicateCatalogKeyError as exc:
        raise InvalidModelCatalogOverlayError(str(exc)) from exc
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise InvalidModelCatalogOverlayError(f"invalid catalog JSON: {exc}") from exc
    if not isinstance(root, dict):
        raise InvalidModelCatalogOverlayError("catalog must be an object with providers")

    root.pop("_comment", None)
    unknown = set(root) - {"providers"}
    if unknown:
        raise InvalidModelCatalogOverlayError(
            f"unknown catalog field {sorted(unknown)[0]!r}"
        )
    providers = root.get("providers")
    if not isinstance(providers, dict):
        raise InvalidModelCatalogOverlayError("providers must be an object")

    normalized: dict[str, dict[str, Any]] = {}
    for provider_id, fields in providers.items():
        canonical_id = provider_id.strip().lower()
        if not canonical_id or canonical_id in normalized or not isinstance(fields, dict):
            raise InvalidModelCatalogOverlayError(
                f"invalid or duplicate provider {provider_id!r}"
            )
        normalized[canonical_id] = fields
        for field in fields:
            if field != field.lower():
                raise InvalidModelCatalogOverlayError(
                    f"provider {provider_id}: field names must use lowercase: {field}"
                )
        forbidden = sorted(_DEPLOYMENT_OWNED_FIELDS.intersection(fields))
        if forbidden:
            field = forbidden[0]
            raise InvalidModelCatalogOverlayError(
                f"provider {provider_id}: {field} must be managed in deployment "
                "configuration or model credentials"
            )
        if "icon" in fields:
            icon = fields["icon"]
            # Go's json.Unmarshal(null, *string) leaves an empty string, which
            # its console validator accepts as an empty inline icon.
            if icon is None:
                icon = ""
            if not isinstance(icon, str) or (
                icon.strip() and not icon.strip().startswith("<svg")
            ):
                raise InvalidModelCatalogOverlayError(
                    f"provider {provider_id}: console icons must be inline SVG"
                )

    root["providers"] = normalized
    return _marshal_go_json(root)


class _DuplicateCatalogKeyError(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateCatalogKeyError(f"duplicate catalog field {key!r}")
        value[key] = item
    return value


def _marshal_go_json(value: object) -> bytes:
    """Match encoding/json's deterministic key order and HTML-safe strings."""
    encoded = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    encoded = (
        encoded.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    return encoded.encode("utf-8")


__all__ = [
    "InvalidModelCatalogOverlayError",
    "MAX_CATALOG_OVERLAY_BYTES",
    "validate_console_catalog_overlay",
]
