"""Resolve chat provider/model metadata and assemble protocol endpoints.

The generated model catalog remains a single shared source in the repository
while Go and Python runtimes coexist. This module ports the Anthropic and
generic OpenAI-compatible chat path first; other built-in vendors are migrated
as separate provider units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

from rag_agentic.models.api import API, ThinkingLevelMap
from rag_agentic.models.endpoint import Endpoint, bearer_auth, header_auth
from rag_agentic.models.protocols.anthropic_messages import AnthropicMessagesSettings
from rag_agentic.models.chat_factory import create_chat_client


CATALOG_RELATIVE_PATH = Path("internal/models/catalog/data/models.generated.json")
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
_ANTHROPIC_VENDOR_LEVELS = {"minimal": "low"}
_ANTHROPIC_COMPAT_FIELDS = {
    "thinking_mode": "thinking_mode",
    "thinking_off_type": "thinking_off_type",
    "supports_effort": "supports_effort",
    "thinking_budgets": "thinking_budgets",
    "default_max_tokens": "default_max_tokens",
    "supports_temperature": "supports_temperature",
    "temperature_with_thinking": "temperature_with_thinking",
    "supports_top_p": "supports_top_p",
    "supports_cache_control": "supports_cache_control",
    "supports_cache_control_on_tools": "supports_cache_control_on_tool",
    "long_cache_ttl": "long_cache_ttl",
    "version": "version",
    "beta_headers": "beta_headers",
    "interleaved_thinking_beta": "interleaved_thinking_beta",
    "prompt_cache_accounting": "prompt_cache_accounting",
    "extra_body": "extra_body",
}


def _catalog_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / CATALOG_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"model catalog not found at repository path {CATALOG_RELATIVE_PATH}"
    )


@dataclass
class ModelRef:
    provider: str = ""
    model: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    extra: Mapping[str, str] = field(default_factory=dict)
    custom_headers: Mapping[str, str] = field(default_factory=dict)
    override: Mapping[str, Any] | None = None


@dataclass
class ResolvedChatModel:
    provider: str
    protocol: API
    base_url: str
    model: str
    cataloged: bool
    reasoning: bool
    thinking_levels: ThinkingLevelMap
    endpoint: Endpoint
    settings: AnthropicMessagesSettings | None = None

    def create_client(self):
        if self.protocol == API.ANTHROPIC_MESSAGES:
            return create_chat_client(
                self.protocol, self.endpoint, settings=self.settings
            )
        return create_chat_client(self.protocol, self.endpoint)


class ModelRuntime:
    """Per-runtime catalog view for protocol and connection resolution."""

    def __init__(self, catalog_path: str | Path | None = None) -> None:
        path = Path(catalog_path) if catalog_path is not None else _catalog_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"load model catalog {path}: {exc}") from exc
        if data.get("version") != 1 or not isinstance(data.get("providers"), dict):
            raise ValueError(f"unsupported generated model catalog format: {path}")
        self._providers: dict[str, list[dict[str, Any]]] = data["providers"]

    def resolve(self, ref: ModelRef) -> ResolvedChatModel:
        requested_provider = ref.provider.strip().lower()
        base_url = ref.base_url.strip().rstrip("/")
        if not requested_provider:
            requested_provider = self._detect_provider(base_url)
        if requested_provider not in ("anthropic", "generic") and requested_provider in self._providers:
            raise UnsupportedPythonProvider(requested_provider)
        provider = (
            requested_provider
            if requested_provider in ("anthropic", "generic")
            else "generic"
        )
        if not base_url:
            if provider == "anthropic":
                base_url = ANTHROPIC_BASE_URL
            else:
                raise ValueError("base URL is required for generic provider")

        spec = self._find_model(provider, ref.model)
        cataloged = spec is not None
        if spec is None:
            spec = {"id": ref.model}
        catalog_api = API(
            spec.get("api")
            or (
                API.ANTHROPIC_MESSAGES
                if provider == "anthropic"
                else API.OPENAI_COMPLETIONS
            )
        )
        override = ref.override or {}
        if "api" in override and override["api"]:
            spec = {**spec, "api": override["api"]}
        resolved_protocol = API(spec.get("api") or catalog_api)

        forced_api = ref.extra.get("api", "").strip()
        if forced_api:
            resolved_protocol = API(forced_api)
        elif not override.get("api"):
            resolved_protocol = _infer_api_from_url(base_url, resolved_protocol)
        if not resolved_protocol.known():
            raise ValueError(
                f"catalog: unknown api {resolved_protocol!s} for provider {provider}"
            )

        model = ref.extra.get("remote_model_name", "").strip() or ref.model
        levels: dict[str, str | None] = {}
        if provider == "anthropic":
            levels.update(_ANTHROPIC_VENDOR_LEVELS)
        levels.update(spec.get("thinking_levels") or {})
        levels.update(override.get("thinking_levels") or {})
        settings = None
        if resolved_protocol == API.ANTHROPIC_MESSAGES:
            settings = AnthropicMessagesSettings(
                thinking_levels=ThinkingLevelMap(levels)
            )
            model_compat = _compat_for_protocol(spec, catalog_api, resolved_protocol)
            _apply_anthropic_compat(settings, model_compat)
            _apply_anthropic_compat(settings, override.get("compat") or {})

        reasoning = bool(spec.get("reasoning", False))
        if override.get("reasoning") is not None:
            reasoning = bool(override["reasoning"])

        auth = None
        if provider == "anthropic":
            if not ref.api_key.strip() and resolved_protocol == API.ANTHROPIC_MESSAGES:
                raise ValueError("Anthropic provider: API key is required")
            if ref.api_key:
                auth = header_auth("x-api-key", ref.api_key)
        elif ref.api_key:
            auth = bearer_auth(ref.api_key)

        endpoint = Endpoint(
            base_url=base_url,
            model=model,
            model_id=ref.model_id,
            auth=auth,
            headers=dict(ref.custom_headers),
        )
        return ResolvedChatModel(
            provider=provider,
            protocol=resolved_protocol,
            base_url=base_url,
            model=model,
            cataloged=cataloged,
            reasoning=reasoning,
            thinking_levels=ThinkingLevelMap(levels),
            endpoint=endpoint,
            settings=settings,
        )

    def _detect_provider(self, base_url: str) -> str:
        lowered = base_url.lower()
        if "api.anthropic.com" in lowered:
            return "anthropic"
        return "generic"

    def _find_model(self, provider: str, model: str) -> dict[str, Any] | None:
        needle = model.strip().casefold()
        if not needle:
            return None
        entries = self._providers.get(provider, [])
        for entry in entries:
            if str(entry.get("id", "")).casefold() == needle:
                return entry
        for entry in entries:
            if any(
                str(alias).casefold() == needle for alias in entry.get("aliases", [])
            ):
                return entry
        matches = [
            entry
            for entry in entries
            if entry.get("match")
            and _glob_match(str(entry["match"]).casefold(), needle)
        ]
        if not matches:
            return None
        return max(matches, key=lambda item: len(str(item["match"]).split("*", 1)[0]))


def _infer_api_from_url(base_url: str, current: API) -> API:
    lower = base_url.lower().rstrip("/")
    if lower.endswith("/anthropic") or lower.endswith("/anthropic/v1"):
        return API.ANTHROPIC_MESSAGES
    return current


def _glob_match(pattern: str, value: str) -> bool:
    """Match the catalog's '*' wildcard syntax, in Go catalog order semantics."""
    parts = pattern.split("*")
    if len(parts) == 1:
        return pattern == value
    if not value.startswith(parts[0]):
        return False
    remainder = value[len(parts[0]) :]
    for part in parts[1:-1]:
        position = remainder.find(part)
        if position < 0:
            return False
        remainder = remainder[position + len(part) :]
    return remainder.endswith(parts[-1])


def _compat_for_protocol(
    spec: Mapping[str, Any], catalog_api: API, resolved_api: API
) -> Mapping[str, Any]:
    if catalog_api == resolved_api:
        return spec.get("compat") or {}
    return (spec.get("alternate_compat") or {}).get(str(resolved_api), {})


def _apply_anthropic_compat(
    settings: AnthropicMessagesSettings, compat: Mapping[str, Any]
) -> None:
    if not isinstance(compat, Mapping):
        raise ValueError("anthropic-messages compat must be an object")
    updates: dict[str, Any] = {}
    for wire_name, value in compat.items():
        attribute = _ANTHROPIC_COMPAT_FIELDS.get(wire_name)
        if attribute is None:
            raise ValueError(f"anthropic-messages compat: unknown field {wire_name!r}")
        updates[attribute] = value
    for attribute, value in updates.items():
        if attribute == "thinking_budgets":
            value = {str(key): int(tokens) for key, tokens in value.items()}
        elif attribute == "beta_headers":
            value = tuple(value)
        elif attribute == "extra_body":
            value = dict(value)
        setattr(settings, attribute, value)


class UnsupportedPythonProvider(NotImplementedError):
    """A known Go provider whose endpoint/auth rules have not migrated yet."""

    def __init__(self, provider: str):
        self.provider = provider
        super().__init__(
            f"Python runtime provider {provider!r} has not been ported yet; "
            "keep this provider on the Go compatibility path"
        )
