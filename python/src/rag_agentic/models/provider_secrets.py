"""Provider-declared secret fields stored inside model ``extra_config``.

Ports the secret-field projection from Go's provider definitions. Keep this
metadata separate from model rows: a saved row may have a legacy or incorrect
provider ID, so callers can also infer the provider from its base URL.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from collections.abc import Iterable

from rag_agentic.models.provider_registry import list_providers


@dataclass(frozen=True, slots=True)
class ProviderSecretDefinition:
    provider_id: str
    secret_fields: frozenset[str]
    url_patterns: tuple[str, ...] = ()
    order: int = 0


class ProviderSecretRegistry:
    """Resolve provider-declared extra-config secrets by ID or endpoint."""

    def __init__(self, definitions: Iterable[ProviderSecretDefinition] = ()) -> None:
        self._lock = RLock()
        self._providers: dict[str, ProviderSecretDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: ProviderSecretDefinition) -> None:
        provider_id = definition.provider_id.strip().casefold()
        if not provider_id:
            raise ValueError("provider ID cannot be empty")
        normalized = ProviderSecretDefinition(
            provider_id=provider_id,
            secret_fields=frozenset(
                key for key in definition.secret_fields if isinstance(key, str) and key
            ),
            url_patterns=tuple(
                pattern.casefold()
                for pattern in definition.url_patterns
                if isinstance(pattern, str) and pattern
            ),
            order=definition.order,
        )
        with self._lock:
            self._providers[provider_id] = normalized

    def secret_keys(self, provider: str = "", base_url: str = "") -> frozenset[str]:
        provider_id = provider.strip().casefold()
        with self._lock:
            if not provider_id:
                provider_id = self._detect_by_url(base_url)
            definition = self._providers.get(provider_id)
            return definition.secret_fields if definition is not None else frozenset()

    def all_secret_keys(self) -> frozenset[str]:
        with self._lock:
            return frozenset(
                key
                for definition in self._providers.values()
                for key in definition.secret_fields
            )

    def _detect_by_url(self, base_url: str) -> str:
        lowered = base_url.casefold()
        matches: list[tuple[int, int, str]] = []
        for provider_id, definition in self._providers.items():
            for pattern in definition.url_patterns:
                if pattern in lowered:
                    matches.append((len(pattern), -definition.order, provider_id))
        if not matches:
            return ""
        # Go chooses the longest match, then lower provider order, then ID.
        best_length = max(item[0] for item in matches)
        best_order = max(item[1] for item in matches if item[0] == best_length)
        return min(
            item[2]
            for item in matches
            if item[0] == best_length and item[1] == best_order
        )


DEFAULT_PROVIDER_SECRET_REGISTRY = ProviderSecretRegistry(
    (
        ProviderSecretDefinition(
            provider.id,
            frozenset(
                field.key
                for field in provider.extra_fields
                if field.secret or field.type == "password"
            ),
            provider.url_patterns,
            order=provider.order,
        )
        for provider in list_providers()
        if any(
            field.secret or field.type == "password" for field in provider.extra_fields
        )
    )
)


def secret_extra_config_keys(
    provider: str = "",
    base_url: str = "",
    *,
    registry: ProviderSecretRegistry = DEFAULT_PROVIDER_SECRET_REGISTRY,
) -> frozenset[str]:
    """Return keys a provider marks secret or uses as password fields."""
    return registry.secret_keys(provider, base_url)


def all_secret_extra_config_keys(
    *, registry: ProviderSecretRegistry = DEFAULT_PROVIDER_SECRET_REGISTRY
) -> frozenset[str]:
    """Return every extra-config secret declared by a registered provider."""
    return registry.all_secret_keys()


__all__ = [
    "DEFAULT_PROVIDER_SECRET_REGISTRY",
    "ProviderSecretDefinition",
    "ProviderSecretRegistry",
    "all_secret_extra_config_keys",
    "secret_extra_config_keys",
]
