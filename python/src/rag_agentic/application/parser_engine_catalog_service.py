"""Application service for listing and checking parser engine availability."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Protocol, Sequence
from urllib.parse import urlsplit

from rag_agentic.models.parser_engine import (
    ParserEngineConfig,
    ParserEngineInfo,
    local_parser_engine_catalog,
    merge_parser_engine_catalog,
    merge_parser_engine_config_for_update,
)

logger = logging.getLogger(__name__)


class ParserEngineReader(Protocol):
    def list_engines(self, overrides: dict[str, str]) -> Sequence[Any]: ...


@dataclass(frozen=True, slots=True)
class ParserEngineTenantSettings:
    parser_engine_config: ParserEngineConfig | None = None
    weknoracloud_app_id: str = ""


class ParserEngineTenantSettingsProvider(Protocol):
    def get_parser_engine_settings(self, tenant_id: int) -> ParserEngineTenantSettings: ...


@dataclass(frozen=True, slots=True)
class ParserEngineReaderConnection:
    reader: ParserEngineReader | None
    connected: bool
    address: str = ""
    transport: str = ""


class ParserEngineReaderResolver(Protocol):
    def resolve(
        self, tenant_id: int, overrides: dict[str, str]
    ) -> ParserEngineReaderConnection: ...


class ParserEngineCatalogService:
    """Build the same tenant-scoped payload as Go's system parser handlers."""

    def __init__(
        self,
        tenant_settings: ParserEngineTenantSettingsProvider,
        reader_resolver: ParserEngineReaderResolver,
        *,
        anydoc_available: bool = False,
        anydoc_unavailable_reason: str | None = None,
    ) -> None:
        self._tenant_settings = tenant_settings
        self._reader_resolver = reader_resolver
        self._anydoc_available = anydoc_available
        self._anydoc_unavailable_reason = anydoc_unavailable_reason

    def list_parser_engines(self, tenant_id: int) -> dict[str, Any]:
        settings = self._tenant_settings.get_parser_engine_settings(tenant_id)
        overrides = self._overrides(settings, settings.parser_engine_config)
        return self._catalog_response(tenant_id, overrides)

    def check_parser_engines(
        self, tenant_id: int, incoming: ParserEngineConfig
    ) -> dict[str, Any]:
        settings = self._tenant_settings.get_parser_engine_settings(tenant_id)
        effective = merge_parser_engine_config_for_update(
            incoming, settings.parser_engine_config
        )
        overrides = self._overrides(settings, effective)
        return self._catalog_response(tenant_id, overrides)

    def _catalog_response(
        self, tenant_id: int, overrides: dict[str, str]
    ) -> dict[str, Any]:
        connection = self._reader_resolver.resolve(tenant_id, overrides)
        connected = bool(connection.connected)
        remote_engines: Sequence[Any] = ()
        if connected and connection.reader is not None:
            try:
                remote_engines = connection.reader.list_engines(overrides)
            except Exception:
                # Remote clients may include credentials in exception text;
                # keep the best-effort failure observable without logging it.
                logger.warning("failed to fetch remote parser engines")
        local = local_parser_engine_catalog(
            connected,
            overrides,
            anydoc_available=self._anydoc_available,
            **(
                {"anydoc_unavailable_reason": self._anydoc_unavailable_reason}
                if self._anydoc_unavailable_reason is not None
                else {}
            ),
        )
        engines = merge_parser_engine_catalog(local, remote_engines)
        return {
            "code": 0,
            "msg": "success",
            "data": [_engine_to_wire(engine) for engine in engines],
            "docreader_addr": redact_docreader_address(connection.address),
            "docreader_transport": (
                connection.transport or transport_from_docreader_address(connection.address)
            ),
            "connected": connected,
        }

    @staticmethod
    def _overrides(
        settings: ParserEngineTenantSettings,
        config: ParserEngineConfig | None,
    ) -> dict[str, str]:
        overrides = config.to_overrides_map() if config is not None else None
        result = dict(overrides or {})
        if settings.weknoracloud_app_id:
            result["weknoracloud_app_id"] = settings.weknoracloud_app_id
        return result


def _engine_to_wire(engine: ParserEngineInfo) -> dict[str, Any]:
    """Use Go's default exported-field JSON names for response compatibility."""
    return {
        "Name": engine.name,
        "Description": engine.description,
        "FileTypes": list(engine.file_types),
        "Available": engine.available,
        "UnavailableReason": engine.unavailable_reason,
    }


def redact_docreader_address(address: str) -> str:
    """Match Go RedactDocReaderAddr before returning or logging an address."""
    address = address.strip()
    if not address:
        return ""
    if "://" in address:
        try:
            parsed = urlsplit(address)
            if parsed.netloc:
                host = parsed.netloc.rsplit("@", 1)[-1]
                return f"{parsed.scheme.lower()}://{host}"
        except ValueError:
            pass
    if "@" in address:
        address = address.rsplit("@", 1)[1]
    for separator in "/?#":
        if separator in address:
            address = address.split(separator, 1)[0]
    return address


def transport_from_docreader_address(address: str) -> str:
    return "https" if address.strip().lower().startswith("https://") else "http"


__all__ = [
    "ParserEngineCatalogService",
    "ParserEngineReaderConnection",
    "ParserEngineTenantSettings",
    "redact_docreader_address",
    "transport_from_docreader_address",
]
