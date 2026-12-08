"""Merge local and remote parser-engine metadata."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .domain_reader import ParserEngineInfo


def _engine_info(value: ParserEngineInfo | Mapping[str, Any]) -> ParserEngineInfo:
    if isinstance(value, ParserEngineInfo):
        return value
    return ParserEngineInfo(
        name=str(value.get("name", "")),
        description=str(value.get("description", "")),
        file_types=[str(file_type) for file_type in value.get("file_types", [])],
        available=bool(value.get("available", True)),
        unavailable_reason=str(value.get("unavailable_reason", "")),
    )


def merge_engine_catalog(
    local: Iterable[ParserEngineInfo | Mapping[str, Any]],
    remote: Iterable[ParserEngineInfo | Mapping[str, Any]],
) -> list[ParserEngineInfo]:
    """Apply the Go engine-registry merge rules to engine metadata.

    Local registrations retain availability checks.  A matching remote engine
    is authoritative for non-empty description/file types; remote-only
    engines are appended in wire order.
    """

    local_engines = [_engine_info(engine) for engine in local]
    remote_engines = [_engine_info(engine) for engine in remote]
    remote_by_name = {engine.name: engine for engine in remote_engines}

    result: list[ParserEngineInfo] = []
    seen: set[str] = set()
    for engine in local_engines:
        seen.add(engine.name)
        remote_engine = remote_by_name.get(engine.name)
        if remote_engine is None:
            result.append(engine)
            continue
        result.append(
            ParserEngineInfo(
                name=engine.name,
                description=remote_engine.description or engine.description,
                file_types=remote_engine.file_types or list(engine.file_types),
                available=engine.available,
                unavailable_reason=engine.unavailable_reason,
            )
        )

    for engine in remote_engines:
        if engine.name not in seen:
            result.append(engine)
            seen.add(engine.name)
    return result
