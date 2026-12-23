"""Resolve the filesystem capability exposed by a session's sandbox."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rag_agentic.application.session_turn_lease import SessionSandboxResolver


def session_sandbox_file_store(manager: Any) -> Any | None:
    """Return a manager's advertised session file store, or ``None``.

    A directly supplied store is accepted for small adapters and tests. A
    manager must explicitly advertise ``session_file_store``; process-wide
    default managers are never consulted here.
    """
    if manager is None:
        return None
    accessor = getattr(manager, "session_file_store", None)
    if callable(accessor):
        return accessor()
    if accessor is not None:
        return accessor
    if all(
        callable(getattr(manager, method, None))
        for method in (
            "list_session_files",
            "write_session_input_file",
            "remove_session_input_path",
        )
    ):
        return manager
    return None


def resolve_session_sandbox_file_store(
    resolver: SessionSandboxResolver,
    context: Any,
    tenant_id: int,
    session_id: str,
    config_id: str,
) -> Any | None:
    """Resolve the per-session manager before extracting its capability.

    Resolver errors are wrapped with the session identity, matching the Go
    staging service's error context. A manager without a file-store capability
    is an ordinary unsupported-backend result and returns ``None``.
    """
    try:
        manager = resolver.resolve_for_session(context, tenant_id, session_id, config_id)
    except Exception as exc:
        raise RuntimeError(f"resolve sandbox config for session {session_id}") from exc
    return session_sandbox_file_store(manager)


def session_attachment_store_resolver(
    resolver: SessionSandboxResolver,
) -> Callable[[Any, int, str, str], Any | None]:
    """Bind a manager resolver to the callback used by attachment staging."""
    def resolve(context: Any, tenant_id: int, session_id: str, config_id: str):
        return resolve_session_sandbox_file_store(
            resolver, context, tenant_id, session_id, config_id
        )

    return resolve


__all__ = [
    "resolve_session_sandbox_file_store",
    "session_attachment_store_resolver",
    "session_sandbox_file_store",
]
