"""Host boundary for running a validated operation as an authenticated user.

The Go implementation dispatches into its own authenticated HTTP router. A
Python host must provide an equivalent adapter; this contract intentionally
does not include a generic unauthenticated HTTP fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from threading import Event
from typing import Protocol

from rag_agentic.operations.request import Call


@dataclass(frozen=True)
class OperationIdentity:
    """Verified signed-in user identity attached to one operation call."""

    user_id: str
    tenant_id: int
    language: str = ""
    session_id: str = ""
    operation_id: str = ""
    acting_via: str = ""
    verified_web_user: bool = False
    api_key_scoped: bool = False
    synthetic_user: bool = False

    def for_operation(self, operation_id: str, session_id: str = "", acting_via: str = "") -> OperationIdentity:
        return replace(
            self,
            operation_id=operation_id,
            session_id=session_id or self.session_id,
            acting_via=acting_via,
        )

    def validate(self) -> None:
        if (
            not self.verified_web_user
            or self.api_key_scoped
            or self.synthetic_user
            or not self.user_id
            or self.tenant_id <= 0
        ):
            raise ValueError("operations require an authenticated signed-in web user")


@dataclass(frozen=True)
class DispatchResponse:
    status: int
    body: bytes = b""


class OperationDispatcher(Protocol):
    """Execute a request through the host's normal authorization path."""

    def dispatch(
        self,
        identity: OperationIdentity,
        call: Call,
        *,
        cancellation_event: Event | None = None,
    ) -> DispatchResponse: ...
