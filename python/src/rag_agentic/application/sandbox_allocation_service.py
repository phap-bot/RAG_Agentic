"""Choose and persist the first sandbox placement for a session."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
from typing import Any, Protocol

from rag_agentic.application.repository.sandbox_allocation import (
    AssignmentIntegrityError,
    PersistedAssignment,
    PlacementConflictError,
    PlacementPin,
    SandboxAllocationRepository,
    SessionRetiredError,
)
from rag_agentic.sandbox.allocation import (
    Assignment,
    AuthSource,
    DecideInput,
    Decision,
    FallbackReason,
    Mode,
    Owner,
    OwnerKind,
    Purpose,
    UserMachine,
    decide,
    parse_mode,
    user_mode_available,
)


logger = logging.getLogger(__name__)
GLOBAL_DEFAULT_CONFIG_ID = "-"
API_EXTERNAL_USER_PREFIX = "api_external_user:"
SKILL_MAINTENANCE_MARKER = "skill_maintenance:"
PLACE_ATTEMPTS = 3


class SessionReader(Protocol):
    def get_by_id(self, tenant_id: int, session_id: str) -> Any | None: ...


class SandboxConfigReader(Protocol):
    def get_by_id(self, tenant_id: int, config_id: str) -> Any | None: ...


@dataclass(frozen=True, slots=True)
class PlaceRequest:
    session_tenant_id: int
    session_id: str
    config_tenant_id: int
    config_id: str
    purpose: Purpose = Purpose.CHAT


class SandboxSessionDeletedError(RuntimeError):
    pass


class SharedMachineUnregisteredError(RuntimeError):
    pass


class SandboxAllocationService:
    """Coordinate domain decisions with the atomic placement repository."""

    def __init__(
        self,
        repository: SandboxAllocationRepository,
        configs: SandboxConfigReader | None,
        sessions: SessionReader,
        namespace: str,
        *,
        user_mode_is_available: Callable[[], bool] = user_mode_available,
    ) -> None:
        self._repository = repository
        self._configs = configs
        self._sessions = sessions
        self._namespace = namespace
        self._user_mode_is_available = user_mode_is_available

    def place(self, request: PlaceRequest) -> Assignment:
        assignment, _ = self.place_with_reason(request)
        return assignment

    def place_with_reason(self, request: PlaceRequest) -> tuple[Assignment, FallbackReason]:
        for _ in range(PLACE_ATTEMPTS):
            existing, found = self.lookup(request.session_id)
            if found:
                if existing.released:
                    raise SandboxSessionDeletedError(
                        f"sandboxalloc: session {request.session_id} is being deleted"
                    )
                return existing, FallbackReason.NONE

            session = self._sessions.get_by_id(request.session_tenant_id, request.session_id)
            if session is None:
                raise LookupError(f"sandboxalloc: session {request.session_id} not found")
            pin = PlacementPin(
                str(_value(session, "sandbox_config_id", "") or ""),
                int(_value(session, "sandbox_config_tenant_id", 0) or 0),
            )
            assignment, reason = self._decide(request, session, pin)
            machine = assignment.machine if assignment.is_user else None
            digest = machine.digest(self._namespace) if machine is not None else ""
            row = PersistedAssignment(
                session_id=assignment.session_id,
                config_tenant_id=assignment.config_tenant_id,
                config_id=assignment.config_id,
                machine_digest=digest,
                released_at=assignment.released_at,
            )
            try:
                winner = self._repository.claim_placement(row, machine, pin)
            except PlacementConflictError:
                continue
            except SessionRetiredError as exc:
                raise SandboxSessionDeletedError(
                    f"sandboxalloc: session {request.session_id} is being deleted"
                ) from exc
            except Exception as exc:
                raise RuntimeError("sandboxalloc: record placement") from exc

            if (
                winner.config_tenant_id != row.config_tenant_id
                or winner.config_id != row.config_id
                or winner.machine_digest != row.machine_digest
                or winner.released
            ):
                stored, found = self.lookup(request.session_id)
                return (stored if found else Assignment("", 0, "")), FallbackReason.NONE
            return assignment, reason
        raise RuntimeError(
            f"sandboxalloc: placement of {request.session_id} kept conflicting"
        )

    def lookup(self, session_id: str) -> tuple[Assignment, bool]:
        if not session_id.strip():
            return Assignment("", 0, ""), False
        try:
            row = self._repository.get_assignment(session_id)
        except Exception as exc:
            raise RuntimeError(f"sandboxalloc: read assignment {session_id}") from exc
        if row is None or row.is_tombstone:
            return Assignment("", 0, ""), False
        machine = UserMachine()
        if row.machine_digest:
            try:
                machine = self._repository.get_user_machine(row.machine_digest)
            except Exception as exc:
                raise RuntimeError(f"sandboxalloc: read machine of {session_id}") from exc
            if machine is None:
                raise SharedMachineUnregisteredError(
                    f"sandboxalloc: shared machine is not registered: session {session_id}"
                )
        return (
            Assignment(
                session_id=row.session_id,
                config_tenant_id=row.config_tenant_id,
                config_id=row.config_id,
                machine=machine,
                released_at=row.released_at,
            ),
            True,
        )

    def _decide(
        self, request: PlaceRequest, session: Any, pin: PlacementPin
    ) -> tuple[Assignment, FallbackReason]:
        purpose = request.purpose or Purpose.CHAT
        description = str(_value(session, "description", "") or "")
        if description.startswith(SKILL_MAINTENANCE_MARKER):
            purpose = Purpose.MAINTENANCE

        config_id = request.config_id
        config_tenant = request.config_tenant_id
        if pin.config_id != "":
            config_id = pin.config_id
            if pin.tenant_id != 0:
                config_tenant = pin.tenant_id
            elif request.config_id != pin.config_id:
                config_tenant = 0
        if config_tenant == 0:
            config_tenant = int(_value(session, "tenant_id", 0) or 0)
        if not config_id.strip():
            config_id = GLOBAL_DEFAULT_CONFIG_ID

        legacy = pin.config_id != "" or _has_unconsumed_fork_bootstrap(session)
        if not legacy:
            try:
                legacy = self._repository.has_sandbox_checkpoint(
                    str(_value(session, "id", request.session_id))
                )
            except Exception as exc:
                raise RuntimeError(
                    f"sandboxalloc: check history of {_value(session, 'id', request.session_id)}"
                ) from exc

        if legacy:
            decision = Decision(Mode.SESSION, FallbackReason.LEGACY_SESSION_SANDBOX)
        else:
            mode = self._config_mode(config_tenant, config_id)
            decision = decide(
                DecideInput(
                    config_mode=mode,
                    purpose=purpose,
                    owner=_owner_from_session(session),
                    session_id=str(_value(session, "id", request.session_id)),
                    user_mode_available=self._user_mode_is_available(),
                )
            )

        session_id = str(_value(session, "id", request.session_id))
        assignment = Assignment(session_id, config_tenant, config_id)
        if decision.mode == Mode.USER:
            machine = UserMachine(
                owner_tenant_id=int(_value(session, "tenant_id", 0) or 0),
                owner_id=str(_value(session, "user_id", "") or ""),
                config_tenant_id=config_tenant,
                config_id=config_id,
            )
            try:
                machine.validate()
            except ValueError as exc:
                raise ValueError(f"sandboxalloc: {exc}") from exc
            assignment = Assignment(session_id, config_tenant, config_id, machine)
        return assignment, decision.reason

    def _config_mode(self, tenant_id: int, config_id: str) -> Mode:
        if (
            self._configs is None
            or not config_id
            or config_id == GLOBAL_DEFAULT_CONFIG_ID
        ):
            return Mode.SESSION
        try:
            entity = self._configs.get_by_id(tenant_id, config_id)
        except Exception as exc:
            raise RuntimeError(
                f"sandboxalloc: read config {tenant_id}/{config_id}"
            ) from exc
        if entity is None:
            return Mode.SESSION
        config = _value(entity, "config", None)
        if config is None:
            return Mode.SESSION
        raw_mode = str(_value(config, "allocation_mode", "") or "")
        try:
            return parse_mode(raw_mode)
        except ValueError:
            return Mode.SESSION


def _owner_from_session(session: Any) -> Owner:
    raw_source = str(_value(session, "owner_auth_source", "") or "").strip()
    try:
        source = AuthSource(raw_source) if raw_source else AuthSource.UNKNOWN
    except ValueError:
        source = AuthSource.UNKNOWN
    user_id = str(_value(session, "user_id", "") or "")
    normalized_id = user_id.strip()
    kind = OwnerKind.UNKNOWN
    if source == AuthSource.WEB and normalized_id and ":" not in normalized_id:
        kind = OwnerKind.WEB_USER
    elif source in {AuthSource.API_DIRECT_HEADER, AuthSource.API_SIGNED_TOKEN}:
        if normalized_id.startswith(API_EXTERNAL_USER_PREFIX):
            kind = OwnerKind.API_EXTERNAL_USER
    elif source == AuthSource.API_TENANT_KEY:
        kind = OwnerKind.API_TENANT_KEY
    elif source == AuthSource.API_PLATFORM_KEY:
        kind = OwnerKind.API_PLATFORM_KEY
    elif source == AuthSource.MCP_ENDPOINT:
        kind = OwnerKind.MCP_ENDPOINT
    elif source == AuthSource.EMBED:
        kind = OwnerKind.EMBED
    elif source == AuthSource.IM:
        kind = OwnerKind.IM
    return Owner(
        tenant_id=int(_value(session, "tenant_id", 0) or 0),
        id=user_id,
        kind=kind,
        source=source,
    )


def _has_unconsumed_fork_bootstrap(session: Any) -> bool:
    bootstrap = _value(session, "fork_bootstrap", None)
    if bootstrap is None:
        return False
    consumed_at = _value(bootstrap, "consumed_at", None)
    if consumed_at is not None:
        return False
    consumed = _value(bootstrap, "consumed", None)
    return not bool(consumed)


def _value(value: Any, key: str, default: Any) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


__all__ = [
    "PlaceRequest",
    "SandboxAllocationService",
    "SandboxSessionDeletedError",
    "SharedMachineUnregisteredError",
]
