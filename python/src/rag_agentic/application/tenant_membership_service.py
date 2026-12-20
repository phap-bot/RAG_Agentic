"""Tenant membership creation and owner-bootstrap invariants."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Protocol

from rag_agentic.application.tenant_membership import (
    TENANT_ROLES,
    TenantMembership,
    TenantMembershipRepository,
)

logger = logging.getLogger(__name__)


class InvalidTenantRoleError(ValueError):
    """The requested role is not a supported tenant role."""


class MembershipAlreadyExistsError(ValueError):
    """A live membership already exists for this user and tenant."""


class APIKeyCannotAssignOwnerError(PermissionError):
    """A tenant API key cannot grant the durable owner role."""


@dataclass(frozen=True, slots=True)
class TenantMembershipActor:
    user_id: str = ""
    role: str = ""
    api_key_scoped: bool = False


@dataclass(frozen=True, slots=True)
class TenantMembershipAuditEvent:
    tenant_id: int
    actor_user_id: str
    actor_role: str
    action: str
    target_user_id: str
    outcome: str = "success"


class TenantMembershipAuditSink(Protocol):
    """Write a membership audit event without controlling business success."""

    def log(self, event: TenantMembershipAuditEvent) -> None: ...


class TenantMembershipService:
    """Create memberships while preserving Go service race semantics."""

    def __init__(
        self,
        repository: TenantMembershipRepository,
        audit_sink: TenantMembershipAuditSink | None = None,
    ) -> None:
        self._repository = repository
        self._audit_sink = audit_sink

    def add_member(
        self,
        user_id: str,
        tenant_id: int,
        role: str,
        invited_by: str | None = None,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> TenantMembership:
        if tenant_id < 0:
            raise ValueError("tenant id must be non-negative")
        if role not in TENANT_ROLES:
            raise InvalidTenantRoleError("invalid tenant role")
        if role == "owner" and actor is not None and actor.api_key_scoped:
            raise APIKeyCannotAssignOwnerError("API keys cannot assign the owner role")
        if self._repository.get_membership(user_id, tenant_id) is not None:
            raise MembershipAlreadyExistsError("tenant membership already exists")

        joined_at = datetime.now(timezone.utc)
        try:
            member = self._repository.create_membership(
                user_id, tenant_id, role, "active", invited_by, joined_at
            )
        except Exception as exc:
            if _is_duplicate_membership_error(exc):
                raise MembershipAlreadyExistsError(
                    "tenant membership already exists"
                ) from exc
            raise

        self._emit_member_added(member, actor)
        return member

    def ensure_owner(self, user_id: str, tenant_id: int) -> TenantMembership:
        if tenant_id < 0:
            raise ValueError("tenant id must be non-negative")
        existing = self._repository.get_membership(user_id, tenant_id)
        if existing is not None:
            return existing

        joined_at = datetime.now(timezone.utc)
        try:
            member = self._repository.create_membership(
                user_id, tenant_id, "owner", "active", None, joined_at
            )
            logger.info(
                "Bootstrapped owner membership for user=%s tenant=%s",
                user_id,
                tenant_id,
            )
            return member
        except Exception as exc:
            if _is_duplicate_membership_error(exc):
                try:
                    winner = self._repository.get_membership(user_id, tenant_id)
                except Exception:
                    winner = None
                if winner is not None:
                    logger.info(
                        "EnsureOwner lost insert race for user=%s tenant=%s; returning winning role=%s",
                        user_id,
                        tenant_id,
                        winner.role,
                    )
                    return winner
            raise

    def _emit_member_added(
        self, member: TenantMembership, actor: TenantMembershipActor | None
    ) -> None:
        if self._audit_sink is None:
            return
        event = TenantMembershipAuditEvent(
            tenant_id=member.tenant_id,
            actor_user_id=actor.user_id if actor else "",
            actor_role=actor.role if actor else "",
            action="rbac.member_added",
            target_user_id=member.user_id,
        )
        try:
            self._audit_sink.log(event)
        except Exception:
            logger.exception(
                "tenant membership audit write failed tenant=%s user=%s",
                member.tenant_id,
                member.user_id,
            )


def _is_duplicate_membership_error(error: BaseException) -> bool:
    current: BaseException | None = error
    while current is not None:
        message = str(current).lower()
        if "duplicate" in message or "unique constraint" in message:
            return True
        original = getattr(current, "orig", None)
        if original is not None and original is not current:
            original_message = str(original).lower()
            if (
                "duplicate" in original_message
                or "unique constraint" in original_message
            ):
                return True
        current = current.__cause__ or current.__context__
    return False


__all__ = [
    "APIKeyCannotAssignOwnerError",
    "InvalidTenantRoleError",
    "MembershipAlreadyExistsError",
    "TenantMembershipActor",
    "TenantMembershipAuditEvent",
    "TenantMembershipAuditSink",
    "TenantMembershipService",
]
