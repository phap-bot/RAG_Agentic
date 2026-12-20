"""Tenant invitation state and persistence boundary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from rag_agentic.application.tenant_membership import TenantMembership

INVITATION_PENDING = "pending"
INVITATION_ACCEPTED = "accepted"
INVITATION_DECLINED = "declined"
INVITATION_REVOKED = "revoked"
INVITATION_EXPIRED = "expired"


@dataclass(slots=True)
class TenantInvitation:
    """One per-user invitation, pending until the invitee responds."""

    tenant_id: int
    invitee_user_id: str
    role: str
    status: str
    invited_by: str | None
    message: str
    expires_at: datetime
    id: int = 0
    token: str = ""
    responded_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    accepted_count: int = 0

    def is_terminal(self) -> bool:
        return self.status in {
            INVITATION_ACCEPTED,
            INVITATION_DECLINED,
            INVITATION_REVOKED,
            INVITATION_EXPIRED,
        }

    def is_expired(self, at: datetime) -> bool:
        return bool(self.expires_at and self.expires_at < at)


class TenantInvitationRepository(Protocol):
    """Persistence methods used by invitation lifecycle operations."""

    def create(self, invitation: TenantInvitation) -> None: ...

    def get_by_id(self, invitation_id: int) -> TenantInvitation | None: ...

    def get_pending_by_pair(
        self, tenant_id: int, invitee_user_id: str
    ) -> TenantInvitation | None: ...

    def get_active_by_token(self, token: str) -> TenantInvitation | None: ...

    def list_by_tenant(
        self, tenant_id: int, include_terminal: bool
    ) -> list[TenantInvitation]: ...

    def count_by_tenant_list(self, tenant_id: int, include_terminal: bool) -> int: ...

    def list_by_tenant_page(
        self, tenant_id: int, include_terminal: bool, offset: int, limit: int
    ) -> list[TenantInvitation]: ...

    def list_by_invitee(
        self, invitee_user_id: str, include_terminal: bool
    ) -> list[TenantInvitation]: ...

    def count_pending_by_invitee(self, invitee_user_id: str) -> int: ...

    def mark_status_if_pending(
        self, invitation_id: int, status: str, responded_at: datetime
    ) -> None: ...

    def sweep_expired(self, now: datetime) -> int: ...

    def increment_accepted_count(self, invitation_id: int) -> None: ...


class TenantInvitationMemberLookup(Protocol):
    """Read active tenant membership before sending an invitation."""

    def get_membership(
        self, user_id: str, tenant_id: int
    ) -> TenantMembership | None: ...

    def add_member(
        self,
        user_id: str,
        tenant_id: int,
        role: str,
        invited_by: str | None = None,
        *,
        actor: object | None = None,
    ) -> TenantMembership: ...


class PendingInvitationExistsError(ValueError):
    """A pending invitation already exists for this tenant and user."""


class AlreadyActiveTenantMemberError(ValueError):
    """The invitee is already an active tenant member."""


class TenantInvitationNotFoundError(LookupError):
    """No invitation row matches the requested ID."""


class TenantInvitationNotPendingError(ValueError):
    """The invitation is already in a terminal state."""


class TenantInvitationExpiredError(ValueError):
    """The invitation passed its expiry time before the action."""


class TenantInvitationForbiddenError(PermissionError):
    """The caller is not the invitee allowed to act on the invitation."""


class TenantInvitationTokenInvalidError(PermissionError):
    """The share token is unknown, expired, or revoked."""


__all__ = [
    "INVITATION_ACCEPTED",
    "INVITATION_DECLINED",
    "INVITATION_EXPIRED",
    "INVITATION_PENDING",
    "INVITATION_REVOKED",
    "AlreadyActiveTenantMemberError",
    "PendingInvitationExistsError",
    "TenantInvitation",
    "TenantInvitationMemberLookup",
    "TenantInvitationExpiredError",
    "TenantInvitationForbiddenError",
    "TenantInvitationNotFoundError",
    "TenantInvitationNotPendingError",
    "TenantInvitationRepository",
    "TenantInvitationTokenInvalidError",
]
