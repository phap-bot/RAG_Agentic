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
    """Persistence methods used by the direct invitation creation unit."""

    def create(self, invitation: TenantInvitation) -> None: ...


class TenantInvitationMemberLookup(Protocol):
    """Read active tenant membership before sending an invitation."""

    def get_membership(
        self, user_id: str, tenant_id: int
    ) -> TenantMembership | None: ...


class PendingInvitationExistsError(ValueError):
    """A pending invitation already exists for this tenant and user."""


class AlreadyActiveTenantMemberError(ValueError):
    """The invitee is already an active tenant member."""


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
    "TenantInvitationRepository",
]
