"""Tenant membership contract used by authenticated application boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True, slots=True)
class TenantMembership:
    """One non-deleted user-to-tenant role assignment."""

    id: int
    user_id: str
    tenant_id: int
    role: str
    status: str
    invited_by: str | None
    joined_at: datetime
    created_at: datetime
    updated_at: datetime


class TenantMembershipRepository(Protocol):
    """Read live tenant memberships without changing their lifecycle state."""

    def get_membership(
        self, user_id: str, tenant_id: int
    ) -> TenantMembership | None: ...

    def list_by_user(self, user_id: str) -> list[TenantMembership]: ...

    def list_by_tenant(self, tenant_id: int) -> list[TenantMembership]: ...

    def has_any_active_members(self, tenant_id: int) -> bool: ...


__all__ = ["TenantMembership", "TenantMembershipRepository"]
