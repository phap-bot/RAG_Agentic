"""Tenant membership contract used by authenticated application boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

TENANT_ROLES = frozenset({"owner", "admin", "contributor", "viewer"})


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


class TenantMembershipLookup(Protocol):
    """Read one live membership for an authorization decision."""

    def get_membership(
        self, user_id: str, tenant_id: int
    ) -> TenantMembership | None: ...


class TenantMembershipRepository(TenantMembershipLookup, Protocol):
    """Read and create live tenant memberships."""

    def create_membership(
        self,
        user_id: str,
        tenant_id: int,
        role: str,
        status: str,
        invited_by: str | None,
        joined_at: datetime,
    ) -> TenantMembership: ...

    def list_by_user(self, user_id: str) -> list[TenantMembership]: ...

    def list_by_tenant(self, tenant_id: int) -> list[TenantMembership]: ...

    def has_any_active_members(self, tenant_id: int) -> bool: ...

    def update_role(self, user_id: str, tenant_id: int, role: str) -> None: ...

    def soft_delete(self, user_id: str, tenant_id: int) -> None: ...

    def demote_owner_atomically(
        self, user_id: str, tenant_id: int, new_role: str
    ) -> None: ...

    def remove_owner_atomically(self, user_id: str, tenant_id: int) -> None: ...

    def count_filtered_by_tenant(self, tenant_id: int, search: str) -> int: ...

    def list_paged_by_tenant(
        self, tenant_id: int, search: str, offset: int, limit: int
    ) -> list[TenantMembership]: ...


__all__ = [
    "TENANT_ROLES",
    "TenantMembership",
    "TenantMembershipLookup",
    "TenantMembershipRepository",
]
