"""Tenant membership contract used by authenticated application boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class TenantMembership:
    """One non-deleted user-to-tenant role assignment."""

    user_id: str
    tenant_id: int
    role: str
    status: str


class TenantMembershipLookup(Protocol):
    """Read one tenant membership without changing its lifecycle state."""

    def get_membership(self, user_id: str, tenant_id: int) -> TenantMembership | None: ...


__all__ = ["TenantMembership", "TenantMembershipLookup"]
