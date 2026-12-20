"""Tenant membership lifecycle rules and owner-preservation invariants."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Mapping, Protocol

from rag_agentic.application.repository.tenant_member import (
    TenantMembershipLastOwnerError,
    TenantMembershipRowNotFoundError,
)
from rag_agentic.application.tenant_membership import (
    TENANT_ROLES,
    TenantMembership,
    TenantMembershipRepository,
)

logger = logging.getLogger(__name__)
LIST_MEMBERS_DEFAULT_PAGE_SIZE = 20
LIST_MEMBERS_MAX_PAGE_SIZE = 100


class InvalidTenantRoleError(ValueError):
    """The requested role is not a supported tenant role."""


class MembershipAlreadyExistsError(ValueError):
    """A live membership already exists for this user and tenant."""


class APIKeyCannotAssignOwnerError(PermissionError):
    """A tenant API key cannot grant the durable owner role."""


class TenantMembershipNotFoundError(LookupError):
    """No live membership exists for the requested user and tenant."""


class LastActiveOwnerError(PermissionError):
    """The mutation would remove or demote the tenant's last active owner."""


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
    details: Mapping[str, str] | None = None


class TenantMembershipAuditSink(Protocol):
    """Write a membership audit event without controlling business success."""

    def log(self, event: TenantMembershipAuditEvent) -> None: ...


class TenantMembershipRemovalCleanup(Protocol):
    """Best-effort user and token cleanup after membership removal."""

    def cleanup_removed_membership(self, user_id: str, tenant_id: int) -> None: ...


class TenantMembershipService:
    """Create memberships while preserving Go service race semantics."""

    def __init__(
        self,
        repository: TenantMembershipRepository,
        audit_sink: TenantMembershipAuditSink | None = None,
        removal_cleanup: TenantMembershipRemovalCleanup | None = None,
    ) -> None:
        self._repository = repository
        self._audit_sink = audit_sink
        self._removal_cleanup = removal_cleanup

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

    def list_members_page(
        self, tenant_id: int, query: str, page: int, page_size: int
    ) -> tuple[list[TenantMembership], int]:
        if tenant_id < 0:
            raise ValueError("tenant id must be non-negative")
        query = query.strip()
        if page < 1:
            page = 1
        if page_size < 1:
            page_size = LIST_MEMBERS_DEFAULT_PAGE_SIZE
        if page_size > LIST_MEMBERS_MAX_PAGE_SIZE:
            page_size = LIST_MEMBERS_MAX_PAGE_SIZE

        total = self._repository.count_filtered_by_tenant(tenant_id, query)
        offset = (page - 1) * page_size
        members = self._repository.list_paged_by_tenant(
            tenant_id, query, offset, page_size
        )
        return members, total

    def update_role(
        self,
        user_id: str,
        tenant_id: int,
        new_role: str,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> None:
        if tenant_id < 0:
            raise ValueError("tenant id must be non-negative")
        if new_role not in TENANT_ROLES:
            raise InvalidTenantRoleError("invalid tenant role")
        if new_role == "owner" and actor is not None and actor.api_key_scoped:
            raise APIKeyCannotAssignOwnerError("API keys cannot assign the owner role")
        current = self._repository.get_membership(user_id, tenant_id)
        if current is None:
            raise TenantMembershipNotFoundError("tenant membership not found")
        if current.role == new_role:
            return

        try:
            if current.role == "owner" and new_role != "owner":
                self._repository.demote_owner_atomically(user_id, tenant_id, new_role)
            else:
                self._repository.update_role(user_id, tenant_id, new_role)
        except TenantMembershipLastOwnerError as exc:
            raise LastActiveOwnerError(
                "cannot demote or remove the last active owner of the tenant"
            ) from exc
        except TenantMembershipRowNotFoundError as exc:
            raise TenantMembershipNotFoundError("tenant membership not found") from exc

        self._emit_event(
            TenantMembershipAuditEvent(
                tenant_id=tenant_id,
                actor_user_id=actor.user_id if actor else "",
                actor_role=actor.role if actor else "",
                action="rbac.member_role_changed",
                target_user_id=user_id,
                details={"old_role": current.role, "new_role": new_role},
            )
        )

    def remove_member(
        self,
        user_id: str,
        tenant_id: int,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> None:
        if tenant_id < 0:
            raise ValueError("tenant id must be non-negative")
        current = self._repository.get_membership(user_id, tenant_id)
        if current is None:
            raise TenantMembershipNotFoundError("tenant membership not found")
        try:
            if current.role == "owner":
                self._repository.remove_owner_atomically(user_id, tenant_id)
            else:
                self._repository.soft_delete(user_id, tenant_id)
        except TenantMembershipLastOwnerError as exc:
            raise LastActiveOwnerError(
                "cannot demote or remove the last active owner of the tenant"
            ) from exc
        except TenantMembershipRowNotFoundError as exc:
            raise TenantMembershipNotFoundError("tenant membership not found") from exc

        action = "rbac.member_removed"
        if actor is not None and actor.user_id and actor.user_id == user_id:
            action = "rbac.member_left"
        self._emit_event(
            TenantMembershipAuditEvent(
                tenant_id=tenant_id,
                actor_user_id=actor.user_id if actor else "",
                actor_role=actor.role if actor else "",
                action=action,
                target_user_id=user_id,
            )
        )
        if self._removal_cleanup is not None:
            try:
                self._removal_cleanup.cleanup_removed_membership(user_id, tenant_id)
            except Exception:
                logger.exception(
                    "tenant membership cleanup failed tenant=%s user=%s",
                    tenant_id,
                    user_id,
                )

    def _emit_member_added(
        self, member: TenantMembership, actor: TenantMembershipActor | None
    ) -> None:
        self._emit_event(
            TenantMembershipAuditEvent(
                tenant_id=member.tenant_id,
                actor_user_id=actor.user_id if actor else "",
                actor_role=actor.role if actor else "",
                action="rbac.member_added",
                target_user_id=member.user_id,
            )
        )

    def _emit_event(self, event: TenantMembershipAuditEvent) -> None:
        if self._audit_sink is None:
            return
        try:
            self._audit_sink.log(event)
        except Exception:
            logger.exception(
                "tenant membership audit write failed tenant=%s user=%s",
                event.tenant_id,
                event.target_user_id,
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
    "LIST_MEMBERS_DEFAULT_PAGE_SIZE",
    "LIST_MEMBERS_MAX_PAGE_SIZE",
    "LastActiveOwnerError",
    "MembershipAlreadyExistsError",
    "TenantMembershipActor",
    "TenantMembershipAuditEvent",
    "TenantMembershipAuditSink",
    "TenantMembershipNotFoundError",
    "TenantMembershipRemovalCleanup",
    "TenantMembershipService",
]
