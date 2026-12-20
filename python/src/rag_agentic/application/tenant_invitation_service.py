"""Tenant invitation creation rules and best-effort audit emission."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import os
import re
import secrets
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from rag_agentic.application.tenant_invitation import (
    INVITATION_ACCEPTED,
    INVITATION_DECLINED,
    INVITATION_PENDING,
    INVITATION_REVOKED,
    AlreadyActiveTenantMemberError,
    TenantInvitationExpiredError,
    TenantInvitationForbiddenError,
    TenantInvitationNotFoundError,
    TenantInvitationNotPendingError,
    TenantInvitationTokenInvalidError,
    TenantInvitation,
    TenantInvitationMemberLookup,
    TenantInvitationRepository,
)
from rag_agentic.application.tenant_membership import TENANT_ROLES
from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    MembershipAlreadyExistsError,
    TenantMembershipActor,
)

logger = logging.getLogger(__name__)
DEFAULT_INVITATION_TTL = timedelta(days=7)
DEFAULT_INVITATION_PAGE_SIZE = 20
MAX_INVITATION_PAGE_SIZE = 100
_GO_DURATION_PART = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(ns|us|µs|μs|ms|s|m|h)")
_DURATION_NS = {
    "ns": 1,
    "us": 1_000,
    "µs": 1_000,
    "μs": 1_000,
    "ms": 1_000_000,
    "s": 1_000_000_000,
    "m": 60_000_000_000,
    "h": 3_600_000_000_000,
}
_MAX_DURATION_NS = (1 << 63) - 1


class TenantInvitationAuditSink(Protocol):
    def log(self, event: TenantInvitationAuditEvent) -> None: ...


@dataclass(frozen=True, slots=True)
class TenantInvitationAuditEvent:
    tenant_id: int
    actor_user_id: str
    actor_role: str
    action: str
    target_type: str
    target_id: str
    target_user_id: str
    outcome: str
    details: Mapping[str, object]


def _parse_go_duration(raw: str) -> timedelta | None:
    if not raw:
        return None
    if raw[0] in "+-":
        sign, raw = raw[0], raw[1:]
    else:
        sign = "+"
    if not raw:
        return None
    offset = 0
    total_ns = 0.0
    for match in _GO_DURATION_PART.finditer(raw):
        if match.start() != offset:
            return None
        total_ns += float(match.group(1)) * _DURATION_NS[match.group(2)]
        offset = match.end()
    if (
        offset != len(raw)
        or sign == "-"
        or total_ns <= 0
        or total_ns > _MAX_DURATION_NS
    ):
        return None
    return timedelta(microseconds=total_ns / 1000)


def invitation_ttl(raw: str | None = None) -> timedelta:
    """Resolve the Go-compatible environment TTL, falling back to seven days."""
    if raw is None:
        raw = os.environ.get("WEKNORA_INVITATION_TTL", "")
    if not raw:
        return DEFAULT_INVITATION_TTL
    parsed = _parse_go_duration(raw)
    if parsed is not None:
        return parsed
    if re.fullmatch(r"[+-]?[0-9]+", raw):
        seconds = int(raw)
        if 0 < seconds <= _MAX_DURATION_NS // 1_000_000_000:
            return timedelta(seconds=seconds)
    return DEFAULT_INVITATION_TTL


class TenantInvitationService:
    """Create direct invitations while preserving Go lifecycle rules."""

    def __init__(
        self,
        repository: TenantInvitationRepository,
        member_lookup: TenantInvitationMemberLookup,
        audit_sink: TenantInvitationAuditSink | None = None,
        *,
        now: Callable[[], datetime] | None = None,
        ttl_provider: Callable[[], timedelta] = invitation_ttl,
    ) -> None:
        self._repository = repository
        self._member_lookup = member_lookup
        self._audit_sink = audit_sink
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._ttl_provider = ttl_provider

    def create(
        self,
        tenant_id: int,
        invitee_user_id: str,
        role: str,
        invited_by: str | None = None,
        message: str = "",
        *,
        actor: TenantMembershipActor | None = None,
    ) -> TenantInvitation:
        if role not in TENANT_ROLES:
            raise InvalidTenantRoleError("invalid tenant role")
        if role == "owner" and actor is not None and actor.api_key_scoped:
            raise APIKeyCannotAssignOwnerError("API keys cannot assign the owner role")

        current_membership = self._member_lookup.get_membership(
            invitee_user_id, tenant_id
        )
        if current_membership is not None and current_membership.status == "active":
            raise AlreadyActiveTenantMemberError(
                "user is already an active member of the tenant"
            )

        now = self._now()
        invitation = TenantInvitation(
            tenant_id=tenant_id,
            invitee_user_id=invitee_user_id,
            role=role,
            status=INVITATION_PENDING,
            invited_by=invited_by,
            message=message,
            expires_at=now + self._ttl_provider(),
        )
        self._repository.create(invitation)

        self._emit_created(invitation, actor)
        return invitation

    def create_share_link(
        self,
        tenant_id: int,
        role: str,
        invited_by: str | None = None,
        message: str = "",
        *,
        actor: TenantMembershipActor | None = None,
    ) -> tuple[TenantInvitation, str]:
        if role not in TENANT_ROLES:
            raise InvalidTenantRoleError("invalid tenant role")
        if role == "owner" and actor is not None and actor.api_key_scoped:
            raise APIKeyCannotAssignOwnerError("API keys cannot assign the owner role")

        plain_token = secrets.token_urlsafe(32)
        now = self._now()
        invitation = TenantInvitation(
            tenant_id=tenant_id,
            invitee_user_id="",
            role=role,
            status=INVITATION_PENDING,
            invited_by=invited_by,
            message=message,
            expires_at=now + self._ttl_provider(),
            token=plain_token,
        )
        self._repository.create(invitation)
        self._emit_created(invitation, actor)
        return invitation, plain_token

    def lookup_by_token(self, plain_token: str) -> TenantInvitation:
        token = plain_token.strip()
        if not token:
            raise TenantInvitationTokenInvalidError(
                "invitation token is invalid or has been revoked"
            )
        self._sweep()
        invitation = self._repository.get_active_by_token(token)
        if invitation is None or invitation.is_expired(self._now()):
            raise TenantInvitationTokenInvalidError(
                "invitation token is invalid or has been revoked"
            )
        return invitation

    def accept_by_token(
        self,
        plain_token: str,
        new_user_id: str,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> TenantMembership:
        if not new_user_id:
            raise ValueError("newUserID is required")
        invitation = self.lookup_by_token(plain_token)
        try:
            member = self._member_lookup.add_member(
                new_user_id,
                invitation.tenant_id,
                invitation.role,
                invitation.invited_by,
                actor=actor,
            )
        except MembershipAlreadyExistsError:
            try:
                existing = self._member_lookup.get_membership(
                    new_user_id, invitation.tenant_id
                )
            except Exception:
                existing = None
            if existing is not None:
                self._reconcile_pending_invitation(invitation.tenant_id, new_user_id)
                return existing
            logger.exception(
                "share-link %s accept failed for user %s",
                invitation.id,
                new_user_id,
            )
            raise
        except Exception:
            logger.exception(
                "share-link %s accept failed for user %s",
                invitation.id,
                new_user_id,
            )
            raise

        try:
            self._repository.increment_accepted_count(invitation.id)
        except Exception:
            logger.warning(
                "share-link %s accepted_count bump failed",
                invitation.id,
                exc_info=True,
            )
        self._reconcile_pending_invitation(invitation.tenant_id, new_user_id)
        self._emit_transition(invitation, "rbac.invitation_accepted", actor)
        return member

    def get_by_id(self, invitation_id: int) -> TenantInvitation | None:
        """Read one invitation without running a full expiry sweep."""
        return self._repository.get_by_id(invitation_id)

    def list_by_tenant(
        self, tenant_id: int, include_terminal: bool
    ) -> list[TenantInvitation]:
        self._sweep()
        return self._repository.list_by_tenant(tenant_id, include_terminal)

    def list_tenant_invitations_page(
        self,
        tenant_id: int,
        include_terminal: bool,
        page: int,
        page_size: int,
    ) -> tuple[list[TenantInvitation], int]:
        self._sweep()
        page = max(1, page)
        if page_size < 1:
            page_size = DEFAULT_INVITATION_PAGE_SIZE
        page_size = min(page_size, MAX_INVITATION_PAGE_SIZE)
        total = self._repository.count_by_tenant_list(tenant_id, include_terminal)
        offset = (page - 1) * page_size
        rows = self._repository.list_by_tenant_page(
            tenant_id, include_terminal, offset, page_size
        )
        return rows, total

    def list_by_invitee(
        self, invitee_user_id: str, include_terminal: bool
    ) -> list[TenantInvitation]:
        self._sweep()
        return self._repository.list_by_invitee(invitee_user_id, include_terminal)

    def count_pending_by_invitee(self, invitee_user_id: str) -> int:
        self._sweep()
        return self._repository.count_pending_by_invitee(invitee_user_id)

    def accept(
        self,
        invitation_id: int,
        caller_user_id: str,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> TenantMembership:
        self._sweep()
        invitation = self._repository.get_by_id(invitation_id)
        if invitation is None:
            raise TenantInvitationNotFoundError("invitation not found")
        if invitation.invitee_user_id != caller_user_id:
            raise TenantInvitationForbiddenError(
                "only the invitee can accept or decline this invitation"
            )
        if invitation.status != INVITATION_PENDING:
            raise TenantInvitationNotPendingError("invitation is no longer pending")
        if invitation.is_expired(self._now()):
            raise TenantInvitationExpiredError("invitation has expired")

        try:
            self._repository.mark_status_if_pending(
                invitation_id, INVITATION_ACCEPTED, self._now()
            )
        except Exception as exc:
            raise TenantInvitationNotPendingError(
                "invitation is no longer pending"
            ) from exc

        try:
            member = self._member_lookup.add_member(
                invitation.invitee_user_id,
                invitation.tenant_id,
                invitation.role,
                invitation.invited_by,
                actor=actor,
            )
        except MembershipAlreadyExistsError as exc:
            try:
                existing = self._member_lookup.get_membership(
                    invitation.invitee_user_id, invitation.tenant_id
                )
            except Exception:
                existing = None
            if existing is not None:
                self._emit_transition(invitation, "rbac.invitation_accepted", actor)
                return existing
            logger.error(
                "invitation %s accepted but membership creation failed: %s",
                invitation_id,
                exc,
            )
            raise
        except Exception:
            logger.exception(
                "invitation %s accepted but membership creation failed",
                invitation_id,
            )
            raise

        self._emit_transition(invitation, "rbac.invitation_accepted", actor)
        return member

    def decline(
        self,
        invitation_id: int,
        caller_user_id: str,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> None:
        self._sweep()
        invitation = self._get_actionable_invitation(invitation_id, caller_user_id)
        self._mark_terminal(invitation, INVITATION_DECLINED)
        self._emit_transition(invitation, "rbac.invitation_declined", actor)

    def revoke(
        self,
        invitation_id: int,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> None:
        self._sweep()
        invitation = self._repository.get_by_id(invitation_id)
        if invitation is None:
            raise TenantInvitationNotFoundError("invitation not found")
        if invitation.status != INVITATION_PENDING:
            raise TenantInvitationNotPendingError("invitation is no longer pending")
        self._mark_terminal(invitation, INVITATION_REVOKED)
        self._emit_transition(invitation, "rbac.invitation_revoked", actor)

    def mark_pending_accepted_if_exists(
        self, tenant_id: int, invitee_user_id: str
    ) -> None:
        self._sweep()
        invitation = self._repository.get_pending_by_pair(tenant_id, invitee_user_id)
        if invitation is None:
            return
        self._repository.mark_status_if_pending(
            invitation.id, INVITATION_ACCEPTED, self._now()
        )

    def _reconcile_pending_invitation(
        self, tenant_id: int, invitee_user_id: str
    ) -> None:
        try:
            self.mark_pending_accepted_if_exists(tenant_id, invitee_user_id)
        except Exception:
            logger.warning(
                "failed to reconcile pending invitation for tenant=%s user=%s",
                tenant_id,
                invitee_user_id,
                exc_info=True,
            )

    def _emit_created(
        self, invitation: TenantInvitation, actor: TenantMembershipActor | None
    ) -> None:
        if self._audit_sink is None:
            return
        event = TenantInvitationAuditEvent(
            tenant_id=invitation.tenant_id,
            actor_user_id=actor.user_id if actor else "",
            actor_role=actor.role if actor else "",
            action="rbac.invitation_sent",
            target_type="tenant_invitation",
            target_id=str(invitation.id),
            target_user_id=invitation.invitee_user_id,
            outcome="success",
            details={
                "invitation_id": invitation.id,
                "role": invitation.role,
            },
        )
        try:
            self._audit_sink.log(event)
        except Exception:
            logger.exception(
                "tenant invitation audit write failed tenant=%s invitation=%s",
                invitation.tenant_id,
                invitation.id,
            )

    def _sweep(self) -> None:
        try:
            self._repository.sweep_expired(self._now())
        except Exception:
            logger.warning("tenant invitation lazy sweep failed", exc_info=True)

    def _get_actionable_invitation(
        self, invitation_id: int, caller_user_id: str
    ) -> TenantInvitation:
        invitation = self._repository.get_by_id(invitation_id)
        if invitation is None:
            raise TenantInvitationNotFoundError("invitation not found")
        if invitation.invitee_user_id != caller_user_id:
            raise TenantInvitationForbiddenError(
                "only the invitee can accept or decline this invitation"
            )
        if invitation.status != INVITATION_PENDING:
            raise TenantInvitationNotPendingError("invitation is no longer pending")
        if invitation.is_expired(self._now()):
            raise TenantInvitationExpiredError("invitation has expired")
        return invitation

    def _mark_terminal(self, invitation: TenantInvitation, status: str) -> None:
        try:
            self._repository.mark_status_if_pending(invitation.id, status, self._now())
        except Exception as exc:
            raise TenantInvitationNotPendingError(
                "invitation is no longer pending"
            ) from exc

    def _emit_transition(
        self,
        invitation: TenantInvitation,
        action: str,
        actor: TenantMembershipActor | None,
    ) -> None:
        if self._audit_sink is None:
            return
        event = TenantInvitationAuditEvent(
            tenant_id=invitation.tenant_id,
            actor_user_id=actor.user_id if actor else "",
            actor_role=actor.role if actor else "",
            action=action,
            target_type="tenant_invitation",
            target_id=str(invitation.id),
            target_user_id=invitation.invitee_user_id,
            outcome="success",
            details={"invitation_id": invitation.id, "role": invitation.role},
        )
        try:
            self._audit_sink.log(event)
        except Exception:
            logger.exception(
                "tenant invitation audit write failed tenant=%s invitation=%s",
                invitation.tenant_id,
                invitation.id,
            )


__all__ = [
    "DEFAULT_INVITATION_TTL",
    "DEFAULT_INVITATION_PAGE_SIZE",
    "MAX_INVITATION_PAGE_SIZE",
    "TenantInvitationAuditEvent",
    "TenantInvitationAuditSink",
    "TenantInvitationService",
    "invitation_ttl",
]
