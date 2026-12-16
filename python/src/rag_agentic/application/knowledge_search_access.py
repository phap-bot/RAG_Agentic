"""Caller-bound read authorization for hydrated knowledge-search records."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)

_ORG_ROLE_LEVEL = {"viewer": 1, "editor": 2, "admin": 3}
_TENANT_ROLE_LEVEL = {"viewer": 1, "contributor": 2, "admin": 3, "owner": 4}


@dataclass(frozen=True, slots=True)
class SearchCaller:
    """Authenticated principal; execution-tenant changes do not change this."""

    tenant_id: int
    user_id: str = ""
    tenant_role: str = "viewer"


@dataclass(frozen=True, slots=True)
class SearchReadGrant:
    """An exact, previously authorized resource grant."""

    caller: SearchCaller
    knowledge_base_id: str
    owner_tenant_id: int
    permission: str
    task_grant: bool = False


@dataclass(frozen=True, slots=True)
class SharedAgentSearchScope:
    """KB selection inherited from an already-authorized shared agent."""

    caller: SearchCaller
    owner_tenant_id: int
    selection_mode: str
    knowledge_base_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unique_ids = tuple(dict.fromkeys(item for item in self.knowledge_base_ids if item))
        object.__setattr__(self, "knowledge_base_ids", unique_ids)

    def allows(self, knowledge_base_id: str, owner_tenant_id: int) -> bool:
        if owner_tenant_id != self.owner_tenant_id or not knowledge_base_id:
            return False
        if self.selection_mode == "all":
            return True
        return (
            self.selection_mode == "selected"
            and knowledge_base_id in self.knowledge_base_ids
        )


class KnowledgeBaseSharePermissionLookup(Protocol):
    """Resolve active organization share permission for the caller's tenant.

    The lookup must omit expired/inactive organization shares and source or
    caller tenant memberships. It returns the effective role after applying
    share permission, organization role, and caller tenant-role caps.
    """

    def effective_role_for(
        self,
        knowledge_base_id: str,
        caller_tenant_id: int,
        caller_tenant_role: str,
    ) -> str | None: ...


@dataclass(frozen=True, slots=True)
class TenantAPIKeySearchScope:
    """The API-key restriction carried by request middleware."""

    knowledge_base_ids: tuple[str, ...] = ()

    @property
    def is_restricted(self) -> bool:
        return bool(self.knowledge_base_ids)

    def allows(self, knowledge_base_id: str) -> bool:
        return not self.is_restricted or knowledge_base_id in self.knowledge_base_ids


@dataclass(frozen=True, slots=True)
class KnowledgeSearchAuthorizationContext:
    """Authenticated caller and request-local grants passed through search."""

    caller: SearchCaller
    grants: tuple[SearchReadGrant, ...] = ()
    shared_agent_scope: SharedAgentSearchScope | None = None
    api_key_scope: TenantAPIKeySearchScope | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "grants", tuple(self.grants))

    def build_policy(
        self,
        share_lookup: KnowledgeBaseSharePermissionLookup | None = None,
    ) -> KnowledgeSearchReadPolicy:
        return KnowledgeSearchReadPolicy(
            self.caller,
            grants=self.grants,
            shared_agent_scope=self.shared_agent_scope,
            api_key_scope=self.api_key_scope,
            share_lookup=share_lookup,
        )


class KnowledgeSearchReadPolicy:
    """Request-scoped Go policy for owner, grants, agent, and org-share access."""

    def __init__(
        self,
        caller: SearchCaller,
        *,
        grants: Sequence[SearchReadGrant] = (),
        shared_agent_scope: SharedAgentSearchScope | None = None,
        api_key_scope: TenantAPIKeySearchScope | None = None,
        share_lookup: KnowledgeBaseSharePermissionLookup | None = None,
    ) -> None:
        role = caller.tenant_role if caller.tenant_role in _TENANT_ROLE_LEVEL else "viewer"
        self._caller = SearchCaller(caller.tenant_id, caller.user_id, role)
        self._grants = tuple(grants)
        self._shared_agent_scope = shared_agent_scope
        self._api_key_scope = api_key_scope or TenantAPIKeySearchScope()
        self._share_lookup = share_lookup
        self._share_results: dict[str, str | None] = {}

    def can_read(self, knowledge_base_id: str, owner_tenant_id: int) -> bool:
        return self.allows(knowledge_base_id, owner_tenant_id, "viewer")

    def allows(
        self,
        knowledge_base_id: str,
        owner_tenant_id: int,
        required_role: str = "viewer",
    ) -> bool:
        if (
            not knowledge_base_id
            or owner_tenant_id <= 0
            or required_role not in _ORG_ROLE_LEVEL
            or not self._api_key_scope.allows(knowledge_base_id)
        ):
            return False

        if owner_tenant_id == self._caller.tenant_id and required_role == "viewer":
            return True

        for grant in self._grants:
            same_caller = grant.caller == self._caller
            caller_has_tenant = self._caller.tenant_id != 0 or grant.task_grant
            if (
                same_caller
                and caller_has_tenant
                and grant.knowledge_base_id == knowledge_base_id
                and grant.owner_tenant_id == owner_tenant_id
                and _has_role(grant.permission, required_role)
            ):
                return True

        scope = self._shared_agent_scope
        if (
            scope is not None
            and self._caller.tenant_id != 0
            and scope.caller == self._caller
            and required_role == "viewer"
            and scope.allows(knowledge_base_id, owner_tenant_id)
        ):
            return True

        if (
            self._caller.tenant_id == 0
            or owner_tenant_id == self._caller.tenant_id
            or not self._caller.user_id
            or self._share_lookup is None
        ):
            return False

        if knowledge_base_id not in self._share_results:
            try:
                self._share_results[knowledge_base_id] = self._share_lookup.effective_role_for(
                    knowledge_base_id,
                    self._caller.tenant_id,
                    self._caller.tenant_role,
                )
            except Exception:
                logger.warning(
                    "knowledge-base share lookup failed kb_id=%s",
                    knowledge_base_id,
                    exc_info=True,
                )
                self._share_results[knowledge_base_id] = None
        return _has_role(self._share_results[knowledge_base_id], required_role)


def _has_role(granted: str | None, required: str) -> bool:
    return _ORG_ROLE_LEVEL.get(granted or "", 0) >= _ORG_ROLE_LEVEL.get(required, 0) > 0
