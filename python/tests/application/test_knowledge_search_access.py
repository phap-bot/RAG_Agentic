from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchReadPolicy,
    SearchCaller,
    SearchReadGrant,
    SharedAgentSearchScope,
    TenantAPIKeySearchScope,
)


class ShareLookup:
    def __init__(self, roles=None, error=None):
        self.roles = roles or {}
        self.error = error
        self.calls = []

    def effective_role_for(self, knowledge_base_id, caller_tenant_id, caller_tenant_role):
        self.calls.append((knowledge_base_id, caller_tenant_id, caller_tenant_role))
        if self.error:
            raise self.error
        return self.roles.get(knowledge_base_id)


def test_owner_access_requires_owner_tenant_and_positive_resource_identity():
    policy = KnowledgeSearchReadPolicy(SearchCaller(7, "user", "contributor"))

    assert policy.can_read("kb-own", 7)
    assert not policy.can_read("kb-other", 8)
    assert not policy.can_read("", 7)
    assert not policy.can_read("kb-zero-owner", 0)


def test_exact_grants_bind_caller_resource_owner_and_required_role():
    caller = SearchCaller(7, "user", "admin")
    policy = KnowledgeSearchReadPolicy(
        caller,
        grants=(SearchReadGrant(caller, "kb-shared", 8, "editor"),),
    )
    wrong_user = KnowledgeSearchReadPolicy(
        SearchCaller(7, "different-user", "admin"),
        grants=(SearchReadGrant(caller, "kb-shared", 8, "admin"),),
    )
    wrong_owner = KnowledgeSearchReadPolicy(
        caller,
        grants=(SearchReadGrant(caller, "kb-shared", 9, "admin"),),
    )

    assert policy.allows("kb-shared", 8, "viewer")
    assert policy.allows("kb-shared", 8, "editor")
    assert not policy.allows("kb-shared", 8, "admin")
    assert not wrong_user.can_read("kb-shared", 8)
    assert not wrong_owner.can_read("kb-shared", 8)


def test_task_grant_can_authorize_unscoped_worker_but_does_not_bypass_api_key_scope():
    worker = SearchCaller(0, "", "viewer")
    grant = SearchReadGrant(worker, "kb-task", 8, "viewer", task_grant=True)
    allowed = KnowledgeSearchReadPolicy(worker, grants=(grant,))
    restricted = KnowledgeSearchReadPolicy(
        worker,
        grants=(grant,),
        api_key_scope=TenantAPIKeySearchScope(("kb-other",)),
    )

    assert allowed.can_read("kb-task", 8)
    assert not restricted.can_read("kb-task", 8)


def test_shared_agent_scope_is_selection_and_owner_bound():
    caller = SearchCaller(7, "agent-caller", "viewer")
    selected = KnowledgeSearchReadPolicy(
        caller,
        shared_agent_scope=SharedAgentSearchScope(
            caller, 8, "selected", ("kb-selected",)
        ),
    )
    all_source = KnowledgeSearchReadPolicy(
        caller,
        shared_agent_scope=SharedAgentSearchScope(caller, 8, "all"),
    )
    foreign_caller = KnowledgeSearchReadPolicy(
        SearchCaller(7, "other-user", "viewer"),
        shared_agent_scope=SharedAgentSearchScope(caller, 8, "all"),
    )

    assert selected.can_read("kb-selected", 8)
    assert not selected.can_read("kb-unselected", 8)
    assert all_source.can_read("kb-any", 8)
    assert not all_source.can_read("kb-any", 9)
    assert not foreign_caller.can_read("kb-any", 8)


def test_organization_share_is_user_only_cached_and_uses_effective_role():
    shares = ShareLookup({"kb-share": "viewer"})
    caller = SearchCaller(7, "user", "viewer")
    policy = KnowledgeSearchReadPolicy(caller, share_lookup=shares)

    assert policy.can_read("kb-share", 8)
    assert not policy.allows("kb-share", 8, "editor")
    assert policy.can_read("kb-share", 8)
    assert shares.calls == [("kb-share", 7, "viewer")]

    no_user = KnowledgeSearchReadPolicy(
        SearchCaller(7, "", "admin"), share_lookup=ShareLookup({"kb": "admin"})
    )
    assert not no_user.can_read("kb", 8)


def test_share_lookup_failure_fails_closed_without_blocking_owner_or_exact_grant():
    caller = SearchCaller(7, "user", "admin")
    grant = SearchReadGrant(caller, "kb-grant", 8, "viewer")
    policy = KnowledgeSearchReadPolicy(
        caller,
        grants=(grant,),
        share_lookup=ShareLookup(error=RuntimeError("share database unavailable")),
    )

    assert policy.can_read("kb-own", 7)
    assert policy.can_read("kb-grant", 8)
    assert not policy.can_read("kb-no-grant", 8)
