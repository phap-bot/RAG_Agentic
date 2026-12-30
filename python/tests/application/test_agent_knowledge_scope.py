from rag_agentic.application.agent_knowledge_scope import (
    AgentKnowledgeBaseResolver,
    KnowledgeBaseCapabilities,
    agent_has_knowledge_scope,
    agent_knowledge_base_ids_for_engine,
    derive_kb_filter_for_agent,
    derive_kb_filter_from_tools,
    knowledge_base_scopes_for_prompt,
    knowledge_base_satisfies_agent_requirements,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_access import SearchCaller
from rag_agentic.application.knowledge_scope_resolution import AgentKnowledgeScope


class KnowledgeBaseCatalog:
    def __init__(self, own=(), shared=(), *, own_error=None, shared_error=None):
        self.own = list(own)
        self.shared = list(shared)
        self.own_error = own_error
        self.shared_error = shared_error
        self.own_calls = []
        self.shared_calls = []

    def list_knowledge_bases(self, tenant_id):
        self.own_calls.append(tenant_id)
        if self.own_error is not None:
            raise self.own_error
        return self.own

    def list_shared_knowledge_bases(self, tenant_id, tenant_role):
        self.shared_calls.append((tenant_id, tenant_role))
        if self.shared_error is not None:
            raise self.shared_error
        return self.shared


def _kb(kb_id, *, indexing=None, extract=None, kb_type="document", capabilities=None):
    value = {"id": kb_id, "type": kb_type}
    if indexing is not None:
        value["indexing_strategy"] = indexing
    if extract is not None:
        value["extract_config"] = extract
    if capabilities is not None:
        value["capabilities"] = capabilities
    return value


def test_capabilities_match_go_defaults_and_enabled_configuration():
    assert KnowledgeBaseCapabilities.from_knowledge_base({}) == KnowledgeBaseCapabilities(
        vector=True, keyword=True
    )
    assert KnowledgeBaseCapabilities.from_knowledge_base(
        {"indexing_strategy": {"vector_enabled": True, "keyword_enabled": False}}
    ) == KnowledgeBaseCapabilities(vector=True)
    assert KnowledgeBaseCapabilities.from_knowledge_base(
        {
            "indexing_strategy": {
                "vector_enabled": False,
                "keyword_enabled": False,
                "wiki_enabled": True,
                "graph_enabled": True,
            },
            "extract_config": {"enabled": True},
            "type": "faq",
        }
    ) == KnowledgeBaseCapabilities(wiki=True, graph=True, faq=True)

    assert not KnowledgeBaseCapabilities.from_knowledge_base(
        {
            "indexing_strategy": {"graph_enabled": False},
            "extract_config": {"enabled": True},
        }
    ).graph
    assert KnowledgeBaseCapabilities.from_knowledge_base(
        {"indexing_strategy": {"vector_enabled": True}, "extract_config": {"enabled": True}}
    ).graph


def test_capability_defaults_handle_zero_and_malformed_indexing_strategy():
    zero_strategy = {
        "indexing_strategy": {
            "vector_enabled": False,
            "keyword_enabled": False,
            "wiki_enabled": False,
            "graph_enabled": False,
        }
    }
    malformed_strategy = {"indexing_strategy": {"vector_enabled": "yes"}}

    assert KnowledgeBaseCapabilities.from_knowledge_base(zero_strategy) == (
        KnowledgeBaseCapabilities(vector=True, keyword=True)
    )
    assert KnowledgeBaseCapabilities.from_knowledge_base(malformed_strategy) == (
        KnowledgeBaseCapabilities(vector=True, keyword=True)
    )


def test_agent_scope_helpers_preserve_tag_only_and_document_scope_rules():
    tag_scope = KnowledgeSearchTarget("kb-tag", 42, tag_ids=("tag-a",))
    empty_document = KnowledgeSearchTarget("kb-empty", 7, target_type="knowledge")

    assert agent_has_knowledge_scope((), (), [tag_scope])
    assert not agent_has_knowledge_scope((), (), [empty_document])
    assert agent_has_knowledge_scope(("kb-legacy",), (), [empty_document])


def test_prompt_scope_prefers_explicit_ids_and_keeps_shared_source_tenant():
    targets = [
        KnowledgeSearchTarget("own-kb", 7),
        KnowledgeSearchTarget("shared-kb", 42),
        KnowledgeSearchTarget("own-kb", 7, target_type="knowledge", knowledge_ids=("doc-1",)),
    ]

    ids, tenants = knowledge_base_scopes_for_prompt(("selected-kb", "shared-kb"), targets)
    fallback_ids, fallback_tenants = knowledge_base_scopes_for_prompt((), targets)

    assert ids == ("selected-kb", "shared-kb")
    assert tenants == {"own-kb": 7, "shared-kb": 42}
    assert fallback_ids == ("own-kb", "shared-kb")
    assert fallback_tenants == tenants
    assert agent_knowledge_base_ids_for_engine(("selected-kb",), targets) == (
        "selected-kb", "own-kb", "shared-kb"
    )


def test_tool_filters_keep_primary_auxiliary_and_unknown_semantics():
    assert derive_kb_filter_from_tools(["read_document"]).any_of == (
        "vector",
        "keyword",
        "wiki",
    )
    assert derive_kb_filter_from_tools(
        ["wiki_search", "read_document"]
    ).any_of == ("wiki",)
    assert derive_kb_filter_from_tools(["custom_mcp_tool"]).is_empty
    assert derive_kb_filter_for_agent("quick-answer", ["wiki_search"]).any_of == (
        "vector",
        "keyword",
        "wiki",
    )


def test_agent_compatibility_accepts_any_matching_capability():
    assert knowledge_base_satisfies_agent_requirements(
        _kb("wiki", indexing={"wiki_enabled": True}),
        "smart-reasoning",
        ["wiki_search", "query_knowledge_graph"],
    )
    assert not knowledge_base_satisfies_agent_requirements(
        _kb("plain", indexing={"vector_enabled": True}),
        "smart-reasoning",
        ["wiki_search", "query_knowledge_graph"],
    )
    assert knowledge_base_satisfies_agent_requirements(
        _kb("all", capabilities={"graph": True}),
        "smart-reasoning",
        ["query_knowledge_graph"],
    )


def test_all_selection_includes_own_and_shared_kbs_that_match_agent_tools():
    catalog = KnowledgeBaseCatalog(
        own=[
            _kb("own-vector"),
            _kb("own-wiki", indexing={"wiki_enabled": True}),
        ],
        shared=[
            _kb("own-vector"),
            _kb("shared-wiki", indexing={"wiki_enabled": True}),
            _kb(
                "shared-graph",
                indexing={
                    "vector_enabled": False,
                    "keyword_enabled": False,
                    "graph_enabled": True,
                },
                extract={"enabled": True},
            ),
        ],
    )
    resolver = AgentKnowledgeBaseResolver(
        catalog, SearchCaller(tenant_id=4, user_id="user-1", tenant_role="editor")
    )

    vector_scope = resolver.resolve(
        AgentKnowledgeScope(tenant_id=4, selection_mode="all", agent_mode="quick-answer"),
        session_tenant_id=4,
    )
    wiki_scope = resolver.resolve(
        AgentKnowledgeScope(
            tenant_id=4,
            selection_mode="all",
            allowed_tools=("wiki_search",),
        ),
        session_tenant_id=4,
    )

    assert vector_scope == ("own-vector",)
    assert wiki_scope == ("own-wiki", "shared-wiki")
    assert catalog.own_calls == [4, 4]
    assert catalog.shared_calls == [(4, "editor"), (4, "editor")]


def test_shared_agent_does_not_import_callers_shared_knowledge_bases():
    catalog = KnowledgeBaseCatalog(
        own=[_kb("agent-own")],
        shared=[_kb("caller-shared")],
    )
    resolver = AgentKnowledgeBaseResolver(
        catalog, SearchCaller(tenant_id=8, user_id="user-1", tenant_role="viewer")
    )

    selected = resolver.resolve(
        AgentKnowledgeScope(tenant_id=7, selection_mode="all"),
        session_tenant_id=8,
    )

    assert selected == ("agent-own",)
    assert catalog.own_calls == [7]
    assert catalog.shared_calls == []


def test_selected_none_and_legacy_modes_follow_go_selection_rules():
    catalog = KnowledgeBaseCatalog()
    resolver = AgentKnowledgeBaseResolver(
        catalog, SearchCaller(tenant_id=3, user_id="user-1")
    )

    selected = resolver.resolve(
        AgentKnowledgeScope(
            tenant_id=3,
            selection_mode="selected",
            knowledge_base_ids=("kb-b", "kb-a"),
        ),
        session_tenant_id=3,
    )
    legacy = resolver.resolve(
        AgentKnowledgeScope(tenant_id=3, knowledge_base_ids=("legacy-kb",)),
        session_tenant_id=3,
    )
    none = resolver.resolve(
        AgentKnowledgeScope(
            tenant_id=3,
            selection_mode="none",
            knowledge_base_ids=("ignored",),
        ),
        session_tenant_id=3,
    )

    assert selected == ("kb-b", "kb-a")
    assert legacy == ("legacy-kb",)
    assert none == ()
    assert catalog.own_calls == []
    assert catalog.shared_calls == []


def test_catalog_failures_leave_any_successful_scope_and_are_best_effort():
    catalog = KnowledgeBaseCatalog(
        own_error=RuntimeError("own unavailable"),
        shared=[_kb("shared-vector")],
    )
    resolver = AgentKnowledgeBaseResolver(
        catalog, SearchCaller(tenant_id=3, user_id="user-1")
    )

    selected = resolver.resolve(
        AgentKnowledgeScope(tenant_id=3, selection_mode="all"),
        session_tenant_id=3,
    )

    assert selected == ("shared-vector",)


def test_shared_catalog_failure_keeps_readable_agent_tenant_kbs():
    catalog = KnowledgeBaseCatalog(
        own=[_kb("agent-vector")],
        shared_error=RuntimeError("share service unavailable"),
    )
    resolver = AgentKnowledgeBaseResolver(
        catalog, SearchCaller(tenant_id=3, user_id="user-1")
    )

    selected = resolver.resolve(
        AgentKnowledgeScope(tenant_id=3, selection_mode="all"),
        session_tenant_id=3,
    )

    assert selected == ("agent-vector",)
