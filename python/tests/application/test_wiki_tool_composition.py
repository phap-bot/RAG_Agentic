from rag_agentic.agent.wiki_scope import WikiScope, WikiSearchTarget
from rag_agentic.application.wiki_tool_composition import (
    bind_wiki_tools_for_agent_turn,
    resolve_wiki_tool_capabilities,
)


class WikiKnowledgeBaseRepositoryStub:
    def __init__(self, records=None, errors=None):
        self.records = records or {}
        self.errors = errors or {}
        self.calls = []

    def get_wiki_capability(self, tenant_id, knowledge_base_id):
        self.calls.append((tenant_id, knowledge_base_id))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.records.get(knowledge_base_id)


def _record(kb_id, tenant_id=1, *, wiki_enabled=True):
    return {
        "id": kb_id,
        "tenant_id": tenant_id,
        "indexing_strategy": {"wiki_enabled": wiki_enabled},
    }


def test_capability_resolution_tenant_checks_wiki_flag_and_merges_only_allowed_targets():
    repository = WikiKnowledgeBaseRepositoryStub({
        "kb-whole": _record("kb-whole"),
        "kb-doc": _record("kb-doc"),
        "kb-no-wiki": _record("kb-no-wiki", wiki_enabled=False),
        "kb-other-tenant": _record("kb-other-tenant", tenant_id=9),
    })
    targets = [
        WikiSearchTarget("knowledge", "kb-doc", tenant_id=1, knowledge_ids=("doc-1",)),
        WikiSearchTarget("knowledge_base", "kb-doc", tenant_id=1, tag_ids=("tag-1",)),
        WikiSearchTarget("knowledge_base", "kb-whole", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-no-wiki", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-other-tenant", tenant_id=1),
    ]

    result = resolve_wiki_tool_capabilities(targets, repository)

    assert result.wiki_knowledge_base_ids == ("kb-doc", "kb-whole")
    # Scopes retain Wiki KB target order, matching Go's builder.
    assert result.scopes == (
        WikiScope("kb-doc", knowledge_ids=("doc-1",), tag_ids=("tag-1",)),
        WikiScope("kb-whole"),
    )
    assert result.scopes[0].knowledge_base_id == "kb-doc"
    assert result.scopes[0].knowledge_ids == ("doc-1",)
    assert result.scopes[0].tag_ids == ("tag-1",)
    assert result.scopes[1].knowledge_base_id == "kb-whole"
    assert result.scopes[1].knowledge_ids == ()
    assert repository.calls == [
        (1, "kb-doc"), (1, "kb-whole"), (1, "kb-no-wiki"), (1, "kb-other-tenant")
    ]


def test_malformed_missing_and_failed_capabilities_fail_closed():
    repository = WikiKnowledgeBaseRepositoryStub({
        "kb-invalid": {"id": "kb-invalid", "tenant_id": 1, "indexing_strategy": "{"},
        "kb-wrong-id": _record("different-id"),
        "kb-wrong-tenant": _record("kb-wrong-tenant", tenant_id=8),
        "kb-invalid-flag": {
            "id": "kb-invalid-flag", "tenant_id": 1,
            "indexing_strategy": {"wiki_enabled": "true"},
        },
    }, errors={"kb-error": RuntimeError("storage offline")})
    targets = [
        WikiSearchTarget("knowledge_base", "kb-invalid", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-wrong-id", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-wrong-tenant", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-invalid-flag", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-error", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-missing", tenant_id=1),
        WikiSearchTarget("knowledge_base", "kb-no-tenant", tenant_id=0),
    ]

    result = resolve_wiki_tool_capabilities(targets, repository)

    assert result.wiki_knowledge_base_ids == ()
    assert result.scopes == ()
    assert (0, "kb-no-tenant") not in repository.calls


class WikiAgentServiceStub:
    def search_pages(self, knowledge_base_id, pattern, limit):
        return []

    def search_pages_literal(self, knowledge_base_id, query, limit):
        return []

    def get_page_by_slug(self, knowledge_base_id, slug):
        return None

    def get_index_view(self, knowledge_base_id, limit):
        return None

    def create_issue(self, issue):
        return issue

    def create_page(self, page):
        return page

    def update_page(self, page, *, allow_shrink=False):
        return page

    def repair_content_links(self, knowledge_base_id, slug, content):
        return content, False

    def inject_cross_links(self, knowledge_base_id, slugs):
        return None

    def rebuild_index_page(self, knowledge_base_id):
        return None

    def update_auto_linked_content(self, page):
        return page

    def delete_page(self, knowledge_base_id, slug):
        return None

    def list_issues(self, knowledge_base_id, slug, status):
        return []

    def update_issue_status(self, knowledge_base_id, issue_id, status):
        return None


def test_agent_turn_factory_passes_resolved_capabilities_into_runtime_tool_set():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget(
        "knowledge_base", "kb-wiki", tenant_id=3, knowledge_ids=("doc-1",)
    )

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_read_page"],
    )

    assert [tool.function.name for tool in tools.definitions] == ["wiki_search", "wiki_read_page"]
    assert [scope.knowledge_base_id for scope in tools.scopes] == ["kb-wiki"]
    assert tools.scopes[0].knowledge_ids == ("doc-1",)


def test_explicit_agent_tool_allowlist_is_preserved_during_wiki_registration():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search"],
    )

    assert [tool.function.name for tool in tools.definitions] == ["wiki_search"]
    assert set(tools.handlers) == {"wiki_search"}


def test_agent_turn_factory_registers_issue_flagging_only_when_allowed():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_flag_issue"],
        flag_issue_service=service,
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_flag_issue"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_flag_issue"}


def test_agent_turn_factory_registers_page_writing_only_for_allowed_wiki_scope():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_write_page"],
        write_page_service=service,
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_write_page"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_write_page"}


def test_agent_turn_factory_registers_page_deletion_for_resolved_wiki_scope():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_delete_page"],
        delete_page_service=service,
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_delete_page"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_delete_page"}


def test_agent_turn_factory_registers_exact_text_replacement_only_when_allowed():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_replace_text"],
        replace_text_service=service,
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_replace_text"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_replace_text"}


def test_agent_turn_factory_registers_page_rename_for_wiki_scope():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_rename_page"],
        rename_page_service=service,
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_rename_page"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_rename_page"}


def test_agent_turn_factory_registers_issue_updates_for_wiki_scope():
    service = WikiAgentServiceStub()
    repository = WikiKnowledgeBaseRepositoryStub({"kb-wiki": _record("kb-wiki", tenant_id=3)})
    target = WikiSearchTarget("knowledge_base", "kb-wiki", tenant_id=3)

    tools = bind_wiki_tools_for_agent_turn(
        service,
        service,
        [target],
        repository,
        allowed_tool_names=["wiki_search", "wiki_update_issue"],
        update_issue_service=service,
    )

    assert [tool.function.name for tool in tools.definitions] == [
        "wiki_search", "wiki_update_issue"
    ]
    assert set(tools.handlers) == {"wiki_search", "wiki_update_issue"}
