from threading import Event

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiSearchTarget
from rag_agentic.agent.wiki_search import WikiRouteResolver
from rag_agentic.agent.wiki_write_page import (
    TOOL_WIKI_WRITE_PAGE,
    WikiWritePageTool,
    WikiWritePageToolSet,
)


class WikiWriteServiceStub:
    def __init__(self, pages=None, *, repair=None, write_error=None):
        self.pages = pages or {}
        self.repair = repair
        self.write_error = write_error
        self.page_calls = []
        self.created = []
        self.updated = []
        self.repaired = []
        self.crosslinks = []
        self.rebuilt = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        self.page_calls.append((knowledge_base_id, slug))
        return self.pages.get((knowledge_base_id, slug))

    def repair_content_links(self, knowledge_base_id, slug, content):
        self.repaired.append((knowledge_base_id, slug, content))
        return self.repair if self.repair is not None else (content, False)

    def create_page(self, page):
        if self.write_error:
            raise self.write_error
        self.created.append(dict(page))

    def update_page(self, page):
        if self.write_error:
            raise self.write_error
        self.updated.append(dict(page))

    def inject_cross_links(self, knowledge_base_id, slugs):
        self.crosslinks.append((knowledge_base_id, tuple(slugs)))

    def rebuild_index_page(self, knowledge_base_id):
        self.rebuilt.append(knowledge_base_id)


class KnowledgeSourceStub:
    def __init__(self, records=None, tags=None, tag_error=None):
        self.records = records or {}
        self.tags = tags or {}
        self.tag_error = tag_error

    def get_knowledge_by_id_only(self, knowledge_id):
        return self.records.get(knowledge_id)

    def get_knowledge_tags(self, knowledge_ids):
        if self.tag_error:
            raise self.tag_error
        return {knowledge_id: self.tags.get(knowledge_id, ()) for knowledge_id in knowledge_ids}


def _args(**overrides):
    values = {
        "slug": "Concept/New Page",
        "title": "New Page",
        "summary": "A short summary.",
        "content": "# New Page\nEvidence-backed content.",
        "page_type": "concept",
    }
    return values | overrides


def test_new_page_routes_to_authorized_source_kb_and_rebuilds_derived_state():
    service = WikiWriteServiceStub(repair=("# New Page\nRepaired [[concept/target]].", True))
    knowledge = KnowledgeSourceStub(records={
        "doc-2": {
            "id": "doc-2",
            "knowledge_base_id": "kb-doc",
            "title": "Canonical source title",
        },
    })
    tool = WikiWritePageTool(
        service,
        ["kb-wiki-a", "kb-doc"],
        knowledge_service=knowledge,
        search_targets=[WikiSearchTarget("knowledge", "kb-doc", tenant_id=3, knowledge_ids=("doc-2",))],
    )

    result = tool.execute(_args(source_refs=["doc-2|untrusted title", "doc-2"]))

    assert result.success
    assert service.created == [{
        "knowledge_base_id": "kb-doc",
        "slug": "concept/new-page",
        "title": "New Page",
        "summary": "A short summary.",
        "content": "# New Page\nRepaired [[concept/target]].",
        "page_type": "concept",
        "source_refs": ["doc-2|Canonical source title"],
        "aliases": [],
    }]
    assert service.repaired == [("kb-doc", "concept/new-page", "# New Page\nEvidence-backed content.")]
    assert service.crosslinks == [("kb-doc", ("concept/new-page",))]
    assert service.rebuilt == ["kb-doc"]
    assert result.data["data_change"]["ids"] == {"knowledge_base_id": ["kb-doc"]}


def test_update_preserves_omitted_aliases_and_source_refs_but_explicit_empty_clears_them():
    existing = {
        "knowledge_base_id": "kb-1",
        "slug": "concept/new-page",
        "aliases": ["old alias"],
        "source_refs": ["doc-old|Old title"],
        "content": "previous",
    }
    service = WikiWriteServiceStub({("kb-1", "concept/new-page"): existing})
    tool = WikiWritePageTool(service, ["kb-1"])

    preserved = tool.execute(_args())
    nulls = tool.execute(_args(aliases=None, source_refs=None))
    cleared = tool.execute(_args(aliases=[], source_refs=[]))

    assert preserved.success and nulls.success and cleared.success
    assert service.updated[0]["aliases"] == ["old alias"]
    assert service.updated[0]["source_refs"] == ["doc-old|Old title"]
    assert service.updated[1]["aliases"] == ["old alias"]
    assert service.updated[1]["source_refs"] == ["doc-old|Old title"]
    assert service.updated[2]["aliases"] == []
    assert service.updated[2]["source_refs"] == []


def test_page_writes_reject_ambiguous_routes_invalid_scopes_and_new_summary_pages():
    ambiguous_service = WikiWriteServiceStub({
        ("kb-1", "concept/new-page"): {"knowledge_base_id": "kb-1"},
        ("kb-2", "concept/new-page"): {"knowledge_base_id": "kb-2"},
    })
    ambiguous = WikiWritePageTool(ambiguous_service, ["kb-1", "kb-2"]).execute(_args())
    out_of_scope = WikiWritePageTool(WikiWriteServiceStub(), ["kb-1"]).execute(
        _args(knowledge_base_id="kb-outside")
    )
    summary = WikiWritePageTool(WikiWriteServiceStub(), ["kb-1"]).execute(
        _args(slug="summary/doc-1")
    )

    assert not ambiguous.success and "multiple knowledge bases" in ambiguous.error
    assert not out_of_scope.success and "not within the current writable wiki scope" in out_of_scope.error
    assert not summary.success and "generated by document ingestion" in summary.error
    assert ambiguous_service.updated == [] and ambiguous_service.created == []


def test_source_refs_fail_closed_for_unavailable_or_out_of_scope_documents():
    targets = [WikiSearchTarget("knowledge", "kb-doc", tenant_id=3, knowledge_ids=("doc-allowed",))]
    tool_without_service = WikiWritePageTool(WikiWriteServiceStub(), ["kb-wiki"])
    outside_knowledge = KnowledgeSourceStub(records={
        "doc-outside": {"id": "doc-outside", "knowledge_base_id": "kb-doc"},
    })
    tool_outside = WikiWritePageTool(
        WikiWriteServiceStub(), ["kb-wiki"], knowledge_service=outside_knowledge,
        search_targets=targets,
    )

    missing = tool_without_service.execute(_args(source_refs=["doc-allowed"]))
    outside = tool_outside.execute(_args(source_refs=["doc-outside"]))

    assert not missing.success and "knowledge service is unavailable" in missing.error
    assert not outside.success and "@mention scope" in outside.error


def test_explicit_kb_route_and_cancellation_are_enforced():
    service = WikiWriteServiceStub()
    routes = WikiRouteResolver()
    routes.remember("concept/new-page", "kb-2")
    toolset = WikiWritePageToolSet(service, ["kb-1", "kb-2"], route_resolver=routes)
    result = toolset.handlers[TOOL_WIKI_WRITE_PAGE].execute_with_context(
        _args(knowledge_base_id="kb-1"), ToolCallContext("write-1", 1)
    )
    event = Event()
    event.set()
    cancelled = toolset.handlers[TOOL_WIKI_WRITE_PAGE].execute_with_context(
        _args(), ToolCallContext("write-2", 2, cancellation_event=event)
    )

    assert result.success and service.created[0]["knowledge_base_id"] == "kb-1"
    assert not cancelled.success and "cancelled" in cancelled.error
    assert len(service.created) == 1


def test_create_failure_is_reported_and_post_write_maintenance_is_best_effort():
    service = WikiWriteServiceStub(write_error=RuntimeError("database offline"))
    failed = WikiWritePageTool(service, ["kb-1"]).execute(_args())
    assert not failed.success and "Failed to create page: database offline" in failed.error

    class MaintenanceFailureService(WikiWriteServiceStub):
        def inject_cross_links(self, knowledge_base_id, slugs):
            raise RuntimeError("link store offline")

        def rebuild_index_page(self, knowledge_base_id):
            raise RuntimeError("index store offline")

    best_effort_service = MaintenanceFailureService()
    success = WikiWritePageTool(best_effort_service, ["kb-1"]).execute(_args())
    assert success.success
    assert best_effort_service.created
