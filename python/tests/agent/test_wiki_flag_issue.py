from threading import Event

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_flag_issue import (
    TOOL_WIKI_FLAG_ISSUE,
    WikiFlagIssueTool,
    WikiFlagIssueToolSet,
)
from rag_agentic.agent.wiki_scope import WikiSearchTarget
from rag_agentic.agent.wiki_search import WikiRouteResolver


class WikiFlagServiceStub:
    def __init__(self, pages=None, errors=None, create_error=None):
        self.pages = pages or {}
        self.errors = errors or {}
        self.create_error = create_error
        self.page_calls = []
        self.created = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        self.page_calls.append((knowledge_base_id, slug))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.pages.get((knowledge_base_id, slug))

    def create_issue(self, issue):
        if self.create_error:
            raise self.create_error
        self.created.append(dict(issue))


class KnowledgeSourceStub:
    def __init__(self, records=None, errors=None, tags=None, tag_error=None):
        self.records = records or {}
        self.errors = errors or {}
        self.tags = tags or {}
        self.tag_error = tag_error
        self.knowledge_calls = []
        self.tag_calls = []

    def get_knowledge_by_id_only(self, knowledge_id):
        self.knowledge_calls.append(knowledge_id)
        if knowledge_id in self.errors:
            raise self.errors[knowledge_id]
        return self.records.get(knowledge_id)

    def get_knowledge_tags(self, knowledge_ids):
        self.tag_calls.append(tuple(knowledge_ids))
        if self.tag_error:
            raise self.tag_error
        return {knowledge_id: self.tags.get(knowledge_id, []) for knowledge_id in knowledge_ids}


def _page(kb_id, slug="concept/valid-page", tenant_id=9):
    return {
        "knowledge_base_id": kb_id,
        "tenant_id": tenant_id,
        "slug": slug,
        "title": slug,
        "page_type": "concept",
    }


def _tool(service, kb_ids=("kb-1",), **kwargs):
    return WikiFlagIssueTool(service, kb_ids, **kwargs)


def test_flag_issue_normalizes_slug_routes_uniquely_and_records_pending_ticket():
    service = WikiFlagServiceStub({("kb-1", "concept/my-page"): _page("kb-1")})
    tool = _tool(service)

    result = tool.execute({
        "slug": " Concept/My Page ",
        "issue_type": "out_of_date",
        "description": "The page is stale.",
    })

    assert result.success
    assert service.page_calls == [("kb-1", "concept/my-page")]
    assert service.created == [{
        "tenant_id": 9,
        "knowledge_base_id": "kb-1",
        "slug": "concept/my-page",
        "issue_type": "out_of_date",
        "description": "The page is stale.",
        "suspected_knowledge_ids": [],
        "reported_by": "wiki-researcher-agent",
        "status": "pending",
    }]
    assert "Successfully flagged issue for concept/my-page" in result.output


def test_flag_issue_rejects_invalid_slug_types_and_knowledge_base_outside_scope():
    service = WikiFlagServiceStub({("kb-1", "good/page"): _page("kb-1", "good/page")})
    tool = _tool(service)
    base = {"slug": "good/page", "issue_type": "other", "description": "bad"}

    malformed = tool.execute({**base, "slug": "../bad"})
    wrong_type = tool.execute({**base, "knowledge_base_id": 42})
    outside = tool.execute({**base, "knowledge_base_id": "kb-outside"})

    assert not malformed.success and "character '.' is not allowed" in malformed.error
    assert not wrong_type.success and "knowledge_base_id must be a string" in wrong_type.error
    assert not outside.success and "not within the current writable wiki scope" in outside.error
    assert service.created == []


def test_flag_issue_rejects_ambiguous_slug_and_surfaces_storage_failure():
    ambiguous = WikiFlagIssueTool(
        WikiFlagServiceStub({
            ("kb-1", "same/page"): _page("kb-1", "same/page"),
            ("kb-2", "same/page"): _page("kb-2", "same/page"),
        }),
        ["kb-1", "kb-2"],
    ).execute({"slug": "same/page", "issue_type": "other", "description": "x"})
    failed = _tool(
        WikiFlagServiceStub(errors={"kb-1": RuntimeError("database unavailable")})
    ).execute({"slug": "page", "issue_type": "other", "description": "x"})

    assert not ambiguous.success
    assert "multiple knowledge bases" in ambiguous.error
    assert not failed.success and "database unavailable" in failed.error


def test_suspected_documents_are_resolved_deduplicated_and_authorized_by_targets():
    service = WikiFlagServiceStub({("kb-wiki", "concept/page"): _page("kb-wiki", "concept/page")})
    knowledge = KnowledgeSourceStub(records={
        "doc-allowed": {"id": "doc-allowed", "knowledge_base_id": "kb-doc", "title": "Canonical title"},
        "doc-tagged": {"id": "doc-tagged", "knowledge_base_id": "kb-tag", "file_name": "fallback.txt"},
    }, tags={"doc-tagged": ["tag-allowed"]})
    targets = [
        WikiSearchTarget("knowledge", "kb-doc", tenant_id=1, knowledge_ids=("doc-allowed",)),
        WikiSearchTarget("knowledge", "kb-tag", tenant_id=1, scope_tag_ids=("tag-allowed",)),
    ]
    tool = _tool(
        service,
        ["kb-wiki"],
        knowledge_service=knowledge,
        search_targets=targets,
        get_knowledge_tags=knowledge.get_knowledge_tags,
    )

    result = tool.execute({
        "slug": "concept/page",
        "issue_type": "mixed_entities",
        "description": "Two entities were merged.",
        "suspected_knowledge_ids": ["doc-allowed|untrusted title", "doc-allowed", "doc-tagged|other"],
    })

    assert result.success
    assert service.created[0]["suspected_knowledge_ids"] == ["doc-allowed", "doc-tagged"]
    assert knowledge.knowledge_calls == ["doc-allowed", "doc-tagged"]
    assert knowledge.tag_calls == [("doc-tagged",)]


def test_suspected_source_scope_failures_prevent_issue_creation():
    service = WikiFlagServiceStub({("kb-wiki", "concept/page"): _page("kb-wiki", "concept/page")})
    targets = [WikiSearchTarget("knowledge", "kb-doc", tenant_id=1, knowledge_ids=("doc-allowed",))]
    outside = KnowledgeSourceStub(records={
        "doc-other": {"id": "doc-other", "knowledge_base_id": "kb-doc"},
    })
    unavailable_tags = KnowledgeSourceStub(records={
        "doc-tag": {"id": "doc-tag", "knowledge_base_id": "kb-doc"},
    }, tag_error=RuntimeError("tag store unavailable"))

    denied = _tool(service, ["kb-wiki"], knowledge_service=outside, search_targets=targets).execute({
        "slug": "concept/page", "issue_type": "other", "description": "bad",
        "suspected_knowledge_ids": ["doc-other"],
    })
    unavailable = _tool(
        service,
        ["kb-wiki"],
        knowledge_service=unavailable_tags,
        search_targets=[WikiSearchTarget("knowledge", "kb-doc", tenant_id=1, scope_tag_ids=("tag",))],
        get_knowledge_tags=unavailable_tags.get_knowledge_tags,
    ).execute({
        "slug": "concept/page", "issue_type": "other", "description": "bad",
        "suspected_knowledge_ids": ["doc-tag"],
    })
    missing_service = _tool(service, ["kb-wiki"]).execute({
        "slug": "concept/page", "issue_type": "other", "description": "bad",
        "suspected_knowledge_ids": ["doc-allowed"],
    })

    assert not denied.success and "@mention scope" in denied.error
    assert not unavailable.success and "tag store unavailable" in unavailable.error
    assert not missing_service.success and "knowledge service is unavailable" in missing_service.error
    assert service.created == []


def test_suspected_source_lookup_must_return_the_requested_document_id():
    service = WikiFlagServiceStub({("kb-wiki", "concept/page"): _page("kb-wiki", "concept/page")})
    knowledge = KnowledgeSourceStub(records={
        "doc-requested": {"id": "doc-other", "knowledge_base_id": "kb-doc"},
    })
    tool = _tool(
        service,
        ["kb-wiki"],
        knowledge_service=knowledge,
        search_targets=[WikiSearchTarget("knowledge", "kb-doc", tenant_id=1)],
    )

    result = tool.execute({
        "slug": "concept/page",
        "issue_type": "other",
        "description": "Check source identity.",
        "suspected_knowledge_ids": ["doc-requested"],
    })

    assert not result.success and "mismatched id" in result.error
    assert service.created == []


def test_flag_tool_is_disabled_without_wiki_kbs_and_cancellation_skips_writes():
    empty = WikiFlagIssueToolSet(WikiFlagServiceStub(), [])
    event = Event()
    event.set()
    service = WikiFlagServiceStub({("kb-1", "page"): _page("kb-1", "page")})
    tools = WikiFlagIssueToolSet(service, ["kb-1"])

    result = tools.handlers[TOOL_WIKI_FLAG_ISSUE].execute_with_context(
        {"slug": "page", "issue_type": "other", "description": "x"},
        ToolCallContext("call-1", 1, cancellation_event=event),
    )

    assert empty.definitions == [] and empty.handlers == {}
    assert not result.success and "cancelled" in result.error
    assert service.created == []


def test_route_cache_does_not_hide_slug_ambiguity_and_explicit_route_stays_scoped():
    routes = WikiRouteResolver()
    routes.remember("shared/page", "kb-2")
    service = WikiFlagServiceStub({
        ("kb-1", "shared/page"): _page("kb-1", "shared/page"),
        ("kb-2", "shared/page"): _page("kb-2", "shared/page"),
    })
    ambiguous = _tool(service, ["kb-1", "kb-2"], route_resolver=routes).execute({
        "slug": "shared/page", "issue_type": "other", "description": "x",
    })
    explicit = _tool(service, ["kb-1", "kb-2"], route_resolver=routes).execute({
        "knowledge_base_id": "kb-1", "slug": "shared/page", "issue_type": "other", "description": "x",
    })

    assert not ambiguous.success and "multiple knowledge bases" in ambiguous.error
    assert explicit.success
    assert service.created[-1]["knowledge_base_id"] == "kb-1"
