from threading import Event

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_search import WikiRouteResolver
from rag_agentic.agent.wiki_delete_page import (
    TOOL_WIKI_DELETE_PAGE,
    WikiDeletePageTool,
    WikiDeletePageToolSet,
)


class WikiDeleteServiceStub:
    def __init__(self, pages=None, *, update_errors=None, delete_error=None):
        self.pages = pages or {}
        self.update_errors = update_errors or {}
        self.delete_error = delete_error
        self.reads = []
        self.updates = []
        self.deletions = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        self.reads.append((knowledge_base_id, slug))
        return self.pages.get((knowledge_base_id, slug))

    def update_auto_linked_content(self, page):
        slug = page["slug"]
        self.updates.append((slug, page["content"]))
        error = self.update_errors.get(slug)
        if error:
            raise error

    def delete_page(self, knowledge_base_id, slug):
        self.deletions.append((knowledge_base_id, slug))
        if self.delete_error:
            raise self.delete_error


def _page(kb_id, slug, content="", in_links=()):
    return {
        "knowledge_base_id": kb_id,
        "slug": slug,
        "title": slug.title(),
        "content": content,
        "in_links": list(in_links),
    }


def _tool(service, kb_ids=("kb-1",), routes=None):
    return WikiDeletePageTool(service, kb_ids, route_resolver=routes)


def test_delete_cleans_plain_and_labeled_links_then_returns_change_data():
    service = WikiDeleteServiceStub({
        ("kb-1", "entity/acme-corp"): _page("kb-1", "entity/acme-corp", in_links=["concept/uses", "concept/uses"]),
        ("kb-1", "concept/uses"): _page(
            "kb-1", "concept/uses",
            "Acme [[entity/acme-corp]] is used. Also [[entity/acme-corp|Acme Corp]]. Keep [[entity/acme-corporation]].",
        ),
    })

    result = _tool(service).execute({"slug": "Entity/Acme Corp"})

    assert result.success
    assert service.updates == [(
        "concept/uses",
        "Acme acme corp is used. Also Acme Corp. Keep [[entity/acme-corporation]].",
    )]
    assert service.deletions == [("kb-1", "entity/acme-corp")]
    assert result.data["affected_pages"] == ["concept/uses"]
    assert result.data["updated_count"] == 1
    assert result.data["data_change"]["operation"] == "wiki.delete_page"


def test_failed_cleanup_rolls_back_previously_rewritten_pages_and_skips_delete():
    service = WikiDeleteServiceStub({
        ("kb-1", "entity/target"): _page("kb-1", "entity/target", in_links=["a/page", "b/page"]),
        ("kb-1", "a/page"): _page("kb-1", "a/page", "Before [[entity/target]]"),
        ("kb-1", "b/page"): _page("kb-1", "b/page", "Before [[entity/target]]"),
    }, update_errors={"b/page": RuntimeError("write failed")})

    result = _tool(service).execute({"slug": "entity/target"})

    assert not result.success and "update incoming page b/page" in result.error
    assert service.updates == [
        ("a/page", "Before target"),
        ("b/page", "Before target"),
        ("a/page", "Before [[entity/target]]"),
    ]
    assert service.deletions == []


def test_failed_delete_rolls_back_all_incoming_link_changes():
    service = WikiDeleteServiceStub({
        ("kb-1", "entity/target"): _page("kb-1", "entity/target", in_links=["a/page", "b/page"]),
        ("kb-1", "a/page"): _page("kb-1", "a/page", "A [[entity/target]]"),
        ("kb-1", "b/page"): _page("kb-1", "b/page", "B [[entity/target|Target]]"),
    }, delete_error=RuntimeError("database offline"))

    result = _tool(service).execute({"slug": "entity/target"})

    assert not result.success and "database offline" in result.error
    assert service.updates[-2:] == [
        ("b/page", "B [[entity/target|Target]]"),
        ("a/page", "A [[entity/target]]"),
    ]


def test_delete_requires_unique_in_scope_page_and_respects_explicit_kb():
    routes = WikiRouteResolver()
    routes.remember("entity/shared", "kb-2")
    service = WikiDeleteServiceStub({
        ("kb-1", "entity/shared"): _page("kb-1", "entity/shared"),
        ("kb-2", "entity/shared"): _page("kb-2", "entity/shared"),
    })
    ambiguous = _tool(service, ("kb-1", "kb-2"), routes).execute({"slug": "entity/shared"})
    explicit = _tool(service, ("kb-1", "kb-2"), routes).execute({
        "slug": "entity/shared", "knowledge_base_id": "kb-1",
    })
    denied = _tool(service, ("kb-1",)).execute({
        "slug": "entity/shared", "knowledge_base_id": "kb-outside",
    })

    assert not ambiguous.success and "multiple knowledge bases" in ambiguous.error
    assert explicit.success and service.deletions[-1] == ("kb-1", "entity/shared")
    assert not denied.success and "writable wiki scope" in denied.error


def test_delete_handler_honors_cancellation_and_disables_empty_scope():
    service = WikiDeleteServiceStub()
    empty = WikiDeletePageToolSet(service, [])
    tools = WikiDeletePageToolSet(service, ["kb-1"])
    event = Event()
    event.set()
    result = tools.handlers[TOOL_WIKI_DELETE_PAGE].execute_with_context(
        {"slug": "entity/target"}, ToolCallContext("delete-1", 1, cancellation_event=event)
    )

    assert empty.definitions == [] and empty.handlers == {}
    assert not result.success and "cancelled" in result.error
    assert service.deletions == [] and service.updates == []
