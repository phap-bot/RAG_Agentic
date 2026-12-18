from threading import Event

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.agent.wiki_search import WikiRouteResolver
from rag_agentic.agent.wiki_rename_page import (
    TOOL_WIKI_RENAME_PAGE,
    WikiRenamePageTool,
    WikiRenamePageToolSet,
)


class WikiRenameServiceStub:
    def __init__(self, pages=None, *, create_error=None, delete_errors=None, update_errors=None):
        self.pages = pages or {}
        self.create_error = create_error
        self.delete_errors = delete_errors or {}
        self.update_errors = update_errors or {}
        self.created = []
        self.deleted = []
        self.updated = []
        self.crosslinks = []
        self.rebuilt = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        return self.pages.get((knowledge_base_id, slug))

    def create_page(self, page):
        if self.create_error:
            raise self.create_error
        self.created.append(dict(page))

    def delete_page(self, knowledge_base_id, slug):
        self.deleted.append((knowledge_base_id, slug))
        error = self.delete_errors.get(slug)
        if error:
            raise error

    def update_auto_linked_content(self, page):
        self.updated.append((page["slug"], page["content"]))
        error = self.update_errors.get(page["slug"])
        if error:
            raise error

    def inject_cross_links(self, knowledge_base_id, slugs):
        self.crosslinks.append((knowledge_base_id, tuple(slugs)))

    def rebuild_index_page(self, knowledge_base_id):
        self.rebuilt.append(knowledge_base_id)


def _page(kb_id="kb-1", slug="entity/old", in_links=()):
    return {
        "tenant_id": 7,
        "knowledge_base_id": kb_id,
        "slug": slug,
        "title": "Old title",
        "summary": "Summary",
        "content": "Page body",
        "page_type": "entity",
        "status": "published",
        "aliases": ["Old alias"],
        "parent_slug": "entity/parent",
        "folder_id": "folder-1",
        "sort_order": 3,
        "source_refs": ["doc-1|Source"],
        "chunk_refs": ["chunk-1"],
        "in_links": list(in_links),
        "page_metadata": [{"key": "value"}],
    }


def _tool(service, kb_ids=("kb-1",), routes=None):
    return WikiRenamePageTool(service, kb_ids, route_resolver=routes)


def test_rename_copies_page_metadata_cascades_links_and_refreshes_routes():
    routes = WikiRouteResolver()
    routes.remember("entity/old", "kb-1")
    service = WikiRenameServiceStub({
        ("kb-1", "entity/old"): _page(in_links=["concept/uses"]),
        ("kb-1", "concept/uses"): {
            "knowledge_base_id": "kb-1",
            "slug": "concept/uses",
            "content": "[[entity/old]] and [[entity/old|Old title]]",
        },
    })

    result = _tool(service, routes=routes).execute({"slug": "entity/old", "new_slug": "Entity/New Name"})

    assert result.success
    assert service.created == [_page(slug="entity/new-name", in_links=["concept/uses"])]
    assert service.updated == [(
        "concept/uses", "[[entity/new-name]] and [[entity/new-name|Old title]]"
    )]
    assert service.deleted == [("kb-1", "entity/old")]
    assert service.crosslinks == [("kb-1", ("entity/new-name",))]
    assert service.rebuilt == ["kb-1"]
    assert not routes.scopes_for_slug("entity/old", (WikiScope("kb-1"),))
    assert routes.scopes_for_slug("entity/new-name", (WikiScope("kb-1"),))


def test_rename_rolls_back_links_and_removes_new_page_if_link_update_fails():
    service = WikiRenameServiceStub({
        ("kb-1", "entity/old"): _page(in_links=["a/page", "b/page"]),
        ("kb-1", "a/page"): {"slug": "a/page", "content": "[[entity/old]]"},
        ("kb-1", "b/page"): {"slug": "b/page", "content": "[[entity/old]]"},
    }, update_errors={"b/page": RuntimeError("update failed")})

    result = _tool(service).execute({"slug": "entity/old", "new_slug": "entity/new"})

    assert not result.success and "update incoming page b/page" in result.error
    assert service.updated == [
        ("a/page", "[[entity/new]]"),
        ("b/page", "[[entity/new]]"),
        ("a/page", "[[entity/old]]"),
    ]
    assert service.deleted == [("kb-1", "entity/new")]


def test_rename_rolls_back_cascade_and_deletes_new_page_if_old_delete_fails():
    service = WikiRenameServiceStub({
        ("kb-1", "entity/old"): _page(in_links=["a/page"]),
        ("kb-1", "a/page"): {"slug": "a/page", "content": "[[entity/old]]"},
    }, delete_errors={"entity/old": RuntimeError("delete failed")})

    result = _tool(service).execute({"slug": "entity/old", "new_slug": "entity/new"})

    assert not result.success and "delete failed" in result.error
    assert service.updated == [("a/page", "[[entity/new]]"), ("a/page", "[[entity/old]]")]
    assert service.deleted == [("kb-1", "entity/old"), ("kb-1", "entity/new")]


def test_rename_checks_ambiguity_scope_new_slug_and_cancellation():
    ambiguous_service = WikiRenameServiceStub({
        ("kb-1", "entity/old"): _page("kb-1", in_links=()),
        ("kb-2", "entity/old"): _page("kb-2", in_links=()),
    })
    ambiguous = _tool(ambiguous_service, ("kb-1", "kb-2")).execute({
        "slug": "entity/old", "new_slug": "entity/new",
    })
    same_slug = _tool(WikiRenameServiceStub({("kb-1", "entity/old"): _page()})).execute({
        "slug": "Entity/Old", "new_slug": "entity/old",
    })
    outside = _tool(WikiRenameServiceStub(), ("kb-1",)).execute({
        "slug": "entity/old", "new_slug": "entity/new", "knowledge_base_id": "kb-2",
    })
    service = WikiRenameServiceStub()
    event = Event()
    event.set()
    cancelled = WikiRenamePageToolSet(service, ["kb-1"]).handlers[TOOL_WIKI_RENAME_PAGE].execute_with_context(
        {"slug": "entity/old", "new_slug": "entity/new"},
        ToolCallContext("rename-1", 1, cancellation_event=event),
    )

    assert not ambiguous.success and "multiple knowledge bases" in ambiguous.error
    assert not same_slug.success and "must be different" in same_slug.error
    assert not outside.success and "writable wiki scope" in outside.error
    assert not cancelled.success and "cancelled" in cancelled.error
    assert service.created == []
