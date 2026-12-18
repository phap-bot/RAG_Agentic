from threading import Event

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope, WikiSearchTarget
from rag_agentic.agent.wiki_search import (
    TOOL_WIKI_SEARCH,
    WikiRouteResolver,
    WikiPageAmbiguousError,
    WikiPageNotFoundInScopeError,
    WikiSearchTool,
    bind_wiki_search_tools,
    bind_wiki_search_tools_from_targets,
    resolve_unique_wiki_page,
)


class WikiSearchStub:
    def __init__(self, results=None, errors=None):
        self.results = results or {}
        self.errors = errors or {}
        self.calls = []

    def search_pages(self, knowledge_base_id, pattern, limit):
        self.calls.append(("regex", knowledge_base_id, pattern, limit))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.results.get(knowledge_base_id, [])[:limit]

    def search_pages_literal(self, knowledge_base_id, query, limit):
        self.calls.append(("literal", knowledge_base_id, query, limit))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.results.get(knowledge_base_id, [])[:limit]


def _page(kb="kb-1", slug="concept/target", **changes):
    page = {
        "knowledge_base_id": kb,
        "slug": slug,
        "title": slug,
        "page_type": "concept",
        "content": "A target page has useful context.",
        "summary": "short summary",
        "aliases": [],
        "source_refs": [],
        "in_links": [],
        "out_links": [],
    }
    page.update(changes)
    return page


def test_search_keeps_regex_default_and_falls_back_to_literal_for_invalid_query():
    service = WikiSearchStub()
    tool = WikiSearchTool(service, [WikiScope("kb-1")])

    regex_result = tool.execute({"query": "stardust|skyvault"})
    literal_result = tool.execute({"query": "C++"})
    forced_literal = tool.execute({"query": "a.b", "regex": False})
    invalid_regex = tool.execute({"query": "C++", "regex": True})

    assert regex_result.success and literal_result.success and forced_literal.success
    assert not invalid_regex.success
    assert "invalid regular expression" in invalid_regex.error
    assert service.calls == [
        ("regex", "kb-1", "stardust|skyvault", 10),
        ("literal", "kb-1", "C++", 10),
        ("literal", "kb-1", "a.b", 10),
    ]


def test_scoped_search_overfetches_filters_before_per_kb_limit_and_remembers_routes():
    pages = [
        _page(slug=f"other/{index}", content="target", source_refs=["doc-other|Other"])
        for index in range(3)
    ]
    pages.append(
        _page(
            slug="wanted",
            title="Wanted",
            content="target",
            source_refs=["doc-wanted|Wanted"],
            out_links=["linked/page"],
        )
    )
    service = WikiSearchStub({"kb-1": pages})
    routes = WikiRouteResolver()
    tool = WikiSearchTool(
        service,
        [WikiScope("kb-1", knowledge_ids=("doc-wanted",))],
        route_resolver=routes,
    )

    result = tool.execute({"query": "target", "limit": 2})

    assert result.success
    assert "wanted" in result.output
    assert result.data["found_kbs"]["wanted"] == ["kb-1"]
    assert [scope.knowledge_base_id for scope in routes.scopes_for_slug(
        "linked/page", [WikiScope("kb-2"), WikiScope("kb-1")]
    )] == ["kb-1"]
    assert service.calls[0] == ("regex", "kb-1", "target", 10)


def test_requested_knowledge_base_outside_scope_is_rejected_before_storage_reads():
    service = WikiSearchStub()
    tool = WikiSearchTool(service, [WikiScope("kb-1")])

    result = tool.execute({"query": "target", "knowledge_base_ids": ["kb-outside"]})

    assert not result.success
    assert "not within the current wiki scope" in result.error
    assert service.calls == []


def test_search_applies_tag_scope_and_rejects_a_result_from_another_kb():
    service = WikiSearchStub(
        {
            "kb-1": [
                _page(source_refs=["doc-tagged|Title"]),
                _page(kb="kb-other", slug="outside", source_refs=["doc-tagged|Title"]),
            ]
        }
    )
    tool = WikiSearchTool(
        service,
        [WikiScope("kb-1", tag_ids=("tag-allowed",))],
        get_knowledge_tags=lambda ids: {"doc-tagged": [{"id": "tag-allowed"}]},
    )

    result = tool.execute({"query": "target"})

    assert result.success
    assert "concept/target" in result.output
    assert "[[outside|outside]]" not in result.output
    assert "returned KB kb-other" in result.output


def test_queries_legacy_alias_dedup_and_repeated_pages_omit_repeated_summary():
    service = WikiSearchStub({"kb-1": [_page(summary="private summary")]})
    tool = WikiSearchTool(service, [WikiScope("kb-1")])

    first = tool.execute({"query": ["target", "target"], "queries": ["target"]})
    repeated = tool.execute({"query": "target"})

    assert first.success and repeated.success
    assert "private summary" in first.output
    assert "summary omitted, already seen" in repeated.output
    assert len(service.calls) == 2


def test_all_backend_failures_return_failure_and_partial_failures_are_reported():
    failed = WikiSearchTool(
        WikiSearchStub(errors={"kb-1": RuntimeError("database unavailable")}),
        [WikiScope("kb-1")],
    ).execute({"query": "target"})
    assert not failed.success
    assert "database unavailable" in failed.error

    partial = WikiSearchTool(
        WikiSearchStub(
            results={"kb-2": [_page(kb="kb-2")]},
            errors={"kb-1": RuntimeError("temporary outage")},
        ),
        [WikiScope("kb-1"), WikiScope("kb-2")],
    ).execute({"query": "target"})
    assert partial.success
    assert "target" in partial.output
    assert "temporary outage" in partial.output


def test_output_budget_keeps_resource_refs_only_when_their_text_survives():
    omitted_ref = "resource://" + "a" * 22
    retained_ref = "resource://" + "b" * 22
    page = _page(
        summary="x" * 900 + omitted_ref + "y" * 900,
        content="target " + retained_ref,
    )
    result = WikiSearchTool(
        WikiSearchStub({"kb-1": [page]}), [WikiScope("kb-1")], output_budget=500
    ).execute({"query": "target"})

    assert result.success
    assert len(result.output) <= 500
    assert result.data["resource_references"] == [
        {"knowledge_base_id": "kb-1", "url": retained_ref}
    ]


def test_runtime_tool_set_binds_definition_and_scoped_handler():
    tools = bind_wiki_search_tools(
        WikiSearchStub({"kb-1": [_page()]}), [WikiScope("kb-1")]
    )

    assert [item.function.name for item in tools.definitions] == [TOOL_WIKI_SEARCH]
    assert set(tools.handlers) == {TOOL_WIKI_SEARCH}
    definition = tools.definitions[0].function
    assert definition.parameters["required"] == ["query"]
    result = tools.handlers[TOOL_WIKI_SEARCH].execute_with_context(
        {"query": "target"}, ToolCallContext("call-1", 1)
    )
    assert result.success
    assert "concept/target" in result.output


def test_runtime_tool_is_disabled_without_resolved_wiki_scope():
    tools = bind_wiki_search_tools(WikiSearchStub(), [])

    assert tools.definitions == []
    assert tools.handlers == {}


def test_runtime_binder_builds_scope_from_server_targets_and_wiki_capabilities():
    service = WikiSearchStub({"kb-1": [_page(source_refs=["doc-allowed|source"])]})
    tools = bind_wiki_search_tools_from_targets(
        service,
        [WikiSearchTarget("knowledge", "kb-1", knowledge_ids=("doc-allowed",))],
        ["kb-1", "kb-not-wiki"],
    )

    assert len(tools.definitions) == 1
    assert tools.handlers[TOOL_WIKI_SEARCH].execute_with_context(
        {"query": "target"}, ToolCallContext("call-1", 1)
    ).success
    assert [call[1] for call in service.calls] == ["kb-1"]


def test_runtime_wiki_search_observes_turn_cancellation_before_storage_read():
    service = WikiSearchStub()
    tools = bind_wiki_search_tools(service, [WikiScope("kb-1")])
    cancelled = Event()
    cancelled.set()

    result = tools.handlers[TOOL_WIKI_SEARCH].execute_with_context(
        {"query": "target"}, ToolCallContext("call-1", 1, cancellation_event=cancelled)
    )

    assert not result.success
    assert result.error == "wiki search cancelled"
    assert service.calls == []


class WikiPageRouteStub:
    def __init__(self, pages=None, errors=None):
        self.pages = pages or {}
        self.errors = errors or {}
        self.calls = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        self.calls.append((knowledge_base_id, slug))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.pages.get((knowledge_base_id, slug))


def test_slug_route_cache_orders_lookups_without_hiding_ambiguous_pages():
    routes = WikiRouteResolver()
    routes.remember("same", "kb-2")
    service = WikiPageRouteStub({
        ("kb-1", "same"): _page("kb-1", "same"),
        ("kb-2", "same"): _page("kb-2", "same"),
    })

    try:
        resolve_unique_wiki_page(
            service, " same ", [WikiScope("kb-1"), WikiScope("kb-2")], routes
        )
    except WikiPageAmbiguousError as exc:
        assert "kb-2, kb-1" in str(exc)
    else:
        raise AssertionError("ambiguous slug should fail closed")

    assert service.calls == [("kb-2", "same"), ("kb-1", "same")]


def test_slug_route_returns_the_single_allowed_hit_and_remembers_its_neighbours():
    routes = WikiRouteResolver()
    service = WikiPageRouteStub({
        ("kb-1", "same"): _page("kb-1", "same", out_links=["neighbor"]),
    })

    page, kb_id = resolve_unique_wiki_page(
        service, "same", [WikiScope("kb-1"), WikiScope("kb-2")], routes
    )

    assert page["slug"] == "same"
    assert kb_id == "kb-1"
    assert [scope.knowledge_base_id for scope in routes.scopes_for_slug(
        "neighbor", [WikiScope("kb-2"), WikiScope("kb-1")]
    )] == ["kb-1"]
    assert service.calls == [("kb-1", "same"), ("kb-2", "same")]


def test_slug_route_reports_missing_pages_and_backend_failures():
    routes = WikiRouteResolver()
    missing = WikiPageRouteStub()
    try:
        resolve_unique_wiki_page(missing, "absent", [WikiScope("kb-1")], routes)
    except WikiPageNotFoundInScopeError:
        pass
    else:
        raise AssertionError("missing page should produce a scoped not-found error")

    failed = WikiPageRouteStub(errors={"kb-1": RuntimeError("database unavailable")})
    try:
        resolve_unique_wiki_page(failed, "page", [WikiScope("kb-1")], routes)
    except RuntimeError as exc:
        assert "database unavailable" in str(exc)
    else:
        raise AssertionError("backend errors should propagate")

    wrong_kb = WikiPageRouteStub({
        ("kb-1", "page"): _page("kb-other", "page"),
    })
    try:
        resolve_unique_wiki_page(wrong_kb, "page", [WikiScope("kb-1")], routes)
    except RuntimeError as exc:
        assert "returned knowledge base kb-other" in str(exc)
    else:
        raise AssertionError("a page from another KB must be rejected")
