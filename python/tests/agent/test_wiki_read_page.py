from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.agent.wiki_search import WikiRouteResolver
from rag_agentic.agent.wiki_read_page import (
    TOOL_WIKI_READ_PAGE,
    bind_wiki_read_page_tools,
    render_index_overview_for_agent,
)


class WikiReadPageStub:
    def __init__(self, pages=None, errors=None, overview=None):
        self.pages = pages or {}
        self.errors = errors or {}
        self.overview = overview
        self.calls = []
        self.overview_calls = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        self.calls.append((knowledge_base_id, slug))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.pages.get((knowledge_base_id, slug))

    def get_index_view(self, knowledge_base_id, limit):
        self.overview_calls.append((knowledge_base_id, limit))
        return self.overview


def _page(kb="kb-1", slug="concept/a", **changes):
    page = {
        "knowledge_base_id": kb,
        "slug": slug,
        "title": slug,
        "page_type": "concept",
        "aliases": ["alias-a"],
        "summary": "summary text",
        "content": "The full page body.",
        "source_refs": ["doc-1|Source title"],
        "out_links": [],
        "in_links": [],
    }
    page.update(changes)
    return page


def _tool(service, scopes=None, *, routes=None, budget=24_000, get_tags=None):
    return bind_wiki_read_page_tools(
        service,
        [WikiScope("kb-1")] if scopes is None else scopes,
        route_resolver=routes,
        output_budget=budget,
        get_knowledge_tags=get_tags,
    )


def test_runtime_tool_reads_page_metadata_sources_and_link_summaries():
    page = _page(out_links=["concept/linked"])
    linked = _page(slug="concept/linked", summary="linked summary")
    service = WikiReadPageStub({("kb-1", "concept/a"): page, ("kb-1", "concept/linked"): linked})
    tools = _tool(service)

    result = tools.handlers[TOOL_WIKI_READ_PAGE].execute_with_context(
        {"slugs": ["concept/a"]}, ToolCallContext("call-1", 1)
    )

    assert result.success
    assert "<knowledge_base_id>kb-1</knowledge_base_id>" in result.output
    assert "<source knowledge_id=\"doc-1\">Source title</source>" in result.output
    assert "[[concept/linked]] (linked summary)" in result.output
    assert result.data["found_kbs"]["concept/a"] == ["kb-1"]
    assert result.data["found_kbs"]["concept/linked"] == ["kb-1"]


def test_runtime_tool_deduplicates_alias_argument_and_reports_ambiguous_slugs():
    service = WikiReadPageStub({
        ("kb-1", "same"): _page("kb-1", "same"),
        ("kb-2", "same"): _page("kb-2", "same"),
    })
    tools = _tool(service, [WikiScope("kb-1"), WikiScope("kb-2")])

    result = tools.handlers[TOOL_WIKI_READ_PAGE].execute_with_context(
        {"slugs": ["same", "same"], "slug": "same"}, ToolCallContext("call-1", 1)
    )

    assert result.success
    assert result.output.count("<wiki_page>") == 2
    assert result.data["ambiguous_slugs"] == {"same": ["kb-1", "kb-2"]}
    assert service.calls[:2] == [("kb-1", "same"), ("kb-2", "same")]


def test_cached_route_orders_lookups_but_does_not_hide_an_ambiguous_match():
    routes = WikiRouteResolver()
    routes.remember("same", "kb-2")
    service = WikiReadPageStub({
        ("kb-1", "same"): _page("kb-1", "same"),
        ("kb-2", "same"): _page("kb-2", "same"),
    })
    result = _tool(service, [WikiScope("kb-1"), WikiScope("kb-2")], routes=routes).tool.execute(
        {"slugs": ["same"]}
    )

    assert result.success
    assert result.data["ambiguous_slugs"] == {"same": ["kb-2", "kb-1"]}
    assert service.calls[:2] == [("kb-2", "same"), ("kb-1", "same")]


def test_read_page_applies_document_and_tag_scope_and_fails_closed_on_lookup_errors():
    service = WikiReadPageStub({
        ("kb-1", "outside"): _page(source_refs=["doc-outside|Other"]),
        ("kb-1", "tagged"): _page(slug="tagged", source_refs=["doc-tag|Tagged"]),
    })
    tools = _tool(
        service,
        [WikiScope("kb-1", tag_ids=("tag-1",))],
        get_tags=lambda ids: {"doc-tag": ["tag-1"]},
    )

    denied = tools.tool.execute({"slugs": ["outside"]})
    allowed = tools.tool.execute({"slugs": ["tagged"]})

    assert not denied.success
    assert "within the scope pinned by the user" in denied.error
    assert allowed.success
    assert "tagged" in allowed.output

    failed = _tool(WikiReadPageStub(errors={"kb-1": RuntimeError("database unavailable")})).tool.execute(
        {"slugs": ["broken"]}
    )
    assert not failed.success
    assert "database unavailable" in failed.error


def test_index_page_uses_bounded_live_overview_and_remembers_index_routes():
    overview = {
        "intro": "Welcome\n## Old inline directory\nOld page",
        "groups": [{
            "type": "concept",
            "total": 22,
            "items": [{"slug": "concept/top", "title": "Top", "summary": "Brief"}],
        }],
    }
    service = WikiReadPageStub(
        {("kb-1", "index"): _page(slug="index", page_type="index")}, overview=overview
    )
    routes = WikiRouteResolver()
    result = _tool(service, routes=routes).tool.execute({"slugs": ["index"]})

    assert result.success
    assert "Welcome" in result.output
    assert "Old inline directory" not in result.output
    assert "## Concept (22 total, showing top 1)" in result.output
    assert "[[concept/top|Top]] — Brief" in result.output
    assert service.overview_calls == [("kb-1", 20)]
    assert [scope.knowledge_base_id for scope in routes.scopes_for_slug(
        "concept/top", [WikiScope("kb-1")]
    )] == ["kb-1"]


def test_index_overview_reports_an_empty_wiki_and_supports_unknown_types():
    empty = render_index_overview_for_agent({"intro": "Intro", "groups": []})
    unknown = render_index_overview_for_agent({
        "groups": [{"type": "custom", "total": 1, "items": [{"slug": "x"}]}]
    })

    assert "No wiki pages yet" in empty
    assert "## custom (1)" in unknown
    assert "[[x|x]]" in unknown


def test_output_budget_keeps_page_blocks_paired_and_reports_trimmed_or_omitted_slugs():
    slugs = [f"concept/page-{index}" for index in range(5)]
    pages = {
        ("kb-1", slug): _page(slug=slug, content=(slug + " text ") + ("x" * 8_000))
        for slug in slugs
    }
    result = _tool(WikiReadPageStub(pages), budget=2_000).tool.execute({"slugs": slugs})
    rendered = result.output.count("<wiki_page>")
    truncated = result.data["truncated_slugs"]
    omitted = result.data["omitted_slugs"]

    assert result.success
    assert len(result.output) <= 2_000
    assert result.output.count("</wiki_page>") == rendered
    assert result.output.count("</content>") == rendered
    assert len(truncated) + len(omitted) == len(slugs)
    assert "<truncated_pages" in result.output or "<omitted_pages" in result.output
    assert all(slug in result.output for slug in omitted)


def test_many_page_tiny_ceilings_keep_every_slug_reported_and_markup_balanced():
    slugs = [f"concept/long-page-name-{index}" for index in range(20)]
    pages = {
        ("kb-1", slug): _page(slug=slug, content=slug + " " + ("x" * 8_000))
        for slug in slugs
    }

    for budget in (800, 1_000, 1_200):
        result = _tool(WikiReadPageStub(pages), budget=budget).tool.execute({"slugs": slugs})
        rendered = result.output.count("<wiki_page>")
        reported = result.data["truncated_slugs"] + result.data["omitted_slugs"]

        assert result.success
        assert len(result.output) <= budget
        assert result.output.count("</wiki_page>") == rendered
        assert result.output.count("</content>") == rendered
        assert len(reported) == len(slugs)
        assert len(result.data["omitted_slugs"]) == len(slugs) - rendered
        assert "more" in result.output or all(slug in result.output for slug in reported)


def test_compact_trailers_can_preserve_a_page_when_full_trailers_cannot_fit():
    slugs = [f"concept/compact-page-{index}" for index in range(12)]
    pages = {
        ("kb-1", slug): _page(slug=slug, content=slug + " " + ("x" * 8_000))
        for slug in slugs
    }

    for budget in (1_000, 1_200):
        result = _tool(WikiReadPageStub(pages), budget=budget).tool.execute({"slugs": slugs})

        assert result.success
        assert len(result.output) <= budget
        assert result.output.count("<wiki_page>") >= 1
        assert result.output.count("</wiki_page>") == result.output.count("<wiki_page>")
        assert result.data["truncated_slugs"]
        assert "wiki_write_page" in result.output


def test_resource_refs_are_reported_only_when_the_rendered_body_keeps_them():
    middle_ref = "resource://" + "m" * 22
    tail_ref = "resource://" + "t" * 22
    page = _page(content="head " + middle_ref + ("x" * 1_800) + tail_ref)
    result = _tool(
        WikiReadPageStub({("kb-1", "concept/a"): page}), budget=900
    ).tool.execute({"slugs": ["concept/a"]})

    assert result.success
    assert len(result.output) <= 900
    assert result.data["truncated_slugs"] == ["concept/a"]
    assert result.data.get("resource_references", []) == []


def test_link_summary_count_and_size_are_bounded():
    page = _page(out_links=[f"linked/{index}" for index in range(40)])
    pages = {("kb-1", "concept/a"): page}
    pages.update({
        ("kb-1", f"linked/{index}"): _page(
            slug=f"linked/{index}", summary="SUMMARY " + ("y" * 500)
        )
        for index in range(40)
    })
    result = _tool(WikiReadPageStub(pages)).tool.execute({"slugs": ["concept/a"]})

    assert result.success
    assert result.output.count("SUMMARY") == 20
    assert "y" * 151 not in result.output
    assert all(f"[[linked/{index}]]" in result.output for index in range(40))


def test_tiny_budget_returns_plain_bounded_note_and_cancellation_skips_storage():
    from threading import Event

    service = WikiReadPageStub({("kb-1", "page"): _page("kb-1", "page")})
    tiny = _tool(service, budget=40).tool.execute({"slugs": ["page"]})
    assert tiny.success
    assert len(tiny.output) <= 40
    assert "<wiki_page>" not in tiny.output

    service.calls.clear()
    tools = _tool(service)
    cancelled = Event()
    cancelled.set()
    result = tools.handlers[TOOL_WIKI_READ_PAGE].execute_with_context(
        {"slugs": ["page"]}, ToolCallContext("call-1", 1, cancellation_event=cancelled)
    )
    assert not result.success
    assert "cancelled" in result.error
    assert service.calls == []


def test_tool_is_not_registered_without_wiki_scope_and_missing_slug_fails():
    tools = _tool(WikiReadPageStub(), [])
    assert tools.definitions == []
    assert tools.handlers == {}

    missing = _tool(WikiReadPageStub()).tool.execute({"slugs": []})
    assert not missing.success
    assert "Missing 'slugs'" in missing.error
