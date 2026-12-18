from rag_agentic.agent.wiki_scope import WikiSearchTarget
from rag_agentic.agent.wiki_replace_text import WikiReplaceTextTool


class WikiReplaceServiceStub:
    def __init__(self, page=None, error=None):
        self.page = page
        self.error = error
        self.calls = []

    def get_page_by_slug(self, knowledge_base_id, slug):
        return self.page

    def update_page(self, page, *, allow_shrink=False):
        self.calls.append((dict(page), allow_shrink))
        if self.error:
            raise self.error


class KnowledgeSourceStub:
    def __init__(self, records=None):
        self.records = records or {}

    def get_knowledge_by_id_only(self, knowledge_id):
        return self.records.get(knowledge_id)


def _page(content="old old", source_refs=("doc-old|Old title",)):
    return {
        "knowledge_base_id": "kb-1",
        "slug": "concept/example",
        "title": "Example",
        "content": content,
        "source_refs": list(source_refs),
    }


def _tool(service, **kwargs):
    return WikiReplaceTextTool(service, ["kb-1"], **kwargs)


def test_replace_exact_text_all_occurrences_and_allows_deliberate_page_shrink():
    service = WikiReplaceServiceStub(_page())

    result = _tool(service).execute({
        "slug": "Concept/Example", "old_text": "old", "new_text": "new",
    })

    assert result.success
    assert service.calls == [(_page("new new"), True)]
    assert result.data["replacement_count"] == 2
    assert result.data["data_change"]["operation"] == "wiki.replace_text"


def test_replace_clears_text_and_rebuilds_authorized_source_refs():
    service = WikiReplaceServiceStub(_page("remove me"))
    knowledge = KnowledgeSourceStub(records={
        "doc-1": {"id": "doc-1", "knowledge_base_id": "kb-doc", "file_name": "Source.pdf"},
    })
    tool = _tool(
        service,
        knowledge_service=knowledge,
        search_targets=[WikiSearchTarget("knowledge", "kb-doc", tenant_id=1, knowledge_ids=("doc-1",))],
    )

    result = tool.execute({
        "slug": "concept/example",
        "old_text": "remove me",
        "new_text": "",
        "source_refs": ["doc-1|untrusted", "doc-1"],
    })

    assert result.success
    assert service.calls[0][0]["content"] == ""
    assert service.calls[0][0]["source_refs"] == ["doc-1|Source.pdf"]
    assert service.calls[0][1] is True


def test_replace_rejects_missing_matches_invalid_targets_and_untrusted_sources():
    service = WikiReplaceServiceStub(_page())
    tool = _tool(service)
    missing = tool.execute({"slug": "concept/example", "old_text": "absent", "new_text": "x"})
    invalid = tool.execute({"knowledge_base_id": "kb-outside", "slug": "concept/example", "old_text": "old", "new_text": "x"})
    no_scope = _tool(
        service,
        knowledge_service=KnowledgeSourceStub(records={
            "doc-outside": {"id": "doc-outside", "knowledge_base_id": "kb-doc"},
        }),
        search_targets=[WikiSearchTarget("knowledge", "kb-doc", tenant_id=1, knowledge_ids=("doc-allowed",))],
    ).execute({
        "slug": "concept/example", "old_text": "old", "new_text": "x", "source_refs": ["doc-outside"],
    })

    assert not missing.success and "old_text not found" in missing.error
    assert not invalid.success and "writable wiki scope" in invalid.error
    assert not no_scope.success and "@mention scope" in no_scope.error
    assert service.calls == []


def test_replace_rejects_empty_search_string_and_reports_storage_errors():
    invalid = _tool(WikiReplaceServiceStub(_page())).execute({
        "slug": "concept/example", "old_text": "", "new_text": "x",
    })
    failed = _tool(WikiReplaceServiceStub(_page(), RuntimeError("database offline"))).execute({
        "slug": "concept/example", "old_text": "old", "new_text": "x",
    })

    assert not invalid.success and "old_text is required" in invalid.error
    assert not failed.success and "database offline" in failed.error
