from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.agent.wiki_issue_tools import (
    TOOL_WIKI_READ_ISSUE,
    WikiReadIssueTool,
    WikiReadIssueToolSet,
)


class WikiIssueStub:
    def __init__(self, issues=None, errors=None):
        self.issues = issues or {}
        self.errors = errors or {}
        self.calls = []

    def list_issues(self, knowledge_base_id, slug, status):
        self.calls.append((knowledge_base_id, slug, status))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return [
            issue for issue in self.issues.get(knowledge_base_id, [])
            if (not slug or issue.get("slug") == slug)
            and (not status or issue.get("status") == status)
        ]


def _issue(kb_id, issue_id="i-1", slug="concept/a", status="pending"):
    return {
        "id": issue_id,
        "knowledge_base_id": kb_id,
        "slug": slug,
        "status": status,
        "description": "review this page",
    }


def test_read_issue_by_id_searches_all_allowed_kbs_and_serializes_json():
    service = WikiIssueStub({"kb-1": [], "kb-2": [_issue("kb-2")]})
    tool = WikiReadIssueTool(service, [WikiScope("kb-1"), WikiScope("kb-2")])

    result = tool.execute({"issue_id": " i-1 "})

    assert result.success
    assert '"knowledge_base_id": "kb-2"' in result.output
    assert service.calls == [("kb-1", "", ""), ("kb-2", "", "")]


def test_read_issue_refuses_ambiguous_or_out_of_scope_ids():
    ambiguous = WikiReadIssueTool(
        WikiIssueStub({"kb-1": [_issue("kb-1")], "kb-2": [_issue("kb-2")]}),
        [WikiScope("kb-1"), WikiScope("kb-2")],
    ).execute({"issue_id": "i-1"})
    outside = WikiReadIssueTool(
        WikiIssueStub({"kb-1": [_issue("kb-1", issue_id="allowed")]}),
        [WikiScope("kb-1")],
    ).execute({"issue_id": "unknown"})

    assert not ambiguous.success
    assert "ambiguous across current Wiki scopes" in ambiguous.error
    assert not outside.success
    assert "not within the current Wiki scope" in outside.error


def test_read_issue_lists_pending_by_slug_and_checks_returned_kb_provenance():
    service = WikiIssueStub({
        "kb-1": [_issue("kb-1", issue_id="first")],
        "kb-2": [_issue("kb-2", issue_id="second")],
    })
    tool = WikiReadIssueTool(service, [WikiScope("kb-1"), WikiScope("kb-2")])
    listed = tool.execute({"slug": " concept/a "})
    mismatch = WikiReadIssueTool(
        WikiIssueStub({"kb-1": [_issue("kb-other")]}), [WikiScope("kb-1")]
    ).execute({"slug": "concept/a"})

    assert listed.success
    assert '"id": "first"' in listed.output
    assert '"id": "second"' in listed.output
    assert service.calls == [("kb-1", "concept/a", "pending"), ("kb-2", "concept/a", "pending")]
    assert not mismatch.success
    assert "returned knowledge base kb-other" in mismatch.error


def test_read_issue_reports_empty_lists_storage_errors_and_missing_arguments():
    empty = WikiReadIssueTool(WikiIssueStub(), [WikiScope("kb-1")]).execute({"slug": "absent"})
    failed = WikiReadIssueTool(
        WikiIssueStub(errors={"kb-1": RuntimeError("storage unavailable")}), [WikiScope("kb-1")]
    ).execute({"slug": "page"})
    missing = WikiReadIssueTool(WikiIssueStub(), [WikiScope("kb-1")]).execute({})
    unavailable = WikiReadIssueToolSet(WikiIssueStub(), [])

    assert empty.success
    assert empty.output == "No pending issues found for slug: absent"
    assert not failed.success and "storage unavailable" in failed.error
    assert not missing.success and "Either issue_id or slug is required" in missing.error
    assert unavailable.definitions == []
    assert unavailable.handlers == {}


def test_issue_handler_observes_turn_cancellation():
    from threading import Event

    event = Event()
    event.set()
    tools = WikiReadIssueToolSet(WikiIssueStub(), [WikiScope("kb-1")])

    result = tools.handlers[TOOL_WIKI_READ_ISSUE].execute_with_context(
        {"slug": "page"}, ToolCallContext("call-1", 1, cancellation_event=event)
    )

    assert not result.success
    assert "cancelled" in result.error
