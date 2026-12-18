from threading import Event

from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.wiki_scope import WikiScope
from rag_agentic.agent.wiki_update_issue import (
    TOOL_WIKI_UPDATE_ISSUE,
    WikiUpdateIssueTool,
    WikiUpdateIssueToolSet,
)


class WikiIssueServiceStub:
    def __init__(self, issues=None, errors=None, update_error=None):
        self.issues = issues or {}
        self.errors = errors or {}
        self.update_error = update_error
        self.list_calls = []
        self.updates = []

    def list_issues(self, knowledge_base_id, slug, status):
        self.list_calls.append((knowledge_base_id, slug, status))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return self.issues.get(knowledge_base_id, [])

    def update_issue_status(self, knowledge_base_id, issue_id, status):
        self.updates.append((knowledge_base_id, issue_id, status))
        if self.update_error:
            raise self.update_error


def _issue(kb_id, issue_id="i1"):
    return {"id": issue_id, "knowledge_base_id": kb_id, "slug": "concept/page", "status": "pending"}


def test_update_resolves_issue_inside_allowed_wiki_scope_then_changes_status():
    service = WikiIssueServiceStub({"kb-2": [_issue("kb-2")]})
    tool = WikiUpdateIssueTool(service, [WikiScope("kb-1"), WikiScope("kb-2")])

    result = tool.execute({"issue_id": "i1", "status": "resolved"})

    assert result.success
    assert service.updates == [("kb-2", "i1", "resolved")]
    assert service.list_calls == [("kb-1", "", ""), ("kb-2", "", "")]
    assert result.data["data_change"]["ids"] == {"knowledge_base_id": ["kb-2"]}


def test_update_rejects_unknown_ambiguous_and_misrouted_issue_ids():
    missing = WikiUpdateIssueTool(WikiIssueServiceStub(), [WikiScope("kb-1")]).execute({
        "issue_id": "unknown", "status": "resolved",
    })
    ambiguous = WikiUpdateIssueTool(WikiIssueServiceStub({
        "kb-1": [_issue("kb-1")], "kb-2": [_issue("kb-2")],
    }), [WikiScope("kb-1"), WikiScope("kb-2")]).execute({
        "issue_id": "i1", "status": "resolved",
    })
    wrong_owner = WikiUpdateIssueTool(WikiIssueServiceStub({
        "kb-1": [_issue("kb-outside")],
    }), [WikiScope("kb-1")]).execute({"issue_id": "i1", "status": "resolved"})

    assert not missing.success and "not within the current Wiki scope" in missing.error
    assert not ambiguous.success and "ambiguous" in ambiguous.error
    assert not wrong_owner.success and "while resolving allowed scope" in wrong_owner.error


def test_update_checks_status_and_propagates_list_or_write_failures():
    invalid = WikiUpdateIssueTool(WikiIssueServiceStub(), [WikiScope("kb-1")]).execute({
        "issue_id": "i1", "status": "deleted",
    })
    list_error = WikiUpdateIssueTool(WikiIssueServiceStub(errors={
        "kb-1": RuntimeError("storage offline"),
    }), [WikiScope("kb-1")]).execute({"issue_id": "i1", "status": "resolved"})
    write_error = WikiUpdateIssueTool(WikiIssueServiceStub({
        "kb-1": [_issue("kb-1")],
    }, update_error=RuntimeError("write failed")), [WikiScope("kb-1")]).execute({
        "issue_id": "i1", "status": "ignored",
    })

    assert not invalid.success and "status must be one of" in invalid.error
    assert not list_error.success and "storage offline" in list_error.error
    assert not write_error.success and "write failed" in write_error.error


def test_update_handler_honors_cancellation_and_empty_scope():
    service = WikiIssueServiceStub({"kb-1": [_issue("kb-1")]})
    empty = WikiUpdateIssueToolSet(service, [])
    tools = WikiUpdateIssueToolSet(service, [WikiScope("kb-1")])
    event = Event()
    event.set()
    result = tools.handlers[TOOL_WIKI_UPDATE_ISSUE].execute_with_context(
        {"issue_id": "i1", "status": "resolved"},
        ToolCallContext("update-1", 1, cancellation_event=event),
    )

    assert empty.definitions == [] and empty.handlers == {}
    assert not result.success and "cancelled" in result.error
    assert service.updates == []
