from datetime import datetime, timezone

import pytest

from rag_agentic.application.conversation_search import (
    ConversationSearchApplicationService,
)
from rag_agentic.models.conversation_search import ConversationSearchMessage


def _message(message_id, session_id, role, content, *, request_id="request", title="Past", score=0):
    return ConversationSearchMessage(
        id=message_id,
        session_id=session_id,
        session_title=title,
        request_id=request_id,
        role=role,
        content=content,
        created_at=datetime(2025, 6, 7, tzinfo=timezone.utc),
        score=score,
    )


class Repository:
    def __init__(self, keyword=(), owned=None, partners=None, error=None):
        self.keyword = tuple(keyword)
        self.owned = owned
        self.partners = partners or {}
        self.error = error
        self.calls = []

    def search_messages_by_keyword(self, tenant_id, owner_id, query, limit):
        self.calls.append(("keyword", tenant_id, owner_id, query, limit))
        if self.error:
            raise self.error
        return self.keyword[:limit]

    def owned_session_ids(self, tenant_id, owner_id, session_ids):
        self.calls.append(("owned", tenant_id, owner_id, tuple(session_ids)))
        if self.owned is not None:
            return set(self.owned)
        return set(session_ids)

    def get_messages_by_request_ids(self, session_id, request_ids):
        self.calls.append(("partners", session_id, tuple(request_ids)))
        return self.partners.get(session_id, ())


class VectorSearch:
    def __init__(self, hits=(), error=None):
        self.hits = tuple(hits)
        self.error = error
        self.calls = []

    def search_messages(self, query, limit):
        self.calls.append((query, limit))
        if self.error:
            raise self.error
        return self.hits[:limit]


def test_conversation_search_fuses_vector_and_keyword_and_fetches_qa_partner():
    user = _message("user-1", "owned-session", "user", "Which deployment config did we use?")
    answer = _message("assistant-1", "owned-session", "assistant", "Use the staging profile.")
    repository = Repository(keyword=[user], partners={"owned-session": [answer]})
    vector = VectorSearch([user])
    service = ConversationSearchApplicationService(repository, vector)

    items = service.search_messages(
        "deployment config", tenant_id=4, owner_id="user-9", limit=5
    )

    assert items[0].query_content == user.content
    assert items[0].answer_content == answer.content
    assert items[0].session_id == "owned-session"
    assert items[0].match_type == "hybrid"
    assert repository.calls[0] == ("keyword", 4, "user-9", "deployment config", 15)
    assert repository.calls[1][0:3] == ("owned", 4, "user-9")
    assert repository.calls[-1] == ("partners", "owned-session", ("request",))
    assert vector.calls == [("deployment config", 5)]


def test_conversation_search_rechecks_session_ownership_before_pair_load():
    vector_hit = _message("vector-1", "someone-else", "user", "private history")
    repository = Repository(owned=())
    service = ConversationSearchApplicationService(repository, VectorSearch([vector_hit]))

    items = service.search_messages("history", tenant_id=4, owner_id="user-9", limit=3)

    assert items == ()
    assert repository.calls[1] == ("owned", 4, "user-9", ("someone-else",))
    assert not any(call[0] == "partners" for call in repository.calls)


def test_conversation_search_falls_back_to_keyword_when_vector_kb_fails():
    hit = _message("user-1", "session-1", "user", "the old setting")
    repository = Repository(keyword=[hit])
    vector = VectorSearch(error=RuntimeError("history index offline"))
    service = ConversationSearchApplicationService(repository, vector)

    result = service.search_messages("old setting", tenant_id=2, owner_id="alice", limit=1)

    assert len(result) == 1 and result[0].query_content == hit.content


@pytest.mark.parametrize(("tenant_id", "owner_id"), [(0, "alice"), (1, "")])
def test_conversation_search_requires_authenticated_owner_scope(tenant_id, owner_id):
    repository = Repository(keyword=[_message("m", "s", "user", "x")])
    service = ConversationSearchApplicationService(repository)

    with pytest.raises(PermissionError, match="authenticated tenant and owner"):
        service.search_messages("x", tenant_id=tenant_id, owner_id=owner_id, limit=5)
    assert repository.calls == []


def test_conversation_search_groups_messages_without_request_ids_as_standalone():
    standalone = _message("legacy", "session-1", "user", "Old legacy message", request_id="")
    service = ConversationSearchApplicationService(Repository(keyword=[standalone]))

    items = service.search_messages("legacy", tenant_id=1, owner_id="owner", limit=3)

    assert len(items) == 1
    assert items[0].request_id == ""
    assert items[0].query_content == standalone.content
