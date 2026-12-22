from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_model_selection import ChatModelRequestPolicy
from rag_agentic.application.chat_pipeline import EventManager
from rag_agentic.application.knowledge_qa_orchestration import KnowledgeQARunner
from rag_agentic.application.knowledge_qa_request import (
    KnowledgeQABuildResult,
    KnowledgeQASetupRequest,
)
from rag_agentic.application.knowledge_scope_resolution import KnowledgeScopeRequest
from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
)
from rag_agentic.application.session_knowledge_qa import KnowledgeQASessionService
from rag_agentic.application.session_turn_lease import SessionTurnLeaseCoordinator
from rag_agentic.application.session_turn_messages import SessionTurnMessageService


def test_session_service_orders_lease_persistence_and_qa_dispatch(monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    timeline = []

    class Gate:
        def hold_send(self, session_id):
            timeline.append(("hold", session_id))
            return lambda: timeline.append(("release", session_id))

        def rewind_held(self, _session_id):
            return False

    coordinator = SessionTurnLeaseCoordinator(Gate())
    setup_chat = ChatManage()

    def build(request, _settings, _dependencies):
        timeline.append(
            ("qa-setup", request.user_message_id, request.assistant_message_id, request.turn_lease_held)
        )
        setup_chat.session_id = request.session_id
        setup_chat.message_id = request.assistant_message_id
        setup_chat.user_message_id = request.user_message_id
        setup_chat.query = request.query
        return KnowledgeQABuildResult(setup_chat)

    monkeypatch.setattr(
        "rag_agentic.application.knowledge_qa_orchestration.build_knowledge_qa_chat_manage",
        build,
    )
    runner = KnowledgeQARunner(
        EventManager(), turn_lease_coordinator=coordinator
    )
    service = KnowledgeQASessionService(
        runner,
        SessionTurnMessageService(repository),
        turn_leases=coordinator,
    )
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(),
        model_policy=ChatModelRequestPolicy(),
        session_id="session-qa",
        session_tenant_id=17,
        session_owner_id="alice",
        query="model question",
        request_id="request-qa",
        effective_tenant_id=23,
        agent={"config": {"sandbox_config_id": "sandbox-config"}},
    )

    result = service.run_request(
        "request-context",
        request,
        object(),
        object(),
        user_content="typed question",
        user_message=ConversationMessage(
            "",
            "session-qa",
            "user",
            "typed question",
            images=({"url": "storage://image", "caption": "chart"},),
            attachments=(
                {
                    "id": "doc-1",
                    "file_name": "report.pdf",
                    "url": "storage://private",
                },
            ),
            channel="web",
            execution_context={"web_search_enabled": True},
        ),
    )

    assert result.setup.chat_manage is setup_chat
    assert timeline[0] == ("hold", "session-qa")
    assert timeline[1][0] == "qa-setup"
    assert timeline[1][1] and timeline[1][2]
    assert timeline[1][3] is True
    assert timeline[-1] == ("release", "session-qa")
    assert timeline.count(("hold", "session-qa")) == 1
    user = repository.get_message("session-qa", setup_chat.user_message_id)
    assert user is not None and user.content == "typed question"
    assert user.images == ({"url": "storage://image", "caption": "chart"},)
    assert user.attachments == ({"id": "doc-1", "file_name": "report.pdf"},)
    assert user.channel == "web"
    assert user.execution_context == {"web_search_enabled": True}
    assistant = repository.get_message("session-qa", setup_chat.message_id)
    assert assistant is not None and not assistant.is_completed
    engine.dispose()


def test_session_service_respects_lease_already_held_by_transport(monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    calls = []

    class Coordinator:
        def reject_send_if_rewinding(self, *_args):
            calls.append("check")

        def hold_sandbox_turn(self, *_args, **_kwargs):
            calls.append("hold")
            return "context", lambda: calls.append("release")

    monkeypatch.setattr(
        "rag_agentic.application.knowledge_qa_orchestration.build_knowledge_qa_chat_manage",
        lambda request, *_: KnowledgeQABuildResult(
            ChatManage(
                session_id=request.session_id,
                message_id=request.assistant_message_id,
                user_message_id=request.user_message_id,
            )
        ),
    )
    service = KnowledgeQASessionService(
        KnowledgeQARunner(EventManager()),
        SessionTurnMessageService(repository),
        turn_leases=Coordinator(),
    )
    request = KnowledgeQASetupRequest(
        scope=KnowledgeScopeRequest(),
        model_policy=ChatModelRequestPolicy(),
        session_id="session-preheld",
        session_tenant_id=17,
        session_owner_id="alice",
        query="question",
        turn_lease_held=True,
    )

    service.run_request("context", request, object(), object())

    assert calls == []
    engine.dispose()
