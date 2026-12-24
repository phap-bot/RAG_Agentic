from concurrent.futures import CancelledError
from threading import Event
from types import SimpleNamespace

import pytest

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import (
    CHAT_COMPLETION_STREAM,
    ERR_SEARCH_NOTHING,
    LOAD_HISTORY,
    MEMORY_RECALL,
    QUERY_UNDERSTAND,
    WEB_FETCH,
    EventManager,
)
from rag_agentic.application.knowledge_qa_orchestration import (
    KnowledgeQAPipelinePlugins,
    KnowledgeQARunner,
    build_knowledge_qa_plan,
    compose_knowledge_qa_runner,
    has_knowledge_retrieval_scope,
)
from rag_agentic.application.knowledge_qa_request import KnowledgeQABuildResult
from rag_agentic.application import knowledge_qa_orchestration
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.query_understanding import ConversationAttachment


class RecordingPlugin:
    def __init__(self, event_type, calls):
        self.event_type = event_type
        self.calls = calls

    def activation_events(self):
        return [self.event_type]

    def on_event(self, context, event_type, chat_manage, next_plugin):
        self.calls.append(event_type)
        return next_plugin()


def test_plan_matches_go_pure_chat_branch_and_assembles_user_content():
    state = ChatManage(
        query="question",
        max_rounds=3,
        image_description="image text",
        chat_model_supports_vision=False,
        quoted_context="quoted message",
        attachments=[
            ConversationAttachment(
                file_name="notes.txt",
                file_type="text/plain",
                file_size=1024,
                content="attachment body",
            )
        ],
    )

    plan = build_knowledge_qa_plan(state)

    assert plan.stages == (
        LOAD_HISTORY,
        MEMORY_RECALL,
        CHAT_COMPLETION_STREAM,
    )
    assert not plan.has_knowledge_scope
    assert not plan.uses_retrieval
    assert state.user_content.startswith(
        "question\n\n[用户上传图片内容]\nimage text\n\nquoted message"
    )
    assert '<attachment index="1" name="notes.txt">' in state.user_content
    assert "attachment body" in state.user_content


def test_plan_includes_rag_stages_for_tag_only_search_target():
    state = ChatManage(
        search_targets=[
            KnowledgeSearchTarget(
                knowledge_base_id="kb-1",
                tenant_id=17,
                tag_ids=("tag-1",),
            )
        ],
        max_rounds=2,
        web_search_enabled=True,
        data_analysis_enabled=True,
    )

    plan = build_knowledge_qa_plan(state)

    assert has_knowledge_retrieval_scope(state)
    assert plan.has_knowledge_scope
    assert plan.uses_retrieval
    assert plan.stages == (
        LOAD_HISTORY,
        MEMORY_RECALL,
        QUERY_UNDERSTAND,
        "chunk_search_parallel",
        "chunk_rerank",
        WEB_FETCH,
        "chunk_merge",
        "filter_top_k",
        "data_analysis",
        "into_chat_message",
        CHAT_COMPLETION_STREAM,
    )


def test_plan_uses_retrieval_when_only_web_search_is_enabled():
    plan = build_knowledge_qa_plan(ChatManage(web_search_enabled=True))

    assert not plan.has_knowledge_scope
    assert plan.uses_retrieval
    assert WEB_FETCH in plan.stages
    assert QUERY_UNDERSTAND in plan.stages


def test_composed_runner_registers_rag_plugins_in_pipeline_order():
    calls = []
    runner = compose_knowledge_qa_runner(
        KnowledgeQAPipelinePlugins(
            load_history=RecordingPlugin(LOAD_HISTORY, calls),
            memory_recall=RecordingPlugin(MEMORY_RECALL, calls),
            completion_stream=RecordingPlugin(CHAT_COMPLETION_STREAM, calls),
            query_understanding=RecordingPlugin(QUERY_UNDERSTAND, calls),
            chunk_search_parallel=RecordingPlugin("chunk_search_parallel", calls),
            rerank=RecordingPlugin("chunk_rerank", calls),
            web_fetch=RecordingPlugin(WEB_FETCH, calls),
            merge=RecordingPlugin("chunk_merge", calls),
            filter_top_k=RecordingPlugin("filter_top_k", calls),
            data_analysis=RecordingPlugin("data_analysis", calls),
            into_chat_message=RecordingPlugin("into_chat_message", calls),
        )
    )
    chat = ChatManage(
        knowledge_base_ids=["kb-1"],
        web_search_enabled=True,
        data_analysis_enabled=True,
    )

    assert runner.run(None, chat) is None
    assert calls == list(build_knowledge_qa_plan(chat).stages)


def test_plugin_composition_rejects_a_plugin_bound_to_the_wrong_event():
    calls = []
    with pytest.raises(ValueError, match="query_understanding.*query_understand"):
        KnowledgeQAPipelinePlugins(
            load_history=RecordingPlugin(LOAD_HISTORY, calls),
            memory_recall=RecordingPlugin(MEMORY_RECALL, calls),
            query_understanding=RecordingPlugin(CHAT_COMPLETION_STREAM, calls),
            chunk_search_parallel=RecordingPlugin("chunk_search_parallel", calls),
            rerank=RecordingPlugin("chunk_rerank", calls),
            web_fetch=RecordingPlugin(WEB_FETCH, calls),
            merge=RecordingPlugin("chunk_merge", calls),
            filter_top_k=RecordingPlugin("filter_top_k", calls),
            data_analysis=RecordingPlugin("data_analysis", calls),
            into_chat_message=RecordingPlugin("into_chat_message", calls),
            completion_stream=RecordingPlugin(CHAT_COMPLETION_STREAM, calls),
        )


def test_runner_emits_references_immediately_before_stream_stage():
    manager = EventManager()
    observed = []

    class StagePlugin:
        def activation_events(self):
            return [MEMORY_RECALL, CHAT_COMPLETION_STREAM]

        def on_event(self, context, event_type, chat_manage, next_plugin):
            observed.append(("stage", event_type))
            return next_plugin()

    manager.register(StagePlugin())
    runner = KnowledgeQARunner(
        manager,
        emit_references=lambda context, state: observed.append(("references", state)),
    )
    state = ChatManage(query="hi")

    assert runner.run("request", state) is None
    assert observed == [
        ("stage", MEMORY_RECALL),
        ("references", state),
        ("stage", CHAT_COMPLETION_STREAM),
    ]


def test_runner_resolves_request_then_runs_constructed_chat_state(monkeypatch):
    manager = EventManager()
    observed = []

    class StagePlugin:
        def activation_events(self):
            return [MEMORY_RECALL, CHAT_COMPLETION_STREAM]

        def on_event(self, context, event_type, chat_manage, next_plugin):
            observed.append((event_type, chat_manage.query))
            return next_plugin()

    manager.register(StagePlugin())
    state = ChatManage(query="resolved query")
    setup = KnowledgeQABuildResult(state, memory_enabled=False)
    factory_calls = []

    def build(request, settings, dependencies):
        factory_calls.append((request, settings, dependencies))
        return setup

    monkeypatch.setattr(
        knowledge_qa_orchestration, "build_knowledge_qa_chat_manage", build
    )
    request, settings, dependencies = object(), object(), object()
    runner = KnowledgeQARunner(manager)

    result = runner.run_request(
        "context", request, settings, dependencies
    )

    assert result.setup is setup
    assert result.plugin_error is None
    assert factory_calls == [(request, settings, dependencies)]
    assert observed == [
        (MEMORY_RECALL, "resolved query"),
        (CHAT_COMPLETION_STREAM, "resolved query"),
    ]


def test_run_request_holds_session_lease_around_setup_and_pipeline(monkeypatch):
    timeline = []

    class Coordinator:
        def reject_send_if_rewinding(self, context, session_id):
            timeline.append(("check-rewind", context, session_id))

        def hold_sandbox_turn(self, context, session_id, config_id, *, tenant_id):
            timeline.append(("hold", context, session_id, config_id, tenant_id))
            return "leased-context", lambda: timeline.append(("release", session_id))

    setup = KnowledgeQABuildResult(ChatManage(query="resolved"))
    monkeypatch.setattr(
        knowledge_qa_orchestration,
        "build_knowledge_qa_chat_manage",
        lambda *_: (timeline.append(("setup",)) or setup),
    )
    runner = KnowledgeQARunner(
        EventManager(), turn_lease_coordinator=Coordinator()
    )
    request = SimpleNamespace(
        turn_lease_held=False,
        session_id="session-lease",
        agent={"config": {"sandbox_config_id": "sandbox-1"}},
        effective_tenant_id=0,
        session_tenant_id=42,
    )

    result = runner.run_request("request-context", request, object(), object())

    assert result.setup is setup
    assert timeline == [
        ("check-rewind", "request-context", "session-lease"),
        ("hold", "request-context", "session-lease", "sandbox-1", 42),
        ("setup",),
        ("release", "session-lease"),
    ]


def test_run_request_releases_lease_when_setup_fails(monkeypatch):
    released = []

    class Coordinator:
        def reject_send_if_rewinding(self, *_args):
            return None

        def hold_sandbox_turn(self, *_args, **_kwargs):
            return "leased-context", lambda: released.append(True)

    def fail_setup(*_args):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(
        knowledge_qa_orchestration, "build_knowledge_qa_chat_manage", fail_setup
    )
    runner = KnowledgeQARunner(EventManager(), turn_lease_coordinator=Coordinator())
    request = SimpleNamespace(
        turn_lease_held=False,
        session_id="session-lease",
        agent=None,
        effective_tenant_id=0,
        session_tenant_id=42,
    )

    try:
        runner.run_request("context", request, object(), object())
    except RuntimeError as exc:
        assert str(exc) == "setup failed"
    else:
        raise AssertionError("setup failure should propagate")

    assert released == [True]


def test_runner_routes_search_nothing_to_fallback_and_stops_before_answer_stage():
    manager = EventManager()
    observed = []

    class SearchPlugin:
        def activation_events(self):
            return [QUERY_UNDERSTAND]

        def on_event(self, context, event_type, chat_manage, next_plugin):
            return ERR_SEARCH_NOTHING

    class UnreachedPlugin:
        def activation_events(self):
            return [CHAT_COMPLETION_STREAM]

        def on_event(self, context, event_type, chat_manage, next_plugin):
            observed.append("stream")
            return next_plugin()

    manager.register(SearchPlugin())
    manager.register(UnreachedPlugin())
    state = ChatManage(knowledge_base_ids=["kb-1"])
    runner = KnowledgeQARunner(
        manager,
        fallback_handler=lambda context, manage: observed.append(("fallback", manage)),
    )

    result = runner.run(None, state)

    assert result is None
    assert observed == [("fallback", state)]


def test_runner_cancellation_takes_precedence_over_search_nothing_fallback():
    manager = EventManager()
    cancellation = Event()
    fallbacks = []

    class CancellingSearch:
        def activation_events(self):
            return [QUERY_UNDERSTAND]

        def on_event(self, context, event_type, chat_manage, next_plugin):
            cancellation.set()
            return ERR_SEARCH_NOTHING

    manager.register(CancellingSearch())
    state = ChatManage(
        knowledge_base_ids=["kb-1"], cancellation_event=cancellation
    )
    runner = KnowledgeQARunner(manager)

    try:
        runner.run(
            None,
            state,
            on_search_nothing=lambda *_: fallbacks.append(True),
        )
    except CancelledError:
        pass
    else:
        raise AssertionError("cancellation should stop the pipeline")
    assert fallbacks == []
