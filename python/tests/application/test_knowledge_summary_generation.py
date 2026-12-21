from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event

from sqlalchemy import create_engine, insert, select, update
from sqlalchemy.orm import sessionmaker
import yaml

from rag_agentic.application.knowledge_summary_generation import (
    KnowledgeSummaryChunkIndexer,
    SummaryGenerationConfig,
    SummaryGenerationDependencies,
    handle_summary_generation_task,
)
from rag_agentic.application.repository import knowledge_post_process as schema
from rag_agentic.application.repository.knowledge_post_process import (
    SQLKnowledgePostProcessRepository,
)
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.http_transport import HTTPError
from rag_agentic.transport.sync_task import TaskExecutionContext
from rag_agentic.application.image_task_lifecycle import RetryMetadata


def _runtime(*, indexing_strategy=None):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    schema._metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as session:
        session.execute(
            insert(schema._knowledges).values(
                id="doc-summary",
                tenant_id=9,
                knowledge_base_id="kb-summary",
                parse_status="finalizing",
                description="old description",
                profile={"gist": "old profile"},
                custom_metadata={"owner": "R&D"},
                pending_subtasks_count=1,
                summary_status="pending",
                metadata={},
                error_message="",
                processed_at=None,
                updated_at=datetime.now(timezone.utc),
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._knowledge_bases).values(
                id="kb-summary",
                tenant_id=9,
                type="document",
                summary_model_id="chat-summary",
                embedding_model_id="",
                vector_store_id="",
                indexing_strategy=indexing_strategy
                if indexing_strategy is not None
                else {"vector_enabled": False, "keyword_enabled": False},
                question_generation_config={},
                extract_config={},
                wiki_config={},
                auto_tag_config={},
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._chunks).values(
                id="chunk-summary-source",
                tenant_id=9,
                knowledge_id="doc-summary",
                knowledge_base_id="kb-summary",
                content="This document describes a careful Python backend migration and its important design decisions.",
                content_revision=0,
                chunk_index=0,
                is_enabled=True,
                start_at=0,
                end_at=95,
                chunk_type="text",
                deleted_at=None,
            )
        )
    return sessions, SQLKnowledgePostProcessRepository(sessions)


class _ChatModel:
    def __init__(self, response):
        self.response = response
        self.messages = None
        self.options = None
        self.calls = []

    def chat(self, messages, options):
        self.messages = messages
        self.options = options
        self.calls.append((messages, options))
        if isinstance(self.response, list):
            response = self.response.pop(0)
        else:
            response = self.response
        if isinstance(response, BaseException):
            raise response
        return response


class _ModelService:
    def __init__(self, model):
        self.model = model
        self.lookups = []

    def get_chat_model(self, tenant_id, model_id):
        self.lookups.append((tenant_id, model_id))
        return self.model


def _task_context(retried=0, max_retry=3):
    return TaskExecutionContext(
        cancellation_event=Event(),
        retry=RetryMetadata(retried=retried, max_retry=max_retry),
        deadline=None,
    )


def _payload(**overrides):
    payload = {
        "tenant_id": 9,
        "knowledge_base_id": "kb-summary",
        "knowledge_id": "doc-summary",
        "language": "vi-VN",
        "attempt": 2,
    }
    return payload | overrides


def test_default_summary_template_declares_json_contract_and_resolves_it():
    template_path = (
        Path(__file__).resolve().parents[3]
        / "config"
        / "prompt_templates"
        / "generate_summary.yaml"
    )
    document = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    template = next(
        item for item in document["templates"] if item["id"] == "default_summary"
    )

    config = SummaryGenerationConfig.from_prompt_template(template)
    custom = SummaryGenerationConfig.from_prompt_template({"content": "Free prose."})

    assert config.output_format == "json"
    assert "Return strict JSON only" in config.prompt
    assert custom.output_format == ""


def _run(repo, model, payload=None, *, task_context=None, **kwargs):
    service = _ModelService(model)
    dependencies = SummaryGenerationDependencies(
        repository=repo,
        model_service=service,
        config=SummaryGenerationConfig(prompt="Summarize in {{language}}."),
        **kwargs,
    )
    result = handle_summary_generation_task(
        __import__("json").dumps(payload or _payload()).encode(),
        task_context or _task_context(),
        dependencies,
    )
    return result, service


def test_summary_worker_calls_tenant_model_and_persists_profile():
    sessions, repo = _runtime()
    model = _ChatModel(
        ChatResponse(
            content=(
                '{"summary":"A Python migration plan.","gist":"Python migration",'
                '"topics":["Python","backend"],"doc_type":"plan",'
                '"typical_question":"What does the migration cover?"}'
            )
        )
    )

    result, service = _run(repo, model)

    assert result.outcome == "completed"
    assert service.lookups == [(9, "chat-summary")]
    assert model.messages[0].content.startswith("Summarize in Vietnamese.")
    assert "owner: R&D" in model.messages[1].content
    assert model.options.temperature == 0.3
    assert model.options.max_tokens == 1024
    assert model.options.format is None
    with sessions() as session:
        knowledge = (
            session.execute(
                select(schema._knowledges).where(
                    schema._knowledges.c.id == "doc-summary"
                )
            )
            .mappings()
            .one()
        )
        chunk_count = session.scalar(
            select(schema._chunks.c.id).where(schema._chunks.c.chunk_type == "summary")
        )
    assert knowledge["description"] == "A Python migration plan."
    assert knowledge["summary_status"] == "completed"
    assert knowledge["profile"]["topics"] == ["Python", "backend"]
    assert chunk_count is None


def test_json_contract_requests_structured_output_and_retries_only_unsupported_format():
    _sessions, repo = _runtime()
    model = _ChatModel(
        [
            HTTPError(
                400,
                '{"error":{"param":"response_format",'
                '"code":"unsupported_parameter",'
                '"message":"response_format is unsupported"}}',
                {},
            ),
            ChatResponse(content='{"summary":"Fallback summary."}'),
        ]
    )
    service = _ModelService(model)
    dependencies = SummaryGenerationDependencies(
        repository=repo,
        model_service=service,
        config=SummaryGenerationConfig(prompt="Strict JSON.", output_format="json"),
    )

    result = handle_summary_generation_task(
        json.dumps(_payload()).encode(), _task_context(), dependencies
    )

    assert result.outcome == "completed"
    assert len(model.calls) == 2
    assert model.calls[0][1].format["type"] == "object"
    assert model.calls[1][1].format is None


def test_terminal_summary_result_requests_knowledge_base_profile_refresh():
    _sessions, repo = _runtime()
    model = _ChatModel(ChatResponse(content='{"summary":"A Python migration plan."}'))
    refresh_requests = []

    result, _ = _run(
        repo,
        model,
        payload=_payload(lf_traceparent="00-trace-parent"),
        request_knowledge_base_profile_refresh=lambda kb, language, tracing: (
            refresh_requests.append((kb["id"], language, dict(tracing)))
        ),
    )

    assert result.outcome == "completed"
    assert refresh_requests == [
        (
            "kb-summary",
            "vi-VN",
            {"lf_traceparent": "00-trace-parent"},
        )
    ]


def test_summary_worker_upserts_summary_chunk_and_reuses_it_on_refresh():
    sessions, repo = _runtime(
        indexing_strategy={"vector_enabled": False, "keyword_enabled": True}
    )
    model = _ChatModel(
        ChatResponse(content='{"summary":"Summary.","gist":"Headline."}')
    )
    indexed = []

    result, _ = _run(
        repo, model, index_summary_chunk=lambda kb, chunk: indexed.append((kb, chunk))
    )
    assert result.summary_chunk is not None
    assert result.summary_chunk["content"] == "# Summary\nHeadline.\n\nSummary."
    assert len(indexed) == 1

    refresh_payload = _payload(refresh=True)
    refreshed, _ = _run(
        repo,
        _ChatModel(
            ChatResponse(content='{"summary":"Updated.","gist":"New headline."}')
        ),
        payload=refresh_payload,
        index_summary_chunk=lambda kb, chunk: indexed.append((kb, chunk)),
    )
    assert refreshed.summary_chunk["id"] == result.summary_chunk["id"]
    with sessions() as session:
        ids = session.scalars(
            select(schema._chunks.c.id).where(schema._chunks.c.chunk_type == "summary")
        ).all()
    assert ids == [result.summary_chunk["id"]]
    assert len(indexed) == 2


def test_final_model_failure_publishes_first_chunk_fallback_and_drains_slot():
    sessions, repo = _runtime()
    model = _ChatModel(RuntimeError("provider unavailable"))
    model.chat = lambda _messages, _options: (_ for _ in ()).throw(
        RuntimeError("provider unavailable")
    )

    import pytest

    with pytest.raises(RuntimeError, match="provider unavailable"):
        _run(
            repo,
            model,
            payload=_payload(),
            task_context=_task_context(retried=3, max_retry=3),
        )

    with sessions() as session:
        knowledge = (
            session.execute(
                select(schema._knowledges).where(
                    schema._knowledges.c.id == "doc-summary"
                )
            )
            .mappings()
            .one()
        )
    assert knowledge["summary_status"] == "failed"
    assert knowledge["description"].startswith("This document describes")
    assert knowledge["profile"] is None
    assert knowledge["pending_subtasks_count"] == 0


def test_nonfinal_model_failure_keeps_previous_summary_and_pending_slot():
    sessions, repo = _runtime()
    model = _ChatModel(None)
    model.chat = lambda _messages, _options: (_ for _ in ()).throw(
        RuntimeError("temporary")
    )
    dependencies = SummaryGenerationDependencies(
        repository=repo,
        model_service=_ModelService(model),
        config=SummaryGenerationConfig(prompt="Summarize."),
    )
    import pytest

    with pytest.raises(RuntimeError, match="temporary"):
        handle_summary_generation_task(
            json.dumps(_payload()).encode(),
            _task_context(retried=0, max_retry=3),
            dependencies,
        )
    with sessions() as session:
        knowledge = (
            session.execute(
                select(schema._knowledges).where(
                    schema._knowledges.c.id == "doc-summary"
                )
            )
            .mappings()
            .one()
        )
    assert knowledge["summary_status"] == "pending"
    assert knowledge["description"] == "old description"
    assert knowledge["profile"] == {"gist": "old profile"}
    assert knowledge["pending_subtasks_count"] == 1


def test_stale_source_does_not_publish_summary_or_drain_new_attempt():
    sessions, repo = _runtime()
    model = _ChatModel(ChatResponse(content='{"summary":"stale answer"}'))
    original_check = repo.summary_source_is_current
    repo.summary_source_is_current = lambda *_args: False

    result, _ = _run(repo, model)

    assert result.outcome == "content_revision_changed"
    with sessions() as session:
        knowledge = (
            session.execute(
                select(schema._knowledges).where(
                    schema._knowledges.c.id == "doc-summary"
                )
            )
            .mappings()
            .one()
        )
    assert knowledge["description"] == "old description"
    assert knowledge["pending_subtasks_count"] == 0
    repo.summary_source_is_current = original_check


def test_new_chunk_revision_is_detected_by_sql_freshness_guard():
    sessions, repo = _runtime()
    source = repo.list_chunks_by_knowledge_id_and_types(9, "doc-summary", ("text",))[0]
    assert repo.summary_source_is_current(9, "doc-summary", {"owner": "R&D"}, (source,))
    with sessions.begin() as session:
        session.execute(
            update(schema._chunks)
            .where(schema._chunks.c.id == source.id)
            .values(content_revision=1)
        )
    assert not repo.summary_source_is_current(
        9, "doc-summary", {"owner": "R&D"}, (source,)
    )


class _EmbeddingModelService:
    def __init__(self):
        self.lookups = []
        self.model = object()

    def get_embedding_model_for_tenant(self, tenant_id, model_id):
        self.lookups.append((tenant_id, model_id))
        return self.model


class _KnowledgeIndex:
    def __init__(self):
        self.calls = []

    def batch_index(self, model, rows, retriever_types):
        self.calls.append((model, rows, retriever_types))


def test_summary_index_adapter_routes_chunk_through_shared_index_contract():
    model_service = _EmbeddingModelService()
    indexer = _KnowledgeIndex()
    kb = {
        "tenant_id": 9,
        "embedding_model_id": "embed-1",
        "vector_store_id": "store-1",
        "indexing_strategy": '{"vector_enabled":true,"keyword_enabled":true}',
    }
    chunk = {
        "id": "summary-1",
        "content": "# Summary\nPython backend migration",
        "knowledge_id": "doc-summary",
        "knowledge_base_id": "kb-summary",
        "is_enabled": True,
    }
    adapter = KnowledgeSummaryChunkIndexer(
        model_service,
        lambda resolved_kb: indexer if resolved_kb is kb else None,
    )

    adapter(kb, chunk)

    assert model_service.lookups == [(9, "embed-1")]
    assert len(indexer.calls) == 1
    model, rows, retrievers = indexer.calls[0]
    assert model is model_service.model
    assert list(rows) == [
        {
            "content": "# Summary\nPython backend migration",
            "source_id": "summary-1",
            "source_type": 0,
            "chunk_id": "summary-1",
            "knowledge_id": "doc-summary",
            "knowledge_base_id": "kb-summary",
            "tag_id": "",
            "is_enabled": True,
        }
    ]
    assert retrievers == ("vector", "keywords")


def test_summary_index_adapter_skips_disabled_indexing_pipelines():
    model_service = _EmbeddingModelService()
    indexer = _KnowledgeIndex()
    adapter = KnowledgeSummaryChunkIndexer(model_service, lambda _kb: indexer)

    adapter(
        {
            "tenant_id": 9,
            "embedding_model_id": "embed-1",
            "indexing_strategy": {
                "vector_enabled": False,
                "keyword_enabled": False,
            },
        },
        {"id": "summary-1"},
    )

    assert model_service.lookups == []
    assert indexer.calls == []
