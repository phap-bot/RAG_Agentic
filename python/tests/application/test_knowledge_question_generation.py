import json
from dataclasses import replace
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace

import pytest

from rag_agentic.application.image_task_lifecycle import RetryMetadata
from rag_agentic.application.knowledge_question_generation import (
    KnowledgeQuestionChunkIndexer,
    QuestionGenerationConfig,
    QuestionGenerationDependencies,
    build_question_generation_prompt,
    generated_question_source_id,
    handle_question_generation_task,
    parse_generated_questions,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.models.api import ChatResponse
from rag_agentic.transport.sync_task import TaskExecutionContext


def test_prompt_renders_context_language_and_custom_instructions():
    prompt = build_question_generation_prompt(
        "{{question_count}} in {{language}} about {{doc_name}}\n{{context}}{{content}}",
        content="main body",
        previous_content="before",
        next_content="after",
        document_name="Migration",
        question_count=2,
        language="vi-VN",
        custom_instructions="Use product terminology.",
    )

    assert prompt.startswith("2 in Vietnamese about Migration")
    assert "<preceding_content>\nbefore\n\n</preceding_content>" in prompt
    assert "<following_content>\nafter\n\n</following_content>" in prompt
    assert "main body" in prompt
    assert "<question_generation_business_instructions>" in prompt
    assert "Use product terminology." in prompt
    assert "system-owned output format" in prompt


@pytest.mark.parametrize(
    ("locale", "expected"),
    [("es-ES", "Spanish"), ("pt-BR", "Portuguese")],
)
def test_prompt_uses_go_language_names_for_supported_locales(locale, expected):
    prompt = build_question_generation_prompt(
        "{{language}}", content="body", question_count=1, language=locale
    )

    assert prompt == expected


def test_prompt_weekday_placeholder_is_english_independent_of_host_locale(monkeypatch):
    fixed_date = datetime(2024, 6, 3, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "rag_agentic.application.knowledge_question_generation.datetime",
        SimpleNamespace(now=lambda: fixed_date),
    )

    prompt = build_question_generation_prompt(
        "{{current_week}}", content="body", question_count=1
    )

    assert prompt == "Monday"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("1. How does retrieval work?\n- What indexes the chunks?", ("How does retrieval work?", "What indexes the chunks?")),
        ('{"questions":["What is the chunk limit?", "How is search ranked?"], "notes":"metadata"}', ("What is the chunk limit?", "How is search ranked?")),
        ('```json\n["What is stored?", "How does indexing work?"]\n```', ("What is stored?", "How does indexing work?")),
        ("<think>1. internal reasoning only</think>\n1. What is indexed?", ("What is indexed?",)),
        ("{\"questions\":[", ()),
        ("[RAG] What is retrieval?", ("[RAG] What is retrieval?",)),
        ("1.5G and .NET standards?", ("1.5G and .NET standards?",)),
    ],
)
def test_parse_generated_questions_handles_plain_json_markdown_and_reasoning(response, expected):
    assert parse_generated_questions(response, 5) == expected


def test_parse_discards_short_or_extra_questions_and_respects_limit():
    assert parse_generated_questions("short\nWhat is vector search?\nWhy use embeddings?", 1) == (
        "What is vector search?",
    )


def test_generated_question_source_id_matches_go_length_cap():
    assert generated_question_source_id("chunk", "q1") == "chunk-q1"
    result = generated_question_source_id("c" * 36, "q" * 36)
    assert len(result.encode()) <= 64
    assert result == generated_question_source_id("c" * 36, "q" * 36)


def test_image_enrichment_adds_caption_and_ocr_inside_image_block():
    from rag_agentic.application.knowledge_question_generation import (
        _enrich_image_info,
    )

    enriched = _enrich_image_info(
        "See ![diagram](image://1) here.",
        '[{"url":"image://1","caption":"Architecture","ocr_text":"Node A"}]',
    )

    assert '<image url="image://1">' in enriched
    assert "<image_original>![diagram](image://1)</image_original>" in enriched
    assert "<image_caption>Architecture</image_caption>" in enriched
    assert "<image_ocr>Node A</image_ocr>" in enriched


class Repository:
    def __init__(self, chunks):
        self.knowledge = {
            "id": "doc-1",
            "tenant_id": 7,
            "knowledge_base_id": "kb-1",
            "parse_status": "finalizing",
            "title": "Migration guide",
            "metadata": {},
        }
        self.kb = {
            "id": "kb-1",
            "tenant_id": 7,
            "summary_model_id": "summary-chat",
            "embedding_model_id": "embedding-1",
            "indexing_strategy": {"vector_enabled": True, "keyword_enabled": True},
            "question_generation_config": {
                "enabled": True,
                "model_id": "question-chat",
                "question_count": 4,
                "custom_instructions": "Use migration terms.",
            },
        }
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.image_info = {"chunk-1": '[{"url":"image://1","caption":"diagram"}]'}
        self.updates = []
        self.releases = []
        self.latest = 1

    def latest_attempt(self, _knowledge_id):
        return self.latest

    def get_question_knowledge(self, tenant_id, knowledge_id):
        return self.knowledge if tenant_id == 7 and knowledge_id == "doc-1" else None

    def get_question_knowledge_base(self, tenant_id, knowledge_base_id):
        return self.kb if tenant_id == 7 and knowledge_base_id == "kb-1" else None

    def get_question_chunks(self, _tenant_id, _knowledge_id, _kb_id, chunk_ids):
        return tuple(self.chunks[key] for key in chunk_ids if key in self.chunks)

    def list_question_chunks(self, _tenant_id, _knowledge_id, _kb_id):
        return tuple(sorted(self.chunks.values(), key=lambda chunk: chunk.start_at))

    def get_question_image_info(self, _tenant_id, _knowledge_id, _kb_id, parent_ids):
        return {key: self.image_info[key] for key in parent_ids if key in self.image_info}

    def update_generated_questions(self, tenant_id, knowledge_id, chunk_id, revision, metadata):
        chunk = self.chunks[chunk_id]
        if tenant_id != 7 or knowledge_id != "doc-1" or chunk.content_revision != revision:
            return False
        self.updates.append((chunk_id, dict(metadata)))
        return True

    def release_subtask_slot(self, tenant_id, knowledge_id, attempt):
        self.releases.append((tenant_id, knowledge_id, attempt))


class ChatModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []
        self.options = []

    def chat(self, messages, options):
        self.messages.append(messages[0].content)
        self.options.append(options)
        return ChatResponse(content=next(self.responses))


class ModelService:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def get_chat_model(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        return self.model


class EmbeddingService:
    def __init__(self):
        self.calls = []
        self.model = object()

    def get_embedding_model_for_tenant(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        return self.model


def _chunk(chunk_id, content, index):
    return ChunkRecord(
        id=chunk_id,
        tenant_id=7,
        knowledge_id="doc-1",
        knowledge_base_id="kb-1",
        content=content,
        chunk_index=index,
        start_at=index * 100,
        end_at=index * 100 + len(content),
        content_revision=3,
        image_info_json="[]",
    )


def _run(repository, model, *, task=None, retry=None):
    indexed = []
    model_service = ModelService(model)
    embedding_service = EmbeddingService()
    dependencies = QuestionGenerationDependencies(
        repository=repository,
        model_service=model_service,
        embedding_model_service=embedding_service,
        index_questions=lambda kb, rows, embedding: indexed.append(
            (kb, list(rows), embedding)
        ),
        config=QuestionGenerationConfig(
            "Create {{question_count}} questions in {{language}} for {{doc_name}}.\n{{context}}{{content}}"
        ),
    )
    payload = task or {
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "knowledge_id": "doc-1",
        "attempt": 1,
        "batch_index": 0,
        "chunk_ids": ["chunk-1", "chunk-2"],
        "question_count": 2,
        "language": "vi-VN",
        "prev_chunk_id": "",
        "next_chunk_id": "",
    }
    context = TaskExecutionContext(Event(), retry or RetryMetadata(0, 3), None)
    result = handle_question_generation_task(
        payload if isinstance(payload, (bytes, str)) else json.dumps(payload),
        context,
        dependencies,
    )
    return result, model_service, embedding_service, indexed


def test_question_batch_calls_llm_per_chunk_cas_persists_metadata_and_indexes_once():
    repository = Repository(
        [_chunk("chunk-1", "Current content contains a useful architecture diagram.", 0),
         _chunk("chunk-2", "The following section describes indexing behavior.", 1)]
    )
    model = ChatModel(
        [
            "1. How does the architecture work?\n2. What does the diagram show?",
            '{"questions":["How is content indexed?", "What stores vectors?"]}',
        ]
    )

    result, model_service, embedding_service, indexed = _run(repository, model)

    assert result.outcome == "success"
    assert result.chunks_processed == 2
    assert result.generated_questions == 4
    assert result.indexed_questions == 4
    assert model_service.calls == [(7, "question-chat")]
    assert embedding_service.calls == [(7, "embedding-1")]
    assert len(model.messages) == 2
    assert "diagram" in model.messages[0]
    assert "Vietnamese" in model.messages[0]
    assert "Migration guide" in model.messages[0]
    assert model.options[0].temperature == 0.7
    assert model.options[0].max_tokens == 2048
    assert model.options[0].thinking is False
    assert [item[0] for item in repository.updates] == ["chunk-1", "chunk-2"]
    assert repository.updates[0][1]["generated_questions_revision"] == 3
    assert len(indexed) == 1
    assert len(indexed[0][1]) == 4
    assert indexed[0][1][0]["content"] == "Migration guide\nHow does the architecture work?"
    assert indexed[0][1][0]["source_id"].startswith("chunk-1-")
    assert indexed[0][2] is embedding_service.model
    assert repository.releases == [(7, "doc-1", 1)]


def test_stale_attempt_does_not_load_models_or_drain_new_attempt_counter():
    repository = Repository([_chunk("chunk-1", "A sufficiently long chunk of text.", 0)])
    repository.latest = 2
    result, model_service, embedding_service, indexed = _run(
        repository,
        ChatModel(["What does this chunk describe?"]),
        task={
            "tenant_id": 7,
            "knowledge_base_id": "kb-1",
            "knowledge_id": "doc-1",
            "attempt": 1,
            "chunk_ids": ["chunk-1"],
        },
    )

    assert result.outcome == "attempt_superseded"
    assert model_service.calls == []
    assert embedding_service.calls == []
    assert indexed == []
    assert repository.releases == []


def test_revision_change_after_llm_generation_skips_metadata_and_index_write():
    original = _chunk("chunk-1", "The chunk text is long enough for question generation.", 0)

    class ChangedRepository(Repository):
        reads = 0

        def get_question_chunks(self, *args):
            self.reads += 1
            if self.reads == 2:
                changed = replace(_chunk(original.id, original.content, 1), content_revision=4)
                self.chunks[original.id] = changed
            return super().get_question_chunks(*args)

    repository = ChangedRepository([original])
    result, _models, _embeddings, indexed = _run(
        repository,
        ChatModel(["How does revision fencing work?"]),
        task={
            "tenant_id": 7,
            "knowledge_base_id": "kb-1",
            "knowledge_id": "doc-1",
            "attempt": 1,
            "chunk_ids": ["chunk-1"],
        },
    )

    assert result.chunks_processed == 0
    assert repository.updates == []
    assert indexed == []


def test_legacy_task_without_chunk_ids_generates_questions_for_all_text_chunks():
    repository = Repository(
        [_chunk("chunk-1", "First section contains enough text to ask questions.", 0),
         _chunk("chunk-2", "Second section contains more useful information.", 1)]
    )
    model = ChatModel(
        ["How does the first section work?", "What is described next?"]
    )
    result, _models, _embeddings, indexed = _run(
        repository,
        model,
        task={
            "tenant_id": 7,
            "knowledge_base_id": "kb-1",
            "knowledge_id": "doc-1",
            "attempt": 1,
        },
    )

    assert result.outcome == "success"
    assert result.chunks_in_batch == result.chunks_processed == 2
    assert len(indexed) == 1
    assert len(indexed[0][1]) == 2
    assert "Second section contains more useful information." in model.messages[0]
    assert "First section contains enough text to ask questions." in model.messages[1]


def test_question_index_adapter_batches_once_using_enabled_retrievers():
    class Index:
        def __init__(self):
            self.calls = []

        def batch_index(self, model, rows, retrievers):
            self.calls.append((model, rows, retrievers))

    index = Index()
    adapter = KnowledgeQuestionChunkIndexer(lambda _kb: index)
    rows = [{"source_id": "one"}, {"source_id": "two"}]
    model = object()

    adapter(
        {
            "tenant_id": 7,
            "embedding_model_id": "embedding-1",
            "indexing_strategy": {"vector_enabled": True, "keyword_enabled": False},
        },
        rows,
        model,
    )

    assert index.calls == [(model, rows, ("vector",))]


def test_invalid_payload_is_acked_without_repository_or_model_calls():
    repository = Repository([])
    result, model_service, embedding_service, indexed = _run(
        repository, ChatModel([]), task=b"{broken"
    )

    assert result.outcome == "invalid_payload"
    assert model_service.calls == []
    assert embedding_service.calls == []
    assert indexed == []
    assert repository.releases == []


def test_index_failure_retries_and_only_final_delivery_drains_subtask_slot():
    repository = Repository(
        [_chunk("chunk-1", "Enough content to generate a retrieval question.", 0)]
    )

    def fail_index(*_args):
        raise RuntimeError("vector store unavailable")

    context = TaskExecutionContext(Event(), RetryMetadata(0, 3), None)
    payload = json.dumps(
        {
            "tenant_id": 7,
            "knowledge_base_id": "kb-1",
            "knowledge_id": "doc-1",
            "attempt": 1,
            "chunk_ids": ["chunk-1"],
        }
    )
    model = ChatModel(["How can retrieval improve?", "How can retry work?"])
    model_service = ModelService(model)
    dependencies = QuestionGenerationDependencies(
        repository=repository,
        model_service=model_service,
        embedding_model_service=EmbeddingService(),
        index_questions=fail_index,
        config=QuestionGenerationConfig("{{content}}"),
    )

    with pytest.raises(RuntimeError, match="vector store unavailable"):
        handle_question_generation_task(payload, context, dependencies)
    assert repository.releases == []

    final_context = TaskExecutionContext(Event(), RetryMetadata(3, 3), None)
    with pytest.raises(RuntimeError, match="vector store unavailable"):
        handle_question_generation_task(
            payload,
            final_context,
            QuestionGenerationDependencies(
                repository=repository,
                model_service=ModelService(ChatModel(["How can retry work?"])),
                embedding_model_service=EmbeddingService(),
                index_questions=fail_index,
                config=QuestionGenerationConfig("{{content}}"),
            ),
        )
    assert repository.releases == [(7, "doc-1", 1)]
