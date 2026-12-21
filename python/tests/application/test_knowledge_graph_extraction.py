import json
from threading import Event

import pytest

from rag_agentic.application.knowledge_graph_extraction import (
    GraphExtractionDependencies,
    GraphExtractionPromptConfig,
    ModelDeclinedError,
    build_graph_extraction_messages,
    handle_graph_extraction_task,
    parse_graph_extraction_output,
)
from rag_agentic.application.knowledge_process_config import ExtractProcessConfig
from rag_agentic.models.api import ChatResponse
from rag_agentic.transport.sync_task import TaskExecutionContext
from rag_agentic.application.image_task_lifecycle import RetryMetadata


class Repository:
    def __init__(self, *, parse_status="processing", latest_attempt=4, chunk=True):
        self.latest = latest_attempt
        self.knowledge = {
            "id": "doc-1",
            "tenant_id": 7,
            "knowledge_base_id": "kb-1",
            "parse_status": parse_status,
            "metadata": {},
        }
        self.kb = {
            "id": "kb-1",
            "tenant_id": 7,
            "summary_model_id": "chat-1",
            "indexing_strategy": {"graph_enabled": True},
            "extract_config": {
                "enabled": True,
                "text": "Alice works at Acme.",
                "tags": ["works_at"],
            },
        }
        self.chunk = (
            {
                "id": "chunk-1",
                "tenant_id": 7,
                "knowledge_id": "doc-1",
                "knowledge_base_id": "kb-1",
                "content": "Alice works at Acme.",
            }
            if chunk
            else None
        )
        self.releases = []
        self.reads = []

    def latest_attempt(self, _knowledge_id):
        return self.latest

    def get_graph_knowledge(self, _tenant_id, knowledge_id):
        assert knowledge_id == "doc-1"
        return self.knowledge

    def get_graph_knowledge_base(self, _tenant_id, kb_id):
        assert kb_id == "kb-1"
        return self.kb

    def get_graph_chunk(self, _tenant_id, knowledge_id, kb_id, chunk_id):
        self.reads.append((knowledge_id, kb_id, chunk_id))
        return self.chunk

    def release_subtask_slot(self, tenant_id, knowledge_id, attempt):
        self.releases.append((tenant_id, knowledge_id, attempt))


class Model:
    def __init__(self, content, finish_reason="stop"):
        self.content = content
        self.finish_reason = finish_reason
        self.calls = []

    def chat(self, messages, options):
        self.calls.append((messages, options))
        return ChatResponse(content=self.content, finish_reason=self.finish_reason)


class ModelService:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def get_chat_model(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        return self.model


class GraphWriter:
    def __init__(self):
        self.calls = []

    def add_graph(self, kb_id, knowledge_id, graph):
        self.calls.append((kb_id, knowledge_id, graph))


def _context(retried=0, max_retry=3):
    return TaskExecutionContext(Event(), RetryMetadata(retried, max_retry), None)


def _dependencies(repository, model, writer):
    return GraphExtractionDependencies(
        repository=repository,
        model_service=ModelService(model),
        graph_writer=writer,
        prompt=GraphExtractionPromptConfig("Extract graph. Allowed: %s"),
    )


def _payload(**values):
    payload = {
        "tenant_id": 7,
        "knowledge_id": "doc-1",
        "knowledge_base_id": "kb-1",
        "chunk_id": "chunk-1",
        "model_id": "chat-1",
        "attempt": 4,
        "chunk_index": 0,
    }
    return json.dumps(payload | values)


def test_prompt_uses_custom_graph_tags_and_go_compatible_examples():
    messages = build_graph_extraction_messages(
        ExtractProcessConfig(
            enabled=True,
            tags=("Author", "works_at"),
            nodes=(),
            relations=(),
            custom_instructions="Prefer explicit facts.",
        ),
        GraphExtractionPromptConfig(
            "Allowed tags: %s",
            examples=(
                {
                    "text": "Alice works at Acme.",
                    "node": [{"name": "Alice", "attributes": ["person"]}],
                    "relation": [
                        {"node1": "Alice", "node2": "Acme", "type": "works_at"}
                    ],
                },
            ),
        ),
        "Bob founded Contoso.",
    )

    assert 'Allowed tags: ["Author","works_at"]' in messages[0].content
    assert "Prefer explicit facts." in messages[0].content
    assert '"entity": "Alice"' in messages[0].content
    assert '"relation": "works_at"' in messages[0].content
    assert messages[1].content.endswith("Q: Bob founded Contoso.\nA:")


def test_parse_graph_merges_duplicate_nodes_and_adds_relation_endpoints():
    graph = parse_graph_extraction_output(
        "```json\n"
        '[{"entity":"Alice","entity_attributes":["person"]},'
        '{"entity":"Alice","entity_attributes":["founder"]},'
        '{"entity1":"Alice","entity2":"Acme","relation":"works_at"}]'
        "\n```"
    )

    assert graph["node"] == [
        {"name": "Alice", "chunks": [], "attributes": ["founder", "person"]},
        {"name": "Acme", "chunks": [], "attributes": []},
    ]
    assert graph["relation"] == [
        {"node1": "Alice", "node2": "Acme", "type": "works_at"}
    ]


def test_parse_graph_preserves_duplicate_attributes_in_go_merge_order():
    graph = parse_graph_extraction_output(
        '[{"entity":"Alice","entity_attributes":["person"]},'
        '{"entity":"Alice","entity_attributes":["person","founder"]}]'
    )

    assert graph["node"][0]["attributes"] == ["person", "founder", "person"]


def test_parse_graph_skips_non_objects_but_rejects_arrays_without_objects():
    graph = parse_graph_extraction_output(
        '[{"entity":"Alice"},null,"stray",{"entity":"Bob"}]'
    )

    assert [node["name"] for node in graph["node"]] == ["Alice", "Bob"]
    with pytest.raises(ValueError, match="each item in the sequence must be a mapping"):
        parse_graph_extraction_output('[null,"stray",3]')
    assert parse_graph_extraction_output("[]") == {
        "text": "",
        "node": [],
        "relation": [],
    }


def test_parse_graph_repairs_unescaped_quotes_in_object_values():
    graph = parse_graph_extraction_output(
        '[{"entity":"产品\"Pro\"版本","entity_attributes":[]}]'
    )

    assert graph["node"][0]["name"] == '产品"Pro"版本'
    assert graph["node"][0]["attributes"] == []


@pytest.mark.parametrize(
    "content, expected_name",
    [
        ('Answer: [{"entity":"Alice"}] done.', "Alice"),
        ('```json\n[{"entity":"Bob"}]', "Bob"),
        ('`[{"entity":"Carol"}]`', "Carol"),
        ('Result: {"entity":"Dora"} -- end.', "Dora"),
    ],
)
def test_parse_graph_recovers_embedded_json_and_open_fences(content, expected_name):
    graph = parse_graph_extraction_output(content)

    assert [node["name"] for node in graph["node"]] == [expected_name]


def test_parse_graph_distinguishes_declined_prose_from_malformed_json():
    with pytest.raises(ModelDeclinedError):
        parse_graph_extraction_output("I cannot extract a graph from this text.")
    with pytest.raises(ValueError, match="invalid graph extraction JSON"):
        parse_graph_extraction_output('[{"entity": "Alice"')


def test_worker_extracts_indexes_and_releases_attempt_slot():
    repository = Repository()
    model = Model(
        '[{"entity":"Alice","entity_attributes":["person"]},'
        '{"entity1":"Alice","entity2":"Acme","relation":"works_at"}]'
    )
    writer = GraphWriter()

    result = handle_graph_extraction_task(
        _payload(), _context(), _dependencies(repository, model, writer)
    )

    assert (result.outcome, result.nodes_added, result.relations_added) == (
        "completed",
        2,
        1,
    )
    assert result.sample_nodes == ("Alice", "Acme")
    assert repository.reads == [
        ("doc-1", "kb-1", "chunk-1"),
        ("doc-1", "kb-1", "chunk-1"),
    ]
    assert writer.calls[0][0:2] == ("kb-1", "doc-1")
    assert writer.calls[0][2]["node"][0]["chunks"] == ["chunk-1"]
    assert model.calls[0][1].temperature == 0.3
    assert model.calls[0][1].max_tokens == 8192
    assert model.calls[0][1].thinking is False
    assert repository.releases == [(7, "doc-1", 4)]


def test_worker_skips_stale_attempt_and_aborted_knowledge_without_llm():
    repository = Repository(latest_attempt=5)
    model = Model("[]")
    writer = GraphWriter()
    result = handle_graph_extraction_task(
        _payload(), _context(), _dependencies(repository, model, writer)
    )
    assert result.outcome == "attempt_superseded"
    assert not repository.reads and not model.calls and not repository.releases

    repository = Repository(parse_status="cancelled")
    result = handle_graph_extraction_task(
        _payload(), _context(), _dependencies(repository, model, writer)
    )
    assert result.outcome == "knowledge_aborted"
    assert not model.calls and repository.releases == [(7, "doc-1", 4)]


def test_worker_treats_decline_as_terminal_but_truncation_as_retryable():
    repository = Repository()
    writer = GraphWriter()
    declined = Model("There are no entities in this section.", finish_reason="stop")
    result = handle_graph_extraction_task(
        _payload(), _context(), _dependencies(repository, declined, writer)
    )
    assert result.outcome == "model_declined"
    assert repository.releases == [(7, "doc-1", 4)]

    repository = Repository()
    truncated = Model("I am analyzing", finish_reason="length")
    with pytest.raises(ValueError, match="stopped before JSON"):
        handle_graph_extraction_task(
            _payload(), _context(), _dependencies(repository, truncated, writer)
        )
    assert repository.releases == []


def test_worker_supports_legacy_payload_binding_from_chunk():
    repository = Repository()
    model = Model("[]")
    result = handle_graph_extraction_task(
        _payload(knowledge_id="", knowledge_base_id="", attempt=0),
        _context(),
        _dependencies(repository, model, GraphWriter()),
    )

    assert result.outcome == "completed"
    assert repository.reads == [
        ("", "", "chunk-1"),
        ("doc-1", "kb-1", "chunk-1"),
    ]
    assert not repository.releases
