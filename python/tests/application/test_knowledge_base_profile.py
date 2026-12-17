from datetime import UTC, datetime

from rag_agentic.application.document_summary import KnowledgeProfile
from rag_agentic.application.knowledge_base_profile import (
    KnowledgeBaseProfileOutputError,
    KnowledgeBaseProfileModelNotConfiguredError,
    KnowledgeBaseProfileService,
    KnowledgeProfileRow,
    build_knowledge_base_profile_messages,
    build_knowledge_base_profile_aggregate,
    describe_knowledge_base_profile,
    normalize_knowledge_base_profile,
    parse_knowledge_base_profile_response,
    profile_max_tokens,
    render_knowledge_base_profile_aggregate,
)
from rag_agentic.models.api import ChatResponse


def _row(
    identifier: str,
    *,
    title: str = "",
    file_name: str = "",
    file_type: str = "",
    folder_path: str = "",
    created_at: datetime | None = None,
    profile: KnowledgeProfile | None = None,
    tags: tuple[str, ...] = (),
) -> KnowledgeProfileRow:
    return KnowledgeProfileRow(
        id=identifier,
        title=title,
        file_name=file_name,
        file_type=file_type,
        folder_path=folder_path,
        created_at=created_at,
        profile=profile,
        tags=tags,
    )


def test_empty_aggregate_has_stable_hash_and_no_samples() -> None:
    aggregate = build_knowledge_base_profile_aggregate([None, _row("")])

    assert aggregate.is_empty
    assert aggregate.stats.document_count == 0
    assert aggregate.sample_titles == ()
    assert aggregate.hash == build_knowledge_base_profile_aggregate([]).hash


def test_aggregate_counts_metadata_profiles_and_stably_hashes_inputs() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    later = datetime(2026, 2, 1, tzinfo=UTC)
    rows = [
        _row(
            "doc-a",
            title="Cluster guide",
            file_name="fallback.pdf",
            file_type=".PDF",
            folder_path="Operations/Clusters",
            created_at=start,
            profile=KnowledgeProfile(
                "  Kubernetes   setup ",
                ("Kubernetes.",),
                "manual",
                "How to start the cluster?",
            ),
            tags=("Operations",),
        ),
        _row(
            "doc-b",
            file_name="ingress.md",
            file_type="md",
            folder_path="Operations/Ingress",
            created_at=later,
            profile=KnowledgeProfile(
                "Ingress routing",
                ("Kubernetes", "Ingress"),
                "manual",
                "How does routing work?",
            ),
            tags=("Operations", "Networking"),
        ),
    ]

    aggregate = build_knowledge_base_profile_aggregate(rows)
    shuffled = build_knowledge_base_profile_aggregate(list(reversed(rows)))

    assert aggregate.stats.document_count == 2
    assert aggregate.stats.profiled_count == 2
    assert aggregate.stats.file_types[0].name == "md"
    assert aggregate.stats.tags[0].name == "Operations"
    assert aggregate.stats.raw_topics[0].name == "Kubernetes."
    assert aggregate.stats.raw_topics[0].count == 2
    assert aggregate.stats.doc_types[0].count == 2
    assert aggregate.stats.folders == ("Operations",)
    assert aggregate.stats.earliest_at == start
    assert aggregate.stats.latest_at == later
    assert aggregate.sample_titles == ("Cluster guide", "ingress.md")
    assert aggregate.sample_questions == (
        "How to start the cluster?",
        "How does routing work?",
    )
    assert aggregate.hash == shuffled.hash


def test_profile_normalization_bounds_and_deduplicates_model_output() -> None:
    gist, topics, questions = normalize_knowledge_base_profile(
        " A  useful\nsummary ",
        ["Kubernetes.", "kubernetes", "C#", "C"],
        ["  How does it work? ", "how does it work?", "Q" * 200],
    )

    assert gist == "A useful summary"
    assert topics == ("Kubernetes.", "C#", "C")
    assert questions == ("How does it work?", "Q" * 160)


def test_hash_changes_when_document_inputs_change() -> None:
    first = _row(
        "doc-a",
        title="Guide",
        profile=KnowledgeProfile("Gist", ("Search",), "manual", "Question?"),
    )
    second = _row("doc-b", title="Reference")
    original_hash = build_knowledge_base_profile_aggregate([first, second]).hash

    assert build_knowledge_base_profile_aggregate([second, first]).hash == original_hash
    assert build_knowledge_base_profile_aggregate([first]).hash != original_hash
    assert (
        build_knowledge_base_profile_aggregate(
            [first, _row("doc-b", title="Renamed reference")]
        ).hash
        != original_hash
    )
    assert (
        build_knowledge_base_profile_aggregate(
            [first, _row("doc-b", title="Reference", tags=("Operations",))]
        ).hash
        != original_hash
    )


def test_evenly_spaced_title_sample_reaches_corpus_tail() -> None:
    rows = [_row(f"doc-{index}", title=f"title-{index}") for index in range(100)]

    sample = build_knowledge_base_profile_aggregate(rows).sample_titles

    assert len(sample) == 60
    assert sample[0] == "title-0"
    assert sample[-1] == "title-98"


def test_aggregate_prompt_is_bounded_and_keeps_custom_guidance_separate() -> None:
    aggregate = build_knowledge_base_profile_aggregate(
        [_row("doc-a", title="Source title", profile=KnowledgeProfile("Source gist"))]
    )

    system, user = build_knowledge_base_profile_messages(
        aggregate,
        knowledge_base_name="Operations",
        language="Vietnamese",
        custom_instructions="Write for new team members.",
    )

    assert "Write in Vietnamese." in system.content
    assert "Additional instructions from the knowledge base owner" in system.content
    assert "Write for new team members." in system.content
    assert "Knowledge base name: Operations" in user.content
    assert "Sample titles:" in user.content
    assert "Source title" in user.content
    assert "document body" not in user.content
    assert render_knowledge_base_profile_aggregate(aggregate) in user.content


def test_profile_output_parser_accepts_fenced_json_and_requires_gist() -> None:
    description = parse_knowledge_base_profile_response(
        "Here is the result:\n```json\n"
        '{"gist":"  Helpful   overview ","topics":["RAG", "rag."],'
        '"typical_questions":["What can it answer?"]}\n```'
    )

    assert description.gist == "Helpful overview"
    assert description.topics == ("RAG",)
    assert description.typical_questions == ("What can it answer?",)
    try:
        parse_knowledge_base_profile_response('{"topics":["RAG"]}')
    except KnowledgeBaseProfileOutputError as error:
        assert "gist" in str(error)
    else:
        raise AssertionError("missing gist should reject the LLM result")


def test_description_generation_uses_chat_completion_contract() -> None:
    class ChatStub:
        def __init__(self) -> None:
            self.messages = ()
            self.options = None

        def chat(self, messages, options):
            self.messages = tuple(messages)
            self.options = options
            return ChatResponse(
                content='{"gist":"A useful index","topics":["RAG"],'
                '"typical_questions":["How do I search?"]}'
            )

    model = ChatStub()
    aggregate = build_knowledge_base_profile_aggregate([_row("doc-a", title="Guide")])

    description = describe_knowledge_base_profile(
        model,
        aggregate,
        knowledge_base_name="Docs",
        language="English",
        max_tokens=777,
    )

    assert description.gist == "A useful index"
    assert model.options.temperature == 0.2
    assert model.options.max_tokens == 777
    assert model.options.thinking is False
    assert model.messages[0].role == "system"
    assert model.messages[1].role == "user"


def test_profile_token_budget_uses_positive_override_only() -> None:
    assert profile_max_tokens("4096") == 4096
    assert profile_max_tokens("0") == 2048
    assert profile_max_tokens("invalid") == 2048


class _ProfileRepository:
    def __init__(self, rows=(), tags=None, knowledge_base=None) -> None:
        self.rows = list(rows)
        self.tags = tags or {}
        self.knowledge_base = knowledge_base
        self.saved = []
        self.tag_batches = []

    def get_knowledge_base(self, tenant_id, knowledge_base_id):
        if self.knowledge_base is None:
            return None
        if (
            self.knowledge_base["tenant_id"] != tenant_id
            or self.knowledge_base["id"] != knowledge_base_id
        ):
            return None
        return self.knowledge_base

    def list_knowledge_profile_rows(self, tenant_id, knowledge_base_id):
        return self.rows

    def get_knowledge_tags(self, knowledge_ids):
        self.tag_batches.append(tuple(knowledge_ids))
        return {key: value for key, value in self.tags.items() if key in knowledge_ids}

    def update_generated_profile(self, knowledge_base_id, profile):
        self.saved.append((knowledge_base_id, dict(profile)))


class _ProfileModelService:
    def __init__(self, content='{"gist":"Operations handbook","topics":["Ops"]}'):
        self.content = content
        self.calls = []
        self.error = None

    def get_chat_model(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        if self.error is not None:
            raise self.error

        class _Model:
            def chat(_self, messages, options):
                return ChatResponse(content=self.content)

        return _Model()


def _profile_kb(**overrides):
    values = {
        "id": "kb-1",
        "tenant_id": 7,
        "name": "Operations",
        "type": "document",
        "is_temporary": False,
        "summary_model_id": "summary-model",
        "profile_config": {"enabled": True, "model_id": "profile-model"},
        "generated_profile": None,
    }
    values.update(overrides)
    return values


def test_profile_service_generates_and_persists_ready_snapshot() -> None:
    repository = _ProfileRepository(
        rows=[
            _row("doc-a", title="Runbook", profile=KnowledgeProfile("How to operate"))
        ],
        tags={"doc-a": ["Ops"]},
    )
    model_service = _ProfileModelService()
    service = KnowledgeBaseProfileService(repository, model_service)
    knowledge_base = _profile_kb()

    result = service.generate(knowledge_base, language="Vietnamese")

    assert result["status"] == "ready"
    assert result["model_id"] == "profile-model"
    assert result["stats"]["tags"] == [{"name": "Ops", "count": 1}]
    assert repository.saved[-1][1] == result
    assert model_service.calls == [(7, "profile-model")]


def test_profile_service_clears_empty_kb_without_model_call() -> None:
    repository = _ProfileRepository(rows=[])
    model_service = _ProfileModelService()
    service = KnowledgeBaseProfileService(repository, model_service)

    result = service.generate(_profile_kb(generated_profile={"gist": "stale"}))

    assert result["status"] == "empty"
    assert "gist" not in result
    assert model_service.calls == []


def test_profile_service_skips_unchanged_ready_hash_unless_forced() -> None:
    row = _row("doc-a", title="Runbook", profile=KnowledgeProfile("How to operate"))
    aggregate = build_knowledge_base_profile_aggregate([row])
    existing = {"status": "ready", "aggregate_hash": aggregate.hash, "gist": "current"}
    repository = _ProfileRepository(rows=[row])
    model_service = _ProfileModelService()
    service = KnowledgeBaseProfileService(repository, model_service)
    knowledge_base = _profile_kb(generated_profile=existing)

    assert service.generate(knowledge_base) == existing
    assert model_service.calls == []
    assert service.generate(knowledge_base, force=True)["gist"] == "Operations handbook"
    assert len(model_service.calls) == 1


def test_profile_service_keeps_previous_text_and_records_model_failure() -> None:
    repository = _ProfileRepository(rows=[_row("doc-a", title="Runbook")])
    model_service = _ProfileModelService()
    model_service.error = RuntimeError("provider unavailable")
    service = KnowledgeBaseProfileService(repository, model_service)
    knowledge_base = _profile_kb(
        generated_profile={"gist": "last good", "topics": ["Ops"], "status": "ready"}
    )

    try:
        service.generate(knowledge_base)
    except RuntimeError as error:
        assert str(error) == "provider unavailable"
    else:
        raise AssertionError("provider failures must propagate for retry")

    failed = repository.saved[-1][1]
    assert failed["gist"] == "last good"
    assert failed["status"] == "failed"
    assert failed["error"] == "provider unavailable"
    assert failed["stats"]["document_count"] == 1


def test_profile_service_persists_missing_model_as_terminal_configuration_error() -> (
    None
):
    repository = _ProfileRepository(rows=[_row("doc-a", title="Runbook")])
    service = KnowledgeBaseProfileService(repository, _ProfileModelService())

    try:
        service.generate(
            _profile_kb(summary_model_id="", profile_config={"enabled": True})
        )
    except KnowledgeBaseProfileModelNotConfiguredError:
        pass
    else:
        raise AssertionError("missing model should be reported")

    assert repository.saved[-1][1]["status"] == "failed"


def test_profile_task_handler_skips_missing_or_disabled_and_handles_force() -> None:
    knowledge_base = _profile_kb(profile_config={"enabled": False})
    repository = _ProfileRepository(rows=[], knowledge_base=knowledge_base)
    service = KnowledgeBaseProfileService(repository, _ProfileModelService())

    assert (
        service.handle_task(b'{"tenant_id":7,"knowledge_base_id":"missing"}')
        == "knowledge_base_missing"
    )
    assert (
        service.handle_task(b'{"tenant_id":7,"knowledge_base_id":"kb-1"}')
        == "profile_generation_disabled"
    )
    assert (
        service.handle_task(b'{"tenant_id":7,"knowledge_base_id":"kb-1","force":true}')
        == "completed"
    )


def test_profile_task_treats_missing_model_as_terminal_after_persisting_failure() -> (
    None
):
    knowledge_base = _profile_kb(profile_config={"enabled": True}, summary_model_id="")
    repository = _ProfileRepository(
        rows=[_row("doc-a", title="Runbook")], knowledge_base=knowledge_base
    )
    service = KnowledgeBaseProfileService(repository, _ProfileModelService())

    result = service.handle_task(
        b'{"tenant_id":7,"knowledge_base_id":"kb-1","language":"en-US"}'
    )

    assert result == "model_not_configured"
    assert repository.saved[-1][1]["status"] == "failed"
