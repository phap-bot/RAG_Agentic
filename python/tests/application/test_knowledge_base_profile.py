from datetime import UTC, datetime

from rag_agentic.application.document_summary import KnowledgeProfile
from rag_agentic.application.knowledge_base_profile import (
    KnowledgeBaseProfileOutputError,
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
