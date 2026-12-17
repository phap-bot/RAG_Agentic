import json

import pytest

from rag_agentic.application.knowledge_post_process_config import (
    resolve_knowledge_post_process_policy,
)


def test_defaults_match_go_postprocess_defaults():
    policy = resolve_knowledge_post_process_policy({}, {})
    assert policy.summary_enabled
    assert not policy.question_generation_enabled
    assert policy.question_count == 0
    assert policy.needs_embedding_model
    assert not policy.graph_enabled
    assert not policy.wiki_indexing_enabled
    assert not policy.wiki_auto_generate_enabled
    assert not policy.auto_tag_enabled
    assert policy.knowledge_base_type == "document"


def test_resolves_kb_indexing_and_generation_configuration():
    policy = resolve_knowledge_post_process_policy(
        {},
        {
            "type": "document",
            "summary_model_id": "summary",
            "indexing_strategy": {
                "vector_enabled": True,
                "keyword_enabled": False,
                "graph_enabled": True,
                "wiki_enabled": True,
            },
            "question_generation_config": {
                "enabled": True,
                "question_count": 5,
            },
            "extract_config": {"enabled": True},
            "wiki_config": {},
            "auto_tag_config": {"enabled": True},
        },
    )
    assert policy.needs_embedding_model
    assert policy.question_generation_enabled
    assert policy.question_count == 5
    assert policy.graph_enabled
    assert policy.wiki_indexing_enabled
    assert policy.wiki_auto_generate_enabled  # missing auto_generate defaults true
    assert policy.auto_tag_enabled


@pytest.mark.parametrize("metadata", [{}, {"process_overrides": None}])
def test_no_document_overrides_preserves_kb_defaults(metadata):
    policy = resolve_knowledge_post_process_policy(
        {"metadata": metadata},
        {
            "indexing_strategy": {"graph_enabled": True},
            "extract_config": {"enabled": True},
            "question_generation_config": {"enabled": True, "question_count": 6},
        },
    )
    assert policy.summary_enabled
    assert policy.graph_enabled
    assert policy.question_generation_enabled
    assert policy.question_count == 6


def test_document_overrides_replace_optional_enrichment_switches():
    policy = resolve_knowledge_post_process_policy(
        {
            "metadata": {
                "process_overrides": {
                    "summary_enabled": False,
                    "graph_enabled": True,
                    "question_generation_config": {
                        "enabled": True,
                        "question_count": 2,
                    },
                }
            }
        },
        {
            "indexing_strategy": {
                "graph_enabled": False,
                "wiki_enabled": True,
            },
            "extract_config": {"enabled": False},
            "question_generation_config": {"enabled": False, "question_count": 8},
            "wiki_config": {"auto_generate": False},
        },
    )
    assert not policy.summary_enabled
    assert not policy.graph_enabled  # Graph extraction requires extract_config.enabled.
    assert policy.question_generation_enabled
    assert policy.question_count == 2
    assert policy.wiki_indexing_enabled
    assert not policy.wiki_auto_generate_enabled


def test_partial_question_override_uses_zero_values_then_planner_default():
    policy = resolve_knowledge_post_process_policy(
        {
            "metadata": {
                "process_overrides": {
                    "question_generation_config": {"enabled": True}
                }
            }
        },
        {"question_generation_config": {"enabled": False, "question_count": 8}},
    )
    assert policy.question_generation_enabled
    assert policy.question_count == 0


@pytest.mark.parametrize(
    "overrides",
    [
        "not-json",
        {"summary_enabled": "false"},
        {"graph_enabled": 1},
        {"question_generation_config": {"question_count": True}},
    ],
)
def test_malformed_override_object_is_ignored_as_a_whole(overrides):
    policy = resolve_knowledge_post_process_policy(
        {"metadata": {"process_overrides": overrides}},
        {
            "indexing_strategy": {"graph_enabled": True},
            "extract_config": {"enabled": True},
            "question_generation_config": {"enabled": True, "question_count": 4},
        },
    )
    assert policy.summary_enabled
    assert policy.graph_enabled
    assert policy.question_generation_enabled
    assert policy.question_count == 4


def test_json_encoded_database_fields_are_supported():
    policy = resolve_knowledge_post_process_policy(
        {"metadata": json.dumps({"process_overrides": {"summary_enabled": False}})},
        {
            "indexing_strategy": json.dumps({"vector_enabled": True}),
            "question_generation_config": json.dumps({"enabled": True}),
        },
    )
    assert not policy.summary_enabled
    assert policy.needs_embedding_model
    assert policy.question_generation_enabled
