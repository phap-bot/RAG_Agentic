from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.model_usage import (
    ModelUsageRepositoryError,
    SQLModelUsageRepository,
    custom_agents,
    knowledge_bases,
    metadata,
    tenants,
)
from rag_agentic.models.model_usage import (
    ASR_MODEL,
    AUTO_TAG_MODEL,
    CHAT_MODEL,
    EMBEDDING_MODEL,
    FOLLOW_UP_MODEL,
    IMAGE_PROCESSING_MODEL,
    QUESTION_MODEL,
    RERANK_MODEL,
    SUMMARY_MODEL,
    VLM_MODEL,
    WIKI_SYNTHESIS_MODEL,
    ModelUsageDetails,
    ModelUsageMemory,
    ModelUsageResource,
)


def make_repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    return engine, SQLModelUsageRepository(sessionmaker(bind=engine))


def test_knowledge_base_usage_reports_bindings_tenant_and_soft_delete_scope():
    engine, repository = make_repository()
    try:
        with engine.begin() as connection:
            connection.execute(
                insert(knowledge_bases),
                [
                    {
                        "id": "kb-1",
                        "tenant_id": 7,
                        "name": "Alpha",
                        "embedding_model_id": "target",
                        "summary_model_id": "target",
                        "question_generation_config": {"model_id": "target"},
                        "image_processing_config": {"model_id": "target"},
                        "vlm_config": {"model_id": "target"},
                        "asr_config": {"model_id": "target"},
                        "wiki_config": {"synthesis_model_id": "target"},
                        "auto_tag_config": {"model_id": "target"},
                        "deleted_at": None,
                    },
                    {
                        "id": "kb-other",
                        "tenant_id": 8,
                        "name": "Other",
                        "embedding_model_id": "target",
                        "summary_model_id": "",
                        "image_processing_config": {},
                        "vlm_config": {},
                        "asr_config": {},
                        "wiki_config": {},
                        "auto_tag_config": {},
                        "question_generation_config": {},
                        "deleted_at": None,
                    },
                    {
                        "id": "kb-deleted",
                        "tenant_id": 7,
                        "name": "Deleted",
                        "embedding_model_id": "target",
                        "summary_model_id": "",
                        "image_processing_config": {},
                        "vlm_config": {},
                        "asr_config": {},
                        "wiki_config": {},
                        "auto_tag_config": {},
                        "question_generation_config": {},
                        "deleted_at": datetime.now(timezone.utc),
                    },
                ],
            )
        assert repository.count_knowledge_bases(7, "target") == 1
        assert repository.list_knowledge_bases(7, "target")[0].bindings == (
            EMBEDDING_MODEL,
            SUMMARY_MODEL,
            QUESTION_MODEL,
            IMAGE_PROCESSING_MODEL,
            VLM_MODEL,
            ASR_MODEL,
            WIKI_SYNTHESIS_MODEL,
            AUTO_TAG_MODEL,
        )
        assert repository.count_knowledge_bases(8, "target") == 1
    finally:
        engine.dispose()


def test_agent_usage_lists_nested_follow_up_and_caps_results_at_fifty():
    engine, repository = make_repository()
    try:
        records = [
            {
                "id": f"agent-{index:02}",
                "tenant_id": 7,
                "name": f"Agent {index:02}",
                "config": {
                    "model_id": "target",
                    "rerank_model_id": "target",
                    "vlm_model_id": "target",
                    "asr_model_id": "target",
                    "query_understand_model_id": "target",
                    "question_suggestions": {"follow_ups": {"model_id": "target"}},
                },
                "deleted_at": None,
            }
            for index in range(55)
        ]
        records.extend(
            [
                {
                    "id": "foreign",
                    "tenant_id": 8,
                    "name": "Foreign",
                    "config": {"model_id": "target"},
                    "deleted_at": None,
                },
                {
                    "id": "deleted",
                    "tenant_id": 7,
                    "name": "Deleted",
                    "config": {"model_id": "target"},
                    "deleted_at": datetime.now(timezone.utc),
                },
            ]
        )
        with engine.begin() as connection:
            connection.execute(insert(custom_agents), records)
        assert repository.count_agents(7, "target") == 55
        usages = repository.list_agents(7, "target")
        assert len(usages) == 50
        assert usages[0].name == "Agent 00"
        assert usages[0].bindings == (
            CHAT_MODEL,
            RERANK_MODEL,
            VLM_MODEL,
            ASR_MODEL,
            "query_understand_model",
            FOLLOW_UP_MODEL,
        )
    finally:
        engine.dispose()


def test_memory_config_is_tenant_scoped_and_empty_configs_are_ignored():
    engine, repository = make_repository()
    try:
        with engine.begin() as connection:
            connection.execute(
                insert(tenants),
                [
                    {
                        "id": 7,
                        "memory_config": {
                            "enabled": False,
                            "embedding_model_id": "model",
                        },
                    },
                    {"id": 8, "memory_config": None},
                ],
            )
        assert repository.get_memory_config(7) == {
            "enabled": False,
            "embedding_model_id": "model",
        }
        assert repository.get_memory_config(8) is None
        assert repository.get_memory_config(9) is None
    finally:
        engine.dispose()


def test_model_usage_details_serialize_with_go_json_field_names():
    details = ModelUsageDetails(
        knowledge_bases=(ModelUsageResource("kb", "Docs", (EMBEDDING_MODEL,)),),
        long_term_memory=ModelUsageMemory(("extract_model",)),
        knowledge_base_total=4,
    )

    assert details.to_dict() == {
        "knowledge_bases": [
            {"id": "kb", "name": "Docs", "bindings": [EMBEDDING_MODEL]}
        ],
        "agents": [],
        "long_term_memory": {"bindings": ["extract_model"]},
        "knowledge_base_total": 4,
        "agent_total": 0,
    }


def test_usage_query_failure_is_wrapped_and_fails_closed():
    engine, repository = make_repository()
    try:
        custom_agents.drop(engine)
        try:
            repository.count_agents(1, "model")
        except ModelUsageRepositoryError as error:
            assert "count agent model usage" in str(error)
        else:
            raise AssertionError("missing table must fail the usage query")
    finally:
        engine.dispose()
