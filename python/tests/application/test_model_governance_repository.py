import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.model_governance import (
    Budget,
    InvalidModelPolicyError,
    ModelGovernancePolicy,
    ModelGovernancePolicyService,
    ModelPolicyRevisionConflictError,
    Price,
    Route,
)
from rag_agentic.application.repository.model_governance import (
    SQLModelGovernancePolicyRepository,
    metadata,
)


@pytest.fixture
def repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    yield SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    engine.dispose()


class ModelInventory:
    def list_for_tenant(self, tenant_id):
        assert tenant_id == 17
        return [
            {"id": "chat-a", "type": "KnowledgeQA", "status": "active"},
            {"id": "chat-b", "type": "KnowledgeQA", "status": "active"},
        ]


def test_policy_read_defaults_to_empty_workspace_policy(repository):
    assert repository.get_policy(17) == ModelGovernancePolicy(tenant_id=17)


def test_policy_save_increments_revision_and_round_trips_full_document(repository):
    policy = ModelGovernancePolicy(
        tenant_id=17,
        budgets=(Budget("tenant", "", "day", "calls", 50, 80, True),),
        prices={"chat-a": Price("USD", input=0.4, output=1.2)},
        routes=(Route("chat-a", ("chat-b",), 4, 120, 30),),
    )

    saved = repository.save_policy(policy)

    assert saved.revision == 1
    assert repository.get_policy(17) == saved


def test_policy_save_rejects_stale_revision_without_overwriting(repository):
    first = repository.save_policy(ModelGovernancePolicy(tenant_id=17))
    changed = ModelGovernancePolicy(
        tenant_id=17,
        revision=1,
        budgets=(Budget("tenant", "", "month", "tokens", 20, 70, True),),
    )
    latest = repository.save_policy(changed)

    with pytest.raises(ModelPolicyRevisionConflictError):
        repository.save_policy(first)

    assert latest.revision == 2
    assert repository.get_policy(17) == latest


def test_policy_service_validates_before_persisting(repository):
    service = ModelGovernancePolicyService(repository, ModelInventory())
    invalid = ModelGovernancePolicy(
        tenant_id=17,
        prices={"missing": Price("USD", input=1)},
    )

    with pytest.raises(InvalidModelPolicyError):
        service.save(invalid)

    assert repository.get_policy(17) == ModelGovernancePolicy(tenant_id=17)


def test_policy_service_validates_then_saves(repository):
    service = ModelGovernancePolicyService(repository, ModelInventory())
    policy = ModelGovernancePolicy(
        tenant_id=17,
        routes=(Route("chat-a", ("chat-b",), 3, 60, 20),),
    )

    saved = service.save(policy)

    assert saved.revision == 1
    assert service.policy(17) == saved
