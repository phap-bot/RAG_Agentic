import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker
from datetime import datetime, timezone

from rag_agentic.application.knowledge_scope_resolution import TagKnowledgeScope
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchReadPolicy,
    SearchCaller,
)
from rag_agentic.application.repository import knowledge_auto_tag, knowledge_search
from rag_agentic.application.repository.knowledge_search_targets import (
    SQLKnowledgeSearchTargetAccess,
)
from rag_agentic.application.knowledge_search_targets import (
    KnowledgeSearchTargetBuildError,
    KnowledgeSearchTargetBuilder,
)


class TargetAccess:
    def __init__(self):
        self.kbs = {
            "docs": {"id": "docs", "tenant_id": 7, "type": "document"},
            "faq": {"id": "faq", "tenant_id": 8, "type": "faq"},
            "denied": {"id": "denied", "tenant_id": 9, "type": "document"},
        }
        self.documents = [
            {"id": "doc-1", "tenant_id": 7, "knowledge_base_id": "docs"},
            {"id": "doc-2", "tenant_id": 7, "knowledge_base_id": "docs"},
            {"id": "faq-doc", "tenant_id": 8, "knowledge_base_id": "faq"},
        ]
        self.tagged = {"docs": ("doc-1", "doc-2")}
        self.fail_documents = False
        self.fail_tags = False

    def get_knowledge_bases_by_ids_only(self, ids):
        return [self.kbs[item] for item in ids if item in self.kbs]

    def can_read_knowledge_base(self, kb_id, tenant_id):
        return kb_id != "denied"

    def get_knowledge_batch_with_shared_access(self, tenant_id, ids):
        if self.fail_documents:
            raise RuntimeError("storage down")
        requested = set(ids)
        return [row for row in self.documents if row["id"] in requested]

    def list_knowledge_ids_by_tag_ids(self, tenant_id, kb_id, tags):
        if self.fail_tags:
            raise RuntimeError("tag index down")
        return self.tagged.get(kb_id, ())


def test_builder_authorizes_full_kbs_and_keeps_explicit_document_scope():
    access = TargetAccess()
    targets = KnowledgeSearchTargetBuilder(access, caller_tenant_id=3).build(
        retrieval_tenant_id=7,
        knowledge_base_ids=("docs", "denied"),
        knowledge_ids=("doc-1", "faq-doc"),
    )

    assert [(target.knowledge_base_id, target.target_type) for target in targets] == [
        ("docs", "knowledge_base"),
        ("faq", "knowledge"),
    ]
    assert targets[1].knowledge_ids == ("faq-doc",)
    assert targets[1].disable_recall_thresholds


def test_document_tag_scope_intersects_mentions_and_merges_tag_ids():
    targets = KnowledgeSearchTargetBuilder(TargetAccess(), caller_tenant_id=7).build(
        retrieval_tenant_id=7,
        knowledge_base_ids=("docs",),
        knowledge_ids=("doc-2",),
        tag_scopes=(
            TagKnowledgeScope("docs", ("tag-a", "tag-a")),
            TagKnowledgeScope("docs", ("tag-b",)),
        ),
    )

    assert len(targets) == 1
    assert targets[0].target_type == "knowledge"
    assert targets[0].knowledge_ids == ("doc-2",)
    assert targets[0].scope_tag_ids == ("tag-a", "tag-b")
    assert targets[0].disable_recall_thresholds


def test_faq_tag_scope_keeps_index_filter_and_full_faq_target():
    target = KnowledgeSearchTargetBuilder(TargetAccess(), caller_tenant_id=8).build(
        retrieval_tenant_id=8,
        knowledge_base_ids=("faq",),
        knowledge_ids=(),
        tag_scopes=(TagKnowledgeScope("faq", ("faq-tag",)),),
    )[0]

    assert target.target_type == "knowledge_base"
    assert target.tag_ids == target.scope_tag_ids == ("faq-tag",)
    assert target.disable_recall_thresholds


def test_document_fetch_failure_keeps_targets_already_built_before_tag_scopes():
    access = TargetAccess()
    access.fail_documents = True
    targets = KnowledgeSearchTargetBuilder(access, caller_tenant_id=7).build(
        7, ("docs",), ("doc-1",), (TagKnowledgeScope("docs", ("tag",)),)
    )
    # A tagged KB is not a full-KB target; document fetch failure returns the
    # existing target list before resolving the remaining tag scope.
    assert targets == ()


def test_tag_resolution_failure_is_reported_with_kb_scope_context():
    access = TargetAccess()
    access.fail_tags = True
    with pytest.raises(KnowledgeSearchTargetBuildError, match="kb_id=docs"):
        KnowledgeSearchTargetBuilder(access, caller_tenant_id=7).build(
            7, ("docs",), (), (TagKnowledgeScope("docs", ("tag",)),)
        )


def test_sql_target_access_reads_tenant_scoped_docs_and_tag_matches():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    knowledge_search.metadata.create_all(engine)
    knowledge_auto_tag._metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as session:
        session.execute(
            insert(knowledge_search.knowledge_bases),
            [{
                "id": "docs",
                "tenant_id": 7,
                "name": "Documents",
                "description": "Runbooks",
                "type": "document",
                "is_temporary": False,
                "indexing_strategy": {"vector_enabled": True},
                "extract_config": {"enabled": False},
                "generated_profile": {"gist": "Operational documentation"},
                "deleted_at": None,
            }],
        )
        session.execute(
            insert(knowledge_search.search_knowledges),
            [
                {"id": "doc-1", "tenant_id": 7, "knowledge_base_id": "docs", "parse_status": "done", "title": "Document one", "description": "", "source": "", "channel": "", "file_name": "doc-one.pdf", "file_type": "pdf", "file_size": 512, "created_at": datetime(2026, 3, 4, tzinfo=timezone.utc), "deleted_at": None},
                {"id": "foreign", "tenant_id": 8, "knowledge_base_id": "docs", "parse_status": "done", "title": "", "description": "", "source": "", "channel": "", "file_name": "", "file_type": "", "file_size": 0, "created_at": None, "deleted_at": None},
            ],
        )
        session.execute(
            insert(knowledge_auto_tag._knowledge_tags),
            [{"id": "tag-1", "tenant_id": 7, "knowledge_base_id": "docs", "name": "alpha"}],
        )
        session.execute(
            insert(knowledge_auto_tag._knowledge_tag_relations),
            [{"knowledge_id": "doc-1", "tag_id": "tag-1"}],
        )

    policy = KnowledgeSearchReadPolicy(SearchCaller(tenant_id=7, user_id="u"))
    access = SQLKnowledgeSearchTargetAccess(sessions, policy)
    kb = access.get_knowledge_bases_by_ids_only(("docs",))[0]
    assert kb["tenant_id"] == 7
    assert kb["name"] == "Documents"
    assert kb["description"] == "Runbooks"
    assert kb["indexing_strategy"] == {"vector_enabled": True}
    assert kb["generated_profile"] == {"gist": "Operational documentation"}
    assert access.get_knowledge_base_by_id_for_tenant("docs", 7) == kb
    assert access.get_knowledge_base_by_id_for_tenant("docs", 8) is None
    assert access.get_knowledge_base_by_id_only("docs") == kb
    selected = access.get_knowledge_batch_with_shared_access(7, ("doc-1", "foreign"))
    assert [row["id"] for row in selected] == ["doc-1"]
    assert selected[0] == {
        "id": "doc-1",
        "tenant_id": 7,
        "knowledge_base_id": "docs",
        "title": "Document one",
        "file_name": "doc-one.pdf",
        "file_type": "pdf",
        "file_size": 512,
        "created_at": datetime(2026, 3, 4),
    }
    assert access.list_knowledge_ids_by_tag_ids(7, "docs", ("tag-1",)) == ("doc-1",)
