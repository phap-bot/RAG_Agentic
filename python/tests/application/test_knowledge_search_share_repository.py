from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchReadPolicy,
    SearchCaller,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_hydration import KnowledgeSearchHydrator
from rag_agentic.application.repository.knowledge_search import (
    SQLKnowledgeSearchHydrationStorage,
    metadata as search_metadata,
    search_chunks,
    search_knowledges,
)
from rag_agentic.application.repository.knowledge_search_access import (
    SQLKnowledgeBaseSharePermissionLookup,
    kb_shares,
    metadata,
    organization_tenant_members,
    organizations,
)


def test_share_permission_requires_live_share_and_both_tenant_memberships():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    deleted = datetime(2026, 1, 1, tzinfo=timezone.utc)
    try:
        with sessions.begin() as session:
            session.execute(
                insert(organizations),
                [
                    {"id": "valid", "deleted_at": None},
                    {"id": "deleted-org", "deleted_at": deleted},
                    {"id": "missing-source", "deleted_at": None},
                    {"id": "missing-caller", "deleted_at": None},
                ],
            )
            session.execute(
                insert(organization_tenant_members),
                [
                    {"id": "v-source", "organization_id": "valid", "tenant_id": 8, "role": "admin"},
                    {"id": "v-caller", "organization_id": "valid", "tenant_id": 7, "role": "editor"},
                    {"id": "d-source", "organization_id": "deleted-org", "tenant_id": 8, "role": "admin"},
                    {"id": "d-caller", "organization_id": "deleted-org", "tenant_id": 7, "role": "admin"},
                    {"id": "ms-caller", "organization_id": "missing-source", "tenant_id": 7, "role": "admin"},
                    {"id": "mc-source", "organization_id": "missing-caller", "tenant_id": 8, "role": "admin"},
                ],
            )
            session.execute(
                insert(kb_shares),
                [
                    {"id": "share-valid", "knowledge_base_id": "kb", "organization_id": "valid", "source_tenant_id": 8, "permission": "admin", "deleted_at": None},
                    {"id": "share-deleted", "knowledge_base_id": "kb", "organization_id": "deleted-org", "source_tenant_id": 8, "permission": "admin", "deleted_at": None},
                    {"id": "share-missing-source", "knowledge_base_id": "kb", "organization_id": "missing-source", "source_tenant_id": 8, "permission": "admin", "deleted_at": None},
                    {"id": "share-missing-caller", "knowledge_base_id": "kb", "organization_id": "missing-caller", "source_tenant_id": 8, "permission": "admin", "deleted_at": None},
                    {"id": "share-soft-deleted", "knowledge_base_id": "kb", "organization_id": "valid", "source_tenant_id": 8, "permission": "admin", "deleted_at": deleted},
                ],
            )

        lookup = SQLKnowledgeBaseSharePermissionLookup(sessions)

        assert lookup.effective_role_for("kb", 7, "contributor") == "editor"
        assert lookup.effective_role_for("kb", 7, "viewer") == "viewer"
        assert lookup.effective_role_for("kb", 9, "admin") is None
        assert lookup.effective_role_for("", 7, "admin") is None
    finally:
        engine.dispose()


def test_multiple_organization_shares_choose_highest_capped_permission():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    try:
        with sessions.begin() as session:
            session.execute(
                insert(organizations),
                [{"id": "org-a", "deleted_at": None}, {"id": "org-b", "deleted_at": None}],
            )
            session.execute(
                insert(organization_tenant_members),
                [
                    {"id": "a-source", "organization_id": "org-a", "tenant_id": 8, "role": "admin"},
                    {"id": "a-caller", "organization_id": "org-a", "tenant_id": 7, "role": "editor"},
                    {"id": "b-source", "organization_id": "org-b", "tenant_id": 8, "role": "admin"},
                    {"id": "b-caller", "organization_id": "org-b", "tenant_id": 7, "role": "admin"},
                ],
            )
            session.execute(
                insert(kb_shares),
                [
                    {"id": "share-a", "knowledge_base_id": "kb", "organization_id": "org-a", "source_tenant_id": 8, "permission": "admin", "deleted_at": None},
                    {"id": "share-b", "knowledge_base_id": "kb", "organization_id": "org-b", "source_tenant_id": 8, "permission": "viewer", "deleted_at": None},
                ],
            )

        lookup = SQLKnowledgeBaseSharePermissionLookup(sessions)

        assert lookup.effective_role_for("kb", 7, "admin") == "editor"
        # The tenant Viewer cap applies even when organization membership and
        # the share itself both grant admin.
        with sessions.begin() as session:
            session.execute(
                insert(kb_shares),
                [{"id": "share-c", "knowledge_base_id": "kb", "organization_id": "org-b", "source_tenant_id": 8, "permission": "admin", "deleted_at": None}],
            )
        assert lookup.effective_role_for("kb", 7, "viewer") == "viewer"
    finally:
        engine.dispose()


def test_sql_share_lookup_authorizes_shared_kb_hydration_end_to_end():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    search_metadata.create_all(engine)
    metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_knowledges),
                [
                    {
                        "id": "doc",
                        "tenant_id": 8,
                        "knowledge_base_id": "kb-shared",
                        "parse_status": "completed",
                        "title": "Shared doc",
                        "description": "",
                        "source": "",
                        "channel": "api",
                        "file_name": "shared.txt",
                        "metadata": {},
                        "custom_metadata": {},
                        "deleted_at": None,
                    }
                ],
            )
            session.execute(
                insert(search_chunks),
                [
                    {
                        "id": "chunk",
                        "tenant_id": 8,
                        "knowledge_id": "doc",
                        "knowledge_base_id": "kb-shared",
                        "content": "approved content",
                        "content_revision": 0,
                        "chunk_index": 0,
                        "is_enabled": True,
                        "index_status": "ready",
                        "start_at": 0,
                        "end_at": 0,
                        "pre_chunk_id": "",
                        "next_chunk_id": "",
                        "chunk_type": "text",
                        "parent_chunk_id": "",
                        "relation_chunks": None,
                        "metadata": None,
                        "image_info": "",
                        "context_header": "",
                        "source_locators": None,
                        "deleted_at": None,
                    }
                ],
            )
            session.execute(
                insert(organizations), [{"id": "org", "deleted_at": None}]
            )
            session.execute(
                insert(organization_tenant_members),
                [
                    {"id": "source-member", "organization_id": "org", "tenant_id": 8, "role": "admin"},
                    {"id": "caller-member", "organization_id": "org", "tenant_id": 7, "role": "viewer"},
                ],
            )
            session.execute(
                insert(kb_shares),
                [
                    {
                        "id": "share",
                        "knowledge_base_id": "kb-shared",
                        "organization_id": "org",
                        "source_tenant_id": 8,
                        "permission": "admin",
                        "deleted_at": None,
                    }
                ],
            )

        policy = KnowledgeSearchReadPolicy(
            SearchCaller(7, "caller", "viewer"),
            share_lookup=SQLKnowledgeBaseSharePermissionLookup(sessions),
        )
        storage = SQLKnowledgeSearchHydrationStorage(sessions, policy)
        results = KnowledgeSearchHydrator(storage).process(
            7, [SearchIndexHit("chunk", "doc", "kb-shared", 0.82)], 1, True
        )

        assert len(results) == 1
        assert results[0].content_revision == 0
        assert results[0].passage.content == "approved content"
    finally:
        engine.dispose()
