from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.knowledge_scope_resolution import AgentKnowledgeScope
from rag_agentic.application.knowledge_search_access import SearchCaller
from rag_agentic.application.repository import knowledge_search as search_schema
from rag_agentic.application.repository.knowledge_search_access import (
    SQLKnowledgeBaseSharePermissionLookup,
    kb_shares,
    metadata as sharing_metadata,
    organization_tenant_members,
    organizations,
)
from rag_agentic.application.repository.knowledge_scope import (
    SQLAgentKnowledgeBaseCatalog,
    SQLKnowledgeScopeAccess,
)


def _access():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    search_schema.metadata.create_all(engine)
    sharing_metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    return engine, sessions, SQLKnowledgeScopeAccess(
        sessions, SearchCaller(tenant_id=20, user_id="user-20", tenant_role="admin")
    )


def _kb(kb_id, tenant_id, *, graph=False, deleted_at=None):
    return {
        "id": kb_id,
        "tenant_id": tenant_id,
        "type": "document",
        "indexing_strategy": {"vector_enabled": True},
        "extract_config": {"enabled": graph},
        "deleted_at": deleted_at,
    }


def test_scope_catalog_filters_deleted_and_unauthorized_shared_kbs_and_documents():
    _, sessions, access = _access()
    with sessions.begin() as session:
        session.execute(
            insert(search_schema.knowledge_bases),
            [
                _kb("own-kb", 10, graph=True),
                _kb("shared-kb", 30),
                _kb("deleted-kb", 30, deleted_at=datetime.now(timezone.utc)),
                _kb("outsider-kb", 40),
            ],
        )
        session.execute(insert(organizations), [{"id": "org-1", "deleted_at": None}])
        session.execute(
            insert(organization_tenant_members),
            [
                {"id": "src", "organization_id": "org-1", "tenant_id": 30, "role": "admin"},
                {"id": "caller", "organization_id": "org-1", "tenant_id": 20, "role": "editor"},
            ],
        )
        session.execute(
            insert(kb_shares),
            [
                {"id": "share-active", "knowledge_base_id": "shared-kb", "organization_id": "org-1", "source_tenant_id": 30, "permission": "editor", "deleted_at": None},
                {"id": "share-deleted-kb", "knowledge_base_id": "deleted-kb", "organization_id": "org-1", "source_tenant_id": 30, "permission": "editor", "deleted_at": None},
                {"id": "share-outsider", "knowledge_base_id": "outsider-kb", "organization_id": "org-2", "source_tenant_id": 40, "permission": "editor", "deleted_at": None},
            ],
        )
        session.execute(
            insert(search_schema.search_knowledges),
            [
                {"id": "owned-doc", "tenant_id": 10, "knowledge_base_id": "own-kb", "parse_status": "done", "title": "", "description": "", "source": "", "channel": "", "file_name": "", "metadata": None, "custom_metadata": None, "deleted_at": None},
                {"id": "foreign-doc", "tenant_id": 30, "knowledge_base_id": "shared-kb", "parse_status": "done", "title": "", "description": "", "source": "", "channel": "", "file_name": "", "metadata": None, "custom_metadata": None, "deleted_at": None},
            ],
        )

    catalog = SQLAgentKnowledgeBaseCatalog(
        sessions, SQLKnowledgeBaseSharePermissionLookup(sessions)
    )
    assert {row["id"] for row in catalog.list_shared_knowledge_bases(20, "admin")} == {"shared-kb"}
    assert {row["id"] for row in catalog.list_knowledge_bases(10)} == {"own-kb"}
    assert [row["id"] for row in access.get_knowledge_batch(10, ["owned-doc", "foreign-doc"])] == ["owned-doc"]

    agent = AgentKnowledgeScope(
        tenant_id=10,
        selection_mode="all",
        allowed_tools=("query_knowledge_graph",),
    )
    assert access.resolve_agent_knowledge_base_ids(agent, session_tenant_id=20) == ("own-kb",)


def test_shared_kb_requires_authenticated_user_and_active_source_membership():
    _, sessions, access = _access()
    with sessions.begin() as session:
        session.execute(insert(search_schema.knowledge_bases), [_kb("shared-kb", 30)])
        session.execute(insert(organizations), [{"id": "org-1", "deleted_at": None}])
        session.execute(
            insert(organization_tenant_members),
            [{"id": "caller", "organization_id": "org-1", "tenant_id": 20, "role": "editor"}],
        )
        session.execute(
            insert(kb_shares),
            [{"id": "share", "knowledge_base_id": "shared-kb", "organization_id": "org-1", "source_tenant_id": 30, "permission": "editor", "deleted_at": None}],
        )

    catalog = SQLAgentKnowledgeBaseCatalog(
        sessions, SQLKnowledgeBaseSharePermissionLookup(sessions)
    )
    assert catalog.list_shared_knowledge_bases(20, "admin") == ()
