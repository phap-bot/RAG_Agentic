from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository import agent_prompt_knowledge
from rag_agentic.application.repository.agent_prompt_knowledge import (
    SQLAgentPromptKnowledgeRepository,
)


def _repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    agent_prompt_knowledge._metadata.create_all(engine)
    return sessionmaker(bind=engine), SQLAgentPromptKnowledgeRepository(sessionmaker(bind=engine))


def test_faq_prompt_listing_reads_metadata_filters_tenant_and_orders_stably():
    sessions, repository = _repository()
    old = datetime(2026, 1, 1, tzinfo=timezone.utc)
    new = datetime(2026, 2, 1, tzinfo=timezone.utc)
    with sessions.begin() as session:
        session.execute(
            insert(agent_prompt_knowledge._knowledges),
            [
                {"id": "faq-container", "tenant_id": 7, "knowledge_base_id": "faq-kb", "type": "faq", "parse_status": "completed", "title": "FAQ"},
                {"id": "foreign-container", "tenant_id": 8, "knowledge_base_id": "faq-kb", "type": "faq", "parse_status": "completed", "title": "Foreign"},
            ],
        )
        session.execute(
            insert(agent_prompt_knowledge._chunks),
            [
                {"id": "faq-old", "tenant_id": 7, "knowledge_base_id": "faq-kb", "knowledge_id": "faq-container", "chunk_type": "faq", "status": 2, "metadata": {"standard_question": "Older?", "answers": ["Old answer"]}, "created_at": old, "updated_at": old},
                {"id": "faq-new-a", "tenant_id": 7, "knowledge_base_id": "faq-kb", "knowledge_id": "faq-container", "chunk_type": "faq", "status": 0, "metadata": {"standard_question": "New?", "similar_questions": ["Recent?"], "answers": ["New answer"]}, "created_at": new, "updated_at": new},
                {"id": "faq-new-b", "tenant_id": 7, "knowledge_base_id": "faq-kb", "knowledge_id": "faq-container", "chunk_type": "faq", "status": 2, "metadata": {"standard_question": "Same time"}, "created_at": new, "updated_at": new},
                {"id": "foreign", "tenant_id": 8, "knowledge_base_id": "faq-kb", "knowledge_id": "foreign-container", "chunk_type": "faq", "status": 2, "metadata": {"standard_question": "Private"}, "created_at": new, "updated_at": new},
                {"id": "not-indexed", "tenant_id": 7, "knowledge_base_id": "faq-kb", "knowledge_id": "faq-container", "chunk_type": "faq", "status": 1, "metadata": {"standard_question": "Pending"}, "created_at": new, "updated_at": new},
                {"id": "deleted", "tenant_id": 7, "knowledge_base_id": "faq-kb", "knowledge_id": "faq-container", "chunk_type": "faq", "status": 2, "metadata": {"standard_question": "Deleted"}, "created_at": new, "updated_at": new, "deleted_at": new},
            ],
        )

    page = repository.list_faq_entries(7, "faq-kb", page=1, page_size=2)
    assert page.total == 4
    assert [item["chunk_id"] for item in page.items] == ["faq-new-b", "faq-new-a"]
    assert page.items[1]["standard_question"] == "New?"
    assert page.items[1]["similar_questions"] == ("Recent?",)
    assert page.items[1]["answers"] == ("New answer",)


def test_completed_document_listing_preserves_go_filter_total_order_and_page():
    sessions, repository = _repository()
    timestamp = datetime(2026, 2, 1, tzinfo=timezone.utc)
    with sessions.begin() as session:
        session.execute(
            insert(agent_prompt_knowledge._knowledges),
            [
                {"id": "a", "tenant_id": 7, "knowledge_base_id": "docs", "type": "manual", "parse_status": "completed", "title": "First", "description": "", "file_name": "first.pdf", "file_type": "pdf", "file_size": 9, "created_at": timestamp, "deleted_at": None},
                {"id": "b", "tenant_id": 7, "knowledge_base_id": "docs", "type": "manual", "parse_status": "completed", "title": "Second", "description": "", "file_name": "", "file_type": "", "file_size": 0, "created_at": timestamp, "deleted_at": None},
                {"id": "processing", "tenant_id": 7, "knowledge_base_id": "docs", "type": "manual", "parse_status": "processing", "title": "Ignore", "description": "", "file_name": "", "file_type": "", "file_size": 0, "created_at": None, "deleted_at": None},
                {"id": "deleted", "tenant_id": 7, "knowledge_base_id": "docs", "type": "manual", "parse_status": "completed", "title": "Ignore", "description": "", "file_name": "", "file_type": "", "file_size": 0, "created_at": timestamp, "deleted_at": timestamp},
                {"id": "foreign", "tenant_id": 8, "knowledge_base_id": "docs", "type": "manual", "parse_status": "completed", "title": "Ignore", "description": "", "file_name": "", "file_type": "", "file_size": 0, "created_at": timestamp, "deleted_at": None},
            ],
        )

    page = repository.list_completed_knowledge(7, "docs", page=1, page_size=1)
    assert page.total == 2
    assert page.items[0]["id"] == "a"
    assert page.items[0]["file_name"] == "first.pdf"
    assert page.items[0]["file_size"] == 9
    second_page = repository.list_completed_knowledge(7, "docs", page=2, page_size=1)
    assert second_page.items[0]["id"] == "b"


def test_faq_listing_without_faq_container_is_empty():
    _, repository = _repository()
    page = repository.list_faq_entries(7, "missing", page=1, page_size=10)
    assert page.total == 0
    assert page.items == ()
