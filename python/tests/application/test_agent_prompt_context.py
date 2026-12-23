from datetime import datetime, timezone

import pytest

from rag_agentic.agent.runtime_context import RuntimeContextOptions, render_runtime_context
from rag_agentic.application.agent_knowledge_snapshot import AgentKnowledgeBaseSnapshot
from rag_agentic.application.agent_prompt_context import (
    KnowledgeListingPage,
    SelectedDocumentMetadataError,
    build_agent_knowledge_base_prompt_info,
    resolve_selected_document_prompt_info,
)


class KnowledgeBaseRepository:
    def __init__(self, rows=(), error_ids=()):
        self.rows = {row["id"]: row for row in rows}
        self.error_ids = set(error_ids)

    def get_knowledge_bases_by_ids_only(self, knowledge_base_ids):
        return tuple(self.rows[kb_id] for kb_id in knowledge_base_ids if kb_id in self.rows)

    def get_knowledge_base_by_id(self, knowledge_base_id):
        if knowledge_base_id in self.error_ids:
            raise RuntimeError("lookup failed")
        return self.rows.get(knowledge_base_id)

    def get_knowledge_base_by_id_only(self, knowledge_base_id):
        return self.rows.get(knowledge_base_id)


class KnowledgeRepository:
    def __init__(
        self,
        faq_pages=None,
        document_pages=None,
        faq_errors=(),
        document_errors=(),
        selected_documents=(),
        selected_error=None,
    ):
        self.faq_pages = faq_pages or {}
        self.document_pages = document_pages or {}
        self.faq_errors = set(faq_errors)
        self.document_errors = set(document_errors)
        self.selected_documents = tuple(selected_documents)
        self.selected_error = selected_error
        self.calls = []

    def list_faq_entries(self, tenant_id, knowledge_base_id, *, page, page_size):
        self.calls.append(("faq", tenant_id, knowledge_base_id, page, page_size))
        if knowledge_base_id in self.faq_errors:
            raise RuntimeError("FAQ listing failed")
        return self.faq_pages.get(knowledge_base_id)

    def list_completed_knowledge(self, tenant_id, knowledge_base_id, *, page, page_size):
        self.calls.append(("documents", tenant_id, knowledge_base_id, page, page_size))
        if knowledge_base_id in self.document_errors:
            raise RuntimeError("document listing failed")
        return self.document_pages.get(knowledge_base_id)

    def get_knowledge_batch_with_shared_access(self, tenant_id, knowledge_ids):
        self.calls.append(("selected", tenant_id, tuple(knowledge_ids)))
        if self.selected_error is not None:
            raise self.selected_error
        return self.selected_documents


def _snapshot(rows, *, error_ids=()):
    return AgentKnowledgeBaseSnapshot.load(KnowledgeBaseRepository(rows, error_ids), [row["id"] for row in rows])


def test_prompt_context_builds_faq_and_document_summaries_under_source_tenant():
    bases = [
        {
            "id": "shared-faq",
            "tenant_id": 42,
            "name": "Shared FAQs",
            "type": "faq",
            "indexing_strategy": {"vector_enabled": True},
            "generated_profile": {"gist": "Frequently asked product questions"},
        },
        {
            "id": "shared-docs",
            "tenant_id": 42,
            "name": "Shared Documents",
            "indexing_strategy": {"wiki_enabled": True},
        },
        {"id": "temporary", "tenant_id": 7, "is_temporary": True},
    ]
    faq = KnowledgeRepository(
        faq_pages={
            "shared-faq": KnowledgeListingPage(
                4,
                [
                    {
                        "chunk_id": "chunk-1",
                        "knowledge_id": "doc-faq",
                        "knowledge_base_id": "shared-faq",
                        "standard_question": "Where is the manual?",
                        "similar_questions": ["How do I find it?"],
                        "answers": ["In the help center."],
                        "created_at": datetime(2026, 2, 3, tzinfo=timezone.utc),
                    }
                ],
            )
        },
        document_pages={
            "shared-docs": KnowledgeListingPage(
                1,
                [
                    {
                        "id": "doc-1",
                        "title": "Runbook",
                        "file_name": "runbook.pdf",
                        "file_type": "pdf",
                        "file_size": 100,
                        "created_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
                    }
                ],
            )
        },
    )

    infos = build_agent_knowledge_base_prompt_info(
        ["shared-faq", "shared-docs", "temporary"],
        {"shared-faq": 42, "shared-docs": 42},
        caller_tenant_id=7,
        snapshot=_snapshot(bases),
        knowledge=faq,
    )

    assert [info.id for info in infos] == ["shared-faq", "shared-docs"]
    assert infos[0].doc_count == 4
    assert infos[0].capabilities == ("chunks",)
    assert infos[0].recent_docs[0].faq_standard_question == "Where is the manual?"
    assert infos[0].recent_docs[0].created_at == "2026-02-03"
    assert infos[0].profile == {"gist": "Frequently asked product questions"}
    assert infos[1].capabilities == ("wiki",)
    assert infos[1].recent_docs[0].file_name == "runbook.pdf"
    assert faq.calls == [
        ("faq", 42, "shared-faq", 1, 10),
        ("documents", 42, "shared-docs", 1, 10),
    ]


def test_empty_or_failed_faq_listing_falls_back_to_completed_documents():
    bases = [{"id": "faq-empty", "type": "faq"}, {"id": "faq-error", "type": "faq"}]
    knowledge = KnowledgeRepository(
        faq_pages={"faq-empty": KnowledgeListingPage(5, ())},
        document_pages={"faq-empty": KnowledgeListingPage(2, [{"id": "doc-2", "title": "Fallback"}])},
        faq_errors=("faq-error",),
        document_errors=("faq-error",),
    )

    infos = build_agent_knowledge_base_prompt_info(
        ["faq-empty", "faq-error"],
        {},
        caller_tenant_id=7,
        snapshot=_snapshot(bases),
        knowledge=knowledge,
    )

    assert infos[0].doc_count == 2
    assert infos[0].recent_docs[0].title == "Fallback"
    assert infos[1].doc_count == 0
    assert infos[1].recent_docs == ()
    assert ("documents", 7, "faq-empty", 1, 10) in knowledge.calls


def test_missing_knowledge_base_metadata_uses_id_placeholder_and_listing_failure_is_soft():
    bases = [{"id": "kb-1", "name": "KB"}]
    knowledge = KnowledgeRepository(document_errors=("kb-1",))

    infos = build_agent_knowledge_base_prompt_info(
        ["missing", "kb-1"],
        {"kb-1": 0},
        caller_tenant_id=7,
        snapshot=_snapshot(bases),
        knowledge=knowledge,
    )

    assert infos[0].id == "missing"
    assert infos[0].name == ""
    assert infos[0].type == "document"
    assert infos[1].name == "KB"
    assert infos[1].doc_count == 0
    assert knowledge.calls == [("documents", 7, "kb-1", 1, 10)]


def test_selected_documents_preserve_request_order_and_skip_missing_ids():
    knowledge = KnowledgeRepository(
        selected_documents=(
            {
                "id": "doc-2",
                "knowledge_base_id": "shared-kb",
                "title": "Second",
                "file_name": "second.pdf",
                "file_type": "pdf",
            },
            {
                "id": "doc-1",
                "knowledge_base_id": "own-kb",
                "title": "First",
                "file_name": "first.docx",
                "file_type": "docx",
            },
        )
    )

    selected = resolve_selected_document_prompt_info(
        ("doc-1", "missing", "doc-2", "doc-1"),
        caller_tenant_id=7,
        knowledge=knowledge,
    )

    assert [(doc.knowledge_id, doc.title, doc.file_type) for doc in selected] == [
        ("doc-1", "First", "docx"),
        ("doc-2", "Second", "pdf"),
        ("doc-1", "First", "docx"),
    ]
    assert selected[1].knowledge_base_id == "shared-kb"
    rendered = render_runtime_context(RuntimeContextOptions(pinned_documents=(selected[0],)))
    assert '<document knowledge_id="doc-1" title="First" file_type="docx" />' in rendered
    assert knowledge.calls == [("selected", 7, ("doc-1", "missing", "doc-2", "doc-1"))]


def test_selected_document_batch_error_is_propagated_and_empty_input_skips_repository():
    knowledge = KnowledgeRepository(selected_error=RuntimeError("repository unavailable"))

    assert resolve_selected_document_prompt_info((), caller_tenant_id=7, knowledge=knowledge) == ()
    with pytest.raises(SelectedDocumentMetadataError) as caught:
        resolve_selected_document_prompt_info(
            ("doc-1",), caller_tenant_id=7, knowledge=knowledge
        )
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert knowledge.calls == [("selected", 7, ("doc-1",))]
