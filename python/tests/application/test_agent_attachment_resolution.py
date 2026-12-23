import pytest

from rag_agentic.application.agent_attachment_resolution import (
    number_attachment_images,
    resolve_session_attachment_urls,
    viewable_temporary_document_images,
)
from rag_agentic.application.query_understanding import ConversationAttachment


class TemporaryDocuments:
    def __init__(self, rows=(), error=None):
        self.rows = {row["id"]: row for row in rows}
        self.error = error
        self.calls = []

    def get_by_id(self, tenant_id, document_id):
        self.calls.append((tenant_id, document_id))
        if self.error is not None:
            raise self.error
        row = self.rows.get(document_id)
        if row is None or row["tenant_id"] != tenant_id or row.get("deleted_at") is not None:
            return None
        return row


def test_resolution_restores_parent_document_url_and_numbers_stored_images():
    repository = TemporaryDocuments(
        [
            {
                "id": "doc-1",
                "tenant_id": 7,
                "session_id": "parent-session",
                "resource_ref": "local://tenant/source.pdf",
                "file_type": ".pdf",
                "mime_type": "application/pdf",
                "status": "ready",
                "content": (
                    "Before ![first](/page-one.png) and "
                    "![second](</page-two.png> \"caption\") plus ![external](https://other/x.png)"
                ),
                "image_refs": [
                    {"url": "/page-one.png"},
                    {"url": ""},
                    {"url": "/page-two.png"},
                ],
            }
        ]
    )
    source = ConversationAttachment(id="doc-1", file_name="source.pdf")

    result = resolve_session_attachment_urls(7, (source,), repository)

    assert result.attachments[0].resource_ref == "local://tenant/source.pdf"
    assert result.parsed_text_by_resource_ref == {
        "local://tenant/source.pdf": (
            "Before ![first](/page-one.png) [image #1] and "
            "![second](</page-two.png> \"caption\") [image #2] plus "
            "![external](https://other/x.png)"
        )
    }
    assert repository.calls == [(7, "doc-1")]


def test_resolution_keeps_existing_url_when_document_is_missing_and_skips_unresolvable():
    repository = TemporaryDocuments()
    existing = ConversationAttachment(id="gone", resource_ref="local://existing/file", file_name="old.txt")
    missing = ConversationAttachment(id="gone-no-url", file_name="missing.pdf")
    inline = ConversationAttachment(file_name="inline.txt", content="inline")

    result = resolve_session_attachment_urls(9, (existing, missing, inline), repository)

    assert result.attachments == (existing, inline)
    assert result.parsed_text_by_resource_ref == {}
    assert repository.calls == [(9, "gone"), (9, "gone-no-url")]


def test_resolution_preserves_existing_resource_ref_and_does_not_use_other_row_content():
    repository = TemporaryDocuments(
        [
            {
                "id": "doc-1",
                "tenant_id": 7,
                "resource_ref": "local://tenant/current.pdf",
                "file_type": ".pdf",
                "status": "ready",
                "content": "![page](/page.png)",
                "image_refs": [{"url": "/page.png"}],
            }
        ]
    )
    attachment = ConversationAttachment(
        id="doc-1", resource_ref="local://tenant/other.pdf", file_name="other.pdf"
    )

    result = resolve_session_attachment_urls(7, (attachment,), repository)

    assert result.attachments[0].resource_ref == "local://tenant/other.pdf"
    assert result.parsed_text_by_resource_ref == {}


def test_image_upload_fallback_is_used_only_without_stored_image_refs():
    document = {
        "resource_ref": "local://tenant/image.png",
        "mime_type": "image/png",
        "image_refs": [{"url": ""}],
    }
    assert viewable_temporary_document_images(document) == (
        {"url": "local://tenant/image.png", "mime_type": "image/png"},
    )
    assert viewable_temporary_document_images(
        {**document, "image_refs": [{"url": "/stored.png", "mime_type": "image/png"}]}
    ) == ({"url": "/stored.png", "mime_type": "image/png"},)


def test_image_marking_leaves_unknown_refs_and_text_without_images_unchanged():
    content = "![known](/a.png) ![unknown](/b.png)"
    assert number_attachment_images(content, [{"url": "/a.png"}]) == (
        "![known](/a.png) [image #1] ![unknown](/b.png)"
    )
    assert number_attachment_images(content, ()) == content


def test_resolution_wraps_repository_failures_with_attachment_context():
    repository = TemporaryDocuments(error=RuntimeError("database down"))
    with pytest.raises(RuntimeError, match="resolve attachment 'report.pdf'") as caught:
        resolve_session_attachment_urls(
            7, (ConversationAttachment(id="doc", file_name="report.pdf"),), repository
        )
    assert isinstance(caught.value.__cause__, RuntimeError)
