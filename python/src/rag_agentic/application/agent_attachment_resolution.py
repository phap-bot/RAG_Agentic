"""Resolve durable and parsed sources for attachments in an agent turn."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import logging
import re
from typing import Any, Protocol

from rag_agentic.application.query_understanding import ConversationAttachment


logger = logging.getLogger(__name__)
_TEXT_EXTENSIONS = frozenset(
    {".md", ".markdown", ".txt", ".csv", ".json", ".xml", ".yaml", ".yml", ".log"}
)
_MARKDOWN_IMAGE_REF = re.compile(
    r'!\[[^\]]*\]\([ \t\r\n\f]*<?([^\)\s>]+)>?(?:[ \t\r\n\f]+"[^"]*")?[ \t\r\n\f]*\)'
)


class TemporaryDocumentLookup(Protocol):
    def get_by_id(self, tenant_id: int, document_id: str) -> Mapping[str, Any] | None: ...


@dataclass(frozen=True, slots=True)
class ResolvedAgentAttachments:
    attachments: tuple[ConversationAttachment, ...] = ()
    parsed_text_by_resource_ref: Mapping[str, str] | None = None


def resolve_session_attachment_urls(
    tenant_id: int,
    attachments: Sequence[ConversationAttachment],
    documents: TemporaryDocumentLookup,
) -> ResolvedAgentAttachments:
    """Restore storage refs and parsed Markdown using Go's tenant+ID lookup.

    The temporary-document ID is authoritative when a message omits its URL.
    Existing URLs survive a missing document row for older or already-resolved
    messages; a URL from a different temporary row is never substituted.
    """
    if not attachments:
        return ResolvedAgentAttachments()

    resolved: list[ConversationAttachment] = []
    parsed: dict[str, str] = {}
    for attachment in attachments:
        document_id = attachment.id.strip()
        if not document_id:
            resolved.append(attachment)
            continue
        try:
            document = documents.get_by_id(tenant_id, document_id)
        except Exception as exc:
            raise RuntimeError(
                f"resolve attachment {attachment.file_name!r} storage reference"
            ) from exc

        resource_ref = str((document or {}).get("resource_ref") or "").strip()
        if document is None or not resource_ref:
            if attachment.resource_ref.strip():
                resolved.append(attachment)
            continue

        resource_ref_for_attachment = attachment.resource_ref.strip() or resource_ref
        current = replace(attachment, resource_ref=resource_ref_for_attachment)
        resolved.append(current)
        file_type = str(document.get("file_type") or "").lower()
        content = str(document.get("content") or "")
        if (
            file_type not in _TEXT_EXTENSIONS
            and str(document.get("status") or "") == "ready"
            and content.strip()
            and resource_ref_for_attachment == resource_ref
        ):
            parsed[resource_ref] = number_attachment_images(
                content, viewable_temporary_document_images(document)
            )
    return ResolvedAgentAttachments(tuple(resolved), parsed)


def viewable_temporary_document_images(
    document: Mapping[str, Any],
) -> tuple[Mapping[str, str], ...]:
    """Return nonempty stored images, with image-upload fallback if needed."""
    refs = document.get("image_refs")
    images = tuple(
        image
        for image in refs or ()
        if isinstance(image, Mapping) and isinstance(image.get("url"), str) and image["url"].strip()
    ) if isinstance(refs, (list, tuple)) else ()
    if images:
        return tuple(
            {"url": str(image["url"]), "mime_type": str(image.get("mime_type") or "")}
            for image in images
        )
    resource_ref = str(document.get("resource_ref") or "").strip()
    mime_type = str(document.get("mime_type") or "")
    if mime_type.startswith("image/") and resource_ref:
        return ({"url": resource_ref, "mime_type": mime_type},)
    return ()


def number_attachment_images(
    content: str, images: Sequence[Mapping[str, str]]
) -> str:
    """Annotate Markdown image refs with the 1-based attachment image index."""
    if not images or "![" not in content:
        return content
    positions: dict[str, int] = {}
    for index, image in enumerate(images, start=1):
        url = image.get("url", "")
        if url and url not in positions:
            positions[url] = index

    def mark(match: re.Match[str]) -> str:
        position = positions.get(match.group(1))
        return f"{match.group(0)} [image #{position}]" if position is not None else match.group(0)

    return _MARKDOWN_IMAGE_REF.sub(mark, content)


__all__ = [
    "ResolvedAgentAttachments",
    "TemporaryDocumentLookup",
    "number_attachment_images",
    "resolve_session_attachment_urls",
    "viewable_temporary_document_images",
]
