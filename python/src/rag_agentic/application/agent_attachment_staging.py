"""Stage durable agent attachments in the session's private input directory."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import posixpath
import time
from typing import BinaryIO, Protocol

from rag_agentic.application.query_understanding import (
    ConversationAttachment,
    StagedAgentAttachment,
)
from rag_agentic.application.session_sandbox_capability import session_sandbox_file_store
from rag_agentic.application.temporary_document_parse import max_file_size_bytes


PARSED_SIDECAR_SUFFIX = ".parsed.md"
ATTACHMENT_ASSETS_SUFFIX = ".assets"
STAGING_RETRY_DELAY_SECONDS = 2.0
REBIND_PASSES = 3


class AttachmentFileService(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...


class SessionAttachmentStore(Protocol):
    def list_session_files(self, session_id: str, directory: str) -> Sequence[object]: ...

    def write_session_input_file(self, session_id: str, path: str, content: bytes) -> None: ...

    def remove_session_input_path(self, session_id: str, path: str) -> None: ...


@dataclass(frozen=True, slots=True)
class _StagedInput:
    path: str
    name: str
    resource_ref: str = ""
    content: bytes | None = None
    size: int = 0


class AgentAttachmentStager:
    """Reconcile current message attachments against a session input directory."""

    def __init__(
        self,
        sandbox_for_session: Callable[[object, int, str, str], object | None],
        file_service: AttachmentFileService | None,
        *,
        max_bytes: int | None = None,
        is_remote_timeout: Callable[[Exception], bool] | None = None,
        retry_delay: float = STAGING_RETRY_DELAY_SECONDS,
    ) -> None:
        self._sandbox_for_session = sandbox_for_session
        self._file_service = file_service
        self._max_bytes = max_file_size_bytes() if max_bytes is None else max_bytes
        self._is_remote_timeout = is_remote_timeout or (lambda exc: isinstance(exc, TimeoutError))
        self._retry_delay = retry_delay

    def stage(
        self,
        session_id: str,
        input_dir: str,
        attachments: Sequence[ConversationAttachment],
        parsed_text_by_resource_ref: Mapping[str, str] | None = None,
        *,
        context: object = None,
        tenant_id: int = 0,
        sandbox_config_id: str = "",
    ) -> tuple[StagedAgentAttachment, ...]:
        if not input_dir.strip():
            return ()
        manager_or_store = self._sandbox_for_session(
            context, tenant_id, session_id, sandbox_config_id
        )
        store = session_sandbox_file_store(manager_or_store)
        if store is None:
            return ()
        if attachments and self._file_service is None:
            raise RuntimeError("file service is unavailable for session input staging")

        unique: list[ConversationAttachment] = []
        seen: set[str] = set()
        for attachment in attachments:
            ref = attachment.resource_ref.strip()
            if ref and ref not in seen:
                seen.add(ref)
                unique.append(attachment)
        entries = store.list_session_files(session_id, input_dir)
        existing = {_entry_path(entry): _entry_size(entry) for entry in entries}
        desired: set[str] = set()
        live_assets: list[str] = []
        staged: list[StagedAgentAttachment] = []
        inputs: list[_StagedInput] = []
        reuse_existing = True
        parsed_text_by_resource_ref = parsed_text_by_resource_ref or {}

        for attachment in unique:
            remote_path = sandbox_attachment_path(attachment, input_dir)
            desired.add(remote_path)
            live_assets.append(remote_path + ATTACHMENT_ASSETS_SUFFIX)
            if not reuse_existing or existing.get(remote_path) != attachment.file_size or attachment.file_size <= 0:
                content = self._read_attachment(attachment)
                rebound = self._write_with_retry(store, session_id, remote_path, content)
                size = len(content)
                inputs.append(_StagedInput(remote_path, attachment.file_name, attachment.resource_ref, size=size))
                if rebound:
                    reuse_existing = False
                    self._reestablish(store, session_id, input_dir, inputs)
            else:
                size = attachment.file_size
                inputs.append(_StagedInput(remote_path, attachment.file_name, attachment.resource_ref, size=size))

            parsed_path = ""
            parsed = parsed_text_by_resource_ref.get(attachment.resource_ref.strip())
            if parsed is not None:
                parsed_bytes = parsed.encode("utf-8")
                parsed_path = remote_path + PARSED_SIDECAR_SUFFIX
                desired.add(parsed_path)
                if not reuse_existing or existing.get(parsed_path) != len(parsed_bytes):
                    store.write_session_input_file(session_id, parsed_path, parsed_bytes)
                inputs.append(_StagedInput(parsed_path, attachment.file_name + PARSED_SIDECAR_SUFFIX,
                                           content=parsed_bytes, size=len(parsed_bytes)))
            staged.append(StagedAgentAttachment(
                name=attachment.file_name, file_type=attachment.file_type, size=size,
                path=remote_path, parsed_path=parsed_path,
                attachment_path=f"attachment://{attachment.id}" if attachment.id.strip() else "",
            ))

        for path in existing:
            if path in desired:
                continue
            if any(path == root or path.startswith(root + "/") for root in live_assets):
                continue
            store.remove_session_input_path(session_id, path)
        return tuple(sorted(staged, key=lambda item: item.path))

    def _read_attachment(self, attachment: ConversationAttachment) -> bytes:
        assert self._file_service is not None
        try:
            reader = self._file_service.get_file(attachment.resource_ref)
        except Exception as exc:
            raise RuntimeError(f"open attachment {attachment.file_name!r}") from exc
        chunks: list[bytes] = []
        total = 0
        read_error = None
        try:
            while total <= self._max_bytes:
                chunk = reader.read(self._max_bytes + 1 - total)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
        except Exception as exc:
            read_error = exc
        try:
            reader.close()
        except Exception as close_error:
            if read_error is None:
                raise RuntimeError(f"close attachment {attachment.file_name!r}") from close_error
        if read_error is not None:
            raise RuntimeError(f"read attachment {attachment.file_name!r}") from read_error
        content = b"".join(chunks)
        if len(content) > self._max_bytes:
            raise ValueError(
                f"attachment {attachment.file_name!r} exceeds sandbox staging limit of {self._max_bytes} bytes"
            )
        return content

    def _write_with_retry(self, store, session_id: str, path: str, content: bytes) -> bool:
        first_error: Exception | None = None
        try:
            store.write_session_input_file(session_id, path, content)
            return False
        except Exception as first:
            if not self._is_remote_timeout(first):
                raise
            first_error = first
        time.sleep(self._retry_delay)
        try:
            store.write_session_input_file(session_id, path, content)
        except Exception as second:
            assert first_error is not None
            raise RuntimeError(
                f"{first_error} (retry after filesystem-op timeout failed: {second})"
            ) from first_error
        return True

    def _reestablish(self, store, session_id: str, input_dir: str, inputs: Sequence[_StagedInput]) -> None:
        for _ in range(REBIND_PASSES):
            entries = store.list_session_files(session_id, input_dir)
            present = {_entry_path(entry): _entry_size(entry) for entry in entries}
            rebound_again = False
            for item in inputs:
                if present.get(item.path) == item.size:
                    continue
                content = item.content
                if content is None:
                    source = ConversationAttachment(file_name=item.name, resource_ref=item.resource_ref)
                    content = self._read_attachment(source)
                    if len(content) != item.size:
                        raise RuntimeError(
                            f"re-stage attachment {item.name!r}: durable content is {len(content)} bytes, expected {item.size}"
                        )
                rebound_again |= self._write_with_retry(store, session_id, item.path, content)
            if not rebound_again:
                return
        raise RuntimeError(
            f"session inputs kept getting killed past the filesystem-op timeout across {REBIND_PASSES} rebinding passes"
        )


def sandbox_attachment_path(attachment: ConversationAttachment, input_dir: str) -> str:
    resource_ref = attachment.resource_ref.strip()
    if not resource_ref:
        raise ValueError(f"attachment {attachment.file_name!r} has no durable storage URL")
    raw_name = attachment.file_name.replace("\\", "/")
    name = posixpath.basename(posixpath.normpath(raw_name))
    if not name or name in {".", ".."} or ".." in name or len(name.encode("utf-8")) > 255:
        raise ValueError(f"unsafe attachment filename {attachment.file_name!r}")
    digest = hashlib.sha256(resource_ref.encode()).digest()[:6].hex()
    return posixpath.join(input_dir, digest, name)


def _entry_path(entry: object) -> str:
    value = entry.get("path", "") if isinstance(entry, Mapping) else getattr(entry, "path", "")
    return posixpath.normpath(str(value))


def _entry_size(entry: object) -> int:
    value = entry.get("size", 0) if isinstance(entry, Mapping) else getattr(entry, "size", 0)
    return int(value or 0)


__all__ = ["AgentAttachmentStager", "SessionAttachmentStore", "sandbox_attachment_path"]
