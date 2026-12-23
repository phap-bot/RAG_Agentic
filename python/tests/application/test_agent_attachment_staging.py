from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import pytest

from rag_agentic.application.agent_attachment_staging import (
    AgentAttachmentStager,
    sandbox_attachment_path,
)
from rag_agentic.application.query_understanding import ConversationAttachment
from rag_agentic.application.session_sandbox_capability import (
    resolve_session_sandbox_file_store,
    session_sandbox_file_store,
)


@dataclass
class Entry:
    path: str
    size: int


class Store:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.writes: list[str] = []
        self.removes: list[str] = []
        self.timeout_once_path = ""

    def list_session_files(self, session_id, directory):
        assert session_id == "s1"
        return [Entry(path, len(content)) for path, content in self.files.items()]

    def write_session_input_file(self, session_id, path, content):
        assert session_id == "s1"
        self.writes.append(path)
        if path == self.timeout_once_path:
            self.timeout_once_path = ""
            self.files.clear()  # retry resolved the session to a fresh container
            raise TimeoutError("remote filesystem operation timed out")
        self.files[path] = bytes(content)

    def remove_session_input_path(self, session_id, path):
        self.removes.append(path)
        self.files = {
            current: value for current, value in self.files.items()
            if current != path and not current.startswith(path + "/")
        }


class Files:
    def __init__(self, contents):
        self.contents = contents
        self.calls: list[str] = []

    def get_file(self, resource_ref):
        self.calls.append(resource_ref)
        return BytesIO(self.contents[resource_ref])


def attachment(ref="local://t/a", name="report.pdf", size=7, doc_id="doc-a"):
    return ConversationAttachment(
        id=doc_id, file_name=name, file_type=".pdf", file_size=size, resource_ref=ref
    )


def test_stage_deduplicates_reuses_sidecar_and_reconciles_private_input():
    first = attachment()
    path = sandbox_attachment_path(first, "/workspace/input")
    store = Store()
    store.files = {
        "/workspace/input/stale/old.txt": b"old",
        path + ".assets/page.png": b"image",
    }
    files = Files({first.resource_ref: b"content"})
    stager = AgentAttachmentStager(lambda *_: store, files, retry_delay=0)

    staged = stager.stage(
        "s1", "/workspace/input", [first, first], {first.resource_ref: "parsed text"}
    )

    assert len(staged) == 1
    assert staged[0].path == path
    assert staged[0].parsed_path == path + ".parsed.md"
    assert staged[0].attachment_path == "attachment://doc-a"
    assert store.files[path] == b"content"
    assert store.files[path + ".parsed.md"] == b"parsed text"
    assert path + ".assets/page.png" in store.files
    assert "/workspace/input/stale/old.txt" not in store.files
    assert files.calls == [first.resource_ref]

    writes_before = len(store.writes)
    stager.stage("s1", "/workspace/input", [first], {first.resource_ref: "parsed text"})
    assert len(store.writes) == writes_before
    assert files.calls == [first.resource_ref]


def test_stage_reestablishes_prior_files_after_timeout_rebind():
    first = attachment("local://t/a", "a.pdf", 3, "a")
    second = attachment("local://t/b", "b.pdf", 3, "b")
    store = Store()
    store.timeout_once_path = sandbox_attachment_path(second, "/workspace/input")
    files = Files({first.resource_ref: b"one", second.resource_ref: b"two"})
    stager = AgentAttachmentStager(lambda *_: store, files, retry_delay=0)

    staged = stager.stage("s1", "/workspace/input", [first, second])

    assert len(staged) == 2
    assert store.files[sandbox_attachment_path(first, "/workspace/input")] == b"one"
    assert store.files[sandbox_attachment_path(second, "/workspace/input")] == b"two"
    assert files.calls.count(first.resource_ref) == 2  # initial write plus rebind restore


def test_stage_skips_missing_capability_and_empty_host_input_dir():
    attachment_value = attachment()
    files = Files({attachment_value.resource_ref: b"content"})
    no_store = AgentAttachmentStager(lambda *_: None, files)
    empty_layout = AgentAttachmentStager(lambda *_: Store(), files)

    assert no_store.stage("s1", "/workspace/input", [attachment_value]) == ()
    assert empty_layout.stage("s1", "", [attachment_value]) == ()
    assert files.calls == []


def test_stage_enforces_file_size_limit_and_safe_filename():
    item = attachment(size=1)
    stager = AgentAttachmentStager(lambda *_: Store(), Files({item.resource_ref: b"too large"}), max_bytes=4)
    with pytest.raises(ValueError, match="staging limit"):
        stager.stage("s1", "/workspace/input", [item])
    with pytest.raises(ValueError, match="unsafe attachment filename"):
        sandbox_attachment_path(attachment(name="../bad..pdf"), "/workspace/input")


def test_stage_reads_short_binary_chunks_until_eof():
    class ShortReader:
        def __init__(self):
            self.parts = iter((b"ab", b"cd", b"e", b""))

        def read(self, size=-1):
            part = next(self.parts)
            assert len(part) <= size
            return part

        def close(self):
            pass

    class ShortReadFiles:
        def get_file(self, resource_ref):
            return ShortReader()

    item = attachment(size=0)
    store = Store()
    stager = AgentAttachmentStager(lambda *_: store, ShortReadFiles(), max_bytes=5)

    staged = stager.stage("s1", "/workspace/input", [item])

    assert len(staged) == 1
    assert staged[0].size == 5
    assert store.files[staged[0].path] == b"abcde"


def test_stage_removes_files_when_attachment_inventory_is_empty():
    store = Store()
    store.files["/workspace/input/old/file.txt"] = b"old"
    staged = AgentAttachmentStager(lambda *_: store, Files({})).stage("s1", "/workspace/input", [])
    assert staged == ()
    assert store.removes == ["/workspace/input/old/file.txt"]


def test_session_store_is_extracted_from_resolved_session_manager():
    store = Store()

    class Manager:
        def session_file_store(self):
            return store

    class Resolver:
        def __init__(self):
            self.calls = []

        def resolve_for_session(self, context, tenant_id, session_id, config_id):
            self.calls.append((context, tenant_id, session_id, config_id))
            return Manager()

    resolver = Resolver()
    context = object()
    resolved = resolve_session_sandbox_file_store(
        resolver, context, 7, "s1", "remote-cfg"
    )

    assert resolved is store
    assert resolver.calls == [(context, 7, "s1", "remote-cfg")]
    assert session_sandbox_file_store(object()) is None


def test_session_store_resolution_wraps_session_specific_errors():
    class Resolver:
        def resolve_for_session(self, context, tenant_id, session_id, config_id):
            raise LookupError("config missing")

    with pytest.raises(RuntimeError, match="session s1") as error:
        resolve_session_sandbox_file_store(Resolver(), None, 7, "s1", "missing")
    assert isinstance(error.value.__cause__, LookupError)

