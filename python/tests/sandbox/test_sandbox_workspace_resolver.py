from __future__ import annotations

import hashlib
import os

import pytest

from rag_agentic.sandbox.workspace import DirLayout, WorkspaceError, WorkspaceResolver, sanitize_segment


class ProjectDirectory:
    def __init__(self, path: str, approved: bool = True, error: Exception | None = None) -> None:
        self.path = path
        self.approved = approved
        self.error = error

    def project_dir_for_session(self, session_id: str) -> tuple[str, bool]:
        if self.error:
            raise self.error
        return self.path, self.approved


def test_sanitize_segment_is_ascii_and_stable() -> None:
    session_id = " session/日本語 with spaces "
    clean_id = session_id.strip()
    expected_visible = "session-----with-spaces"
    assert sanitize_segment(clean_id) == f"{expected_visible}-{hashlib.sha256(clean_id.encode()).digest()[:4].hex()}"
    assert sanitize_segment(clean_id) == sanitize_segment(clean_id)


def test_resolves_bound_project_and_marks_git_protected(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    resolver = WorkspaceResolver(DirLayout(str(tmp_path / "sessions")), ProjectDirectory(str(project)))
    workspace = resolver.resolve("session-1")
    assert workspace.root == os.path.realpath(project)
    assert workspace.kind == "project"
    assert workspace.protect_git


def test_project_symlink_is_resolved_to_approved_target(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    link = tmp_path / "project-link"
    try:
        link.symlink_to(project, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    resolver = WorkspaceResolver(DirLayout(str(tmp_path / "sessions")), ProjectDirectory(str(link)))
    assert resolver.resolve("session").root == os.path.realpath(project)


def test_unbound_session_gets_deterministic_private_directory(tmp_path) -> None:
    session_root = tmp_path / "sessions"
    resolver = WorkspaceResolver(DirLayout(str(session_root)))
    first = resolver.resolve("session/one")
    second = resolver.resolve("session/one")
    assert first == second
    assert first.kind == "session"
    assert not first.protect_git
    assert os.path.isdir(first.root)
    if os.name != "nt":
        assert os.stat(first.root).st_mode & 0o777 == 0o700


def test_rejects_empty_session_id_and_propagates_project_revocation(tmp_path) -> None:
    resolver = WorkspaceResolver(DirLayout(str(tmp_path / "sessions")))
    with pytest.raises(WorkspaceError):
        resolver.resolve("  \n")
    revoked = WorkspaceResolver(
        DirLayout(str(tmp_path / "sessions")),
        ProjectDirectory("", error=WorkspaceError("project binding revoked")),
    )
    with pytest.raises(WorkspaceError, match="revoked"):
        revoked.resolve("session")


def test_does_not_reuse_session_symlink(tmp_path) -> None:
    session_root = tmp_path / "sessions"
    session_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    session_id = "sid"
    path = session_root / f"session-{sanitize_segment(session_id)}"
    try:
        path.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    resolver = WorkspaceResolver(DirLayout(str(session_root)))
    with pytest.raises(WorkspaceError, match="not a real directory"):
        resolver.resolve(session_id)
