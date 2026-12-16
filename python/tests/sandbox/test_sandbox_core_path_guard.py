from __future__ import annotations

import pytest

from rag_agentic.sandbox.path_guard import PathDeniedError, PathGuard
from rag_agentic.sandbox.policy import Policy, WritableRoot


def _guard(root, *, readonly=(), protect_git=False, bare_git=False, readable=(), denied=()):
    return PathGuard(
        Policy(
            writable_roots=[
                WritableRoot(
                    str(root),
                    [str(path) for path in readonly],
                    protect_git_dirs=protect_git,
                    protect_bare_git_dirs=bare_git,
                )
            ],
            readable_roots=[str(path) for path in readable],
            deny_read=[str(path) for path in denied],
            cwd=str(root),
        )
    )


def test_write_read_mkdir_and_check_dir_stay_within_workspace(tmp_path) -> None:
    guard = _guard(tmp_path)
    nested = tmp_path / "new" / "nested"
    guard.mkdir_all(str(nested))
    guard.write_file(str(nested / "note.txt"), b"hello")
    assert guard.read_file(str(nested / "note.txt")) == b"hello"
    assert guard.check_dir(str(nested)) == str(nested)
    assert guard.lstat(str(nested / "note.txt")).st_size == 5


def test_denies_paths_outside_roots_and_read_only_carveouts(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    protected = workspace / ".git"
    protected.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    guard = _guard(workspace, readonly=[protected])
    with pytest.raises(PathDeniedError):
        guard.write_file(str(protected / "config"), b"x")
    with pytest.raises(PathDeniedError):
        guard.read_file(str(elsewhere / "secret"))


def test_deny_read_wins_over_writable_and_readable_roots(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    secret = workspace / "secret"
    secret.mkdir()
    guard = _guard(workspace, readable=[secret], denied=[secret])
    with pytest.raises(PathDeniedError):
        guard.check_read(str(secret / "token"))
    with pytest.raises(PathDeniedError):
        guard.write_file(str(secret / "token"), b"x")


def test_symlink_parent_is_rejected_for_io(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    link = workspace / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    guard = _guard(workspace)
    with pytest.raises(PathDeniedError):
        guard.write_file(str(link / "escape.txt"), b"x")
    assert not (outside / "escape.txt").exists()


def test_probe_resolves_symlink_but_safe_io_refuses_it(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    link = workspace / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    guard = _guard(workspace)
    with pytest.raises(PathDeniedError):
        guard.check_write(str(link / "new.txt"))
    with pytest.raises(PathDeniedError):
        guard.read_file(str(link / "existing.txt"))


def test_protected_git_metadata_and_bare_git_hooks_are_read_only(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    guard = _guard(workspace, protect_git=True, bare_git=True)
    with pytest.raises(PathDeniedError):
        guard.check_write(str(workspace / "repo" / ".git" / "config"))
    with pytest.raises(PathDeniedError):
        guard.check_write(str(workspace / "repo.git" / "hooks" / "pre-commit"))
    assert guard.check_write(str(workspace / "repo.git" / "objects" / "abc")) == str(workspace / "repo.git" / "objects" / "abc")
