from __future__ import annotations

import os

import pytest

from rag_agentic.sandbox.path_guard import PathDeniedError, PathGuard
from rag_agentic.sandbox.policy import NetworkMode, SandboxPolicyError
from rag_agentic.sandbox.policy_builder import (
    Access,
    ApprovalMode,
    FullAccessHasNoPolicy,
    Grant,
    InstallOutsideSkillsRoot,
    PolicyBuildError,
    PolicyBuilder,
    Workspace,
)


def _builder(tmp_path):
    home = tmp_path / "home"
    project = home / "My Project"
    project.mkdir(parents=True)
    builder = PolicyBuilder(str(home), str(home / "App Support" / "RAG Agentic"))
    return builder, Workspace(str(project), protect_git=True)


def test_approval_modes_fail_closed_and_full_has_no_policy(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    assert ApprovalMode.parse(" AUTO ") is ApprovalMode.AUTO
    assert ApprovalMode.parse("unknown") is ApprovalMode.ASK
    assert ApprovalMode.FULL.known("full")
    assert not ApprovalMode.FULL.shipped
    with pytest.raises(FullAccessHasNoPolicy):
        builder.build(ApprovalMode.FULL, workspace)


def test_build_sets_workspace_network_private_roots_and_credentials(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    policy = builder.build(ApprovalMode.ASK, workspace)
    assert policy.cwd == workspace.root
    assert policy.network is NetworkMode.UNRESTRICTED
    assert policy.writable_roots[0].path == workspace.root
    assert policy.writable_roots[0].protect_git_dirs
    assert os.path.join(builder.home, ".ssh") in policy.deny_read
    assert builder.app_data_dir in policy.deny_read
    assert builder.home in policy.private_roots


def test_workspace_policy_blocks_secrets_even_when_inside_write_root(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    policy = builder.build(ApprovalMode.AUTO, workspace)
    guard = PathGuard(policy)
    secret = os.path.join(builder.home, ".ssh", "id_ed25519")
    with pytest.raises(PathDeniedError):
        guard.check_read(secret)


def test_build_rejects_workspace_that_overlaps_appdata_jobs_or_home(tmp_path) -> None:
    builder, _ = _builder(tmp_path)
    invalid = (
        builder.home,
        os.path.join(builder.app_data_dir, "sessions", "one"),
        os.path.join(builder.jobs_root, "one"),
    )
    for root in invalid:
        with pytest.raises(SandboxPolicyError):
            builder.build(ApprovalMode.ASK, Workspace(root))


def test_relax_adds_a_copy_and_preserves_git_metadata_as_read_only(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    base = builder.build(ApprovalMode.AUTO, workspace)
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / ".git").mkdir()
    relaxed = builder.relax(base, Grant(str(extra), Access.WRITE))
    assert len(base.writable_roots) == 1
    assert len(relaxed.writable_roots) == 2
    assert str(extra / ".git") in relaxed.writable_roots[-1].read_only_subpaths
    guard = PathGuard(relaxed)
    with pytest.raises(PathDeniedError):
        guard.check_write(str(extra / ".git" / "hooks" / "pre-commit"))


def test_relax_read_only_does_not_add_a_write_root(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    base = builder.build(ApprovalMode.ASK, workspace)
    extra = tmp_path / "external"
    extra.mkdir()
    result = builder.relax(base, Grant(str(extra), Access.READ))
    assert len(result.writable_roots) == len(base.writable_roots)
    assert str(extra) in result.readable_roots


def test_relax_refuses_credentials_home_and_unknown_access(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    base = builder.build(ApprovalMode.AUTO, workspace)
    for grant in (
        Grant(os.path.join(builder.home, ".ssh"), Access.WRITE),
        Grant(builder.home, Access.WRITE),
        Grant(os.path.join(builder.home, "project"), "execute"),
    ):
        with pytest.raises(SandboxPolicyError):
            builder.relax(base, grant)


def test_build_install_is_confined_to_a_child_of_skills_root(tmp_path) -> None:
    builder, _ = _builder(tmp_path)
    skills = os.path.join(builder.home, ".rag-agentic", "skills")
    builder.with_skills_root(skills)
    target = os.path.join(skills, ".versions", "web", "1")
    policy = builder.build_install(target)
    assert policy.cwd == target
    assert [root.path for root in policy.writable_roots] == [target]
    assert policy.network is NetworkMode.UNRESTRICTED
    with pytest.raises(InstallOutsideSkillsRoot):
        builder.build_install(skills)


def test_file_grant_opens_exactly_one_file(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    base = builder.build(ApprovalMode.AUTO, workspace)
    file_path = tmp_path / "notes.txt"
    file_path.write_text("before", encoding="utf-8")
    relaxed = builder.relax(base, Grant(str(file_path), Access.WRITE, file=True))
    assert relaxed.writable_files == [str(file_path)]
    guard = PathGuard(relaxed)
    guard.write_file(str(file_path), b"after")
    assert guard.read_file(str(file_path)) == b"after"
    with pytest.raises(PathDeniedError):
        guard.write_file(str(file_path.parent / "other.txt"), b"blocked")


def test_file_grant_rejects_swapped_symlink(tmp_path) -> None:
    builder, workspace = _builder(tmp_path)
    base = builder.build(ApprovalMode.ASK, workspace)
    file_path = tmp_path / "granted.txt"
    target = tmp_path / "other.txt"
    file_path.write_text("approved", encoding="utf-8")
    target.write_text("secret", encoding="utf-8")
    try:
        file_path.unlink()
        file_path.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    with pytest.raises(PolicyBuildError):
        builder.relax(base, Grant(str(file_path), Access.WRITE, file=True))


def test_toolchain_bins_returns_only_existing_directories(tmp_path) -> None:
    builder, _ = _builder(tmp_path)
    bin_dir = tmp_path / "home" / ".cargo" / "bin"
    bin_dir.mkdir(parents=True)
    assert str(bin_dir) in builder.toolchain_bins()
