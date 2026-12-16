from __future__ import annotations

from rag_agentic.sandbox.denial import Denial, DenialReason
from rag_agentic.sandbox.policy_builder import Access, PolicyBuilder, Workspace


def test_directory_grant_proposal_uses_existing_parent(tmp_path) -> None:
    home = tmp_path / "home"
    workspace_root = home / "project"
    workspace_root.mkdir(parents=True)
    denied_root = tmp_path / "external"
    denied_root.mkdir()
    target = denied_root / "new.txt"
    builder = PolicyBuilder(str(home), str(home / "app-data"))
    policy = builder.build("ask", Workspace(str(workspace_root)))
    grant = builder.propose_grant(
        policy,
        Denial(DenialReason.PERMISSION_DENIED, str(target)),
        str(workspace_root),
    )
    assert grant is not None
    assert grant.path == str(denied_root)
    assert grant.access is Access.WRITE


def test_directory_grant_requires_classified_denial_and_existing_parent(tmp_path) -> None:
    home = tmp_path / "home"
    workspace_root = home / "project"
    workspace_root.mkdir(parents=True)
    builder = PolicyBuilder(str(home), str(home / "app-data"))
    policy = builder.build("ask", Workspace(str(workspace_root)))
    assert builder.propose_grant(policy, Denial(), str(workspace_root)) is None
    missing = tmp_path / "missing" / "deep" / "file"
    denial = Denial(DenialReason.PERMISSION_DENIED, str(missing))
    assert builder.propose_grant(policy, denial, str(workspace_root)) is None


def test_file_grant_proposal_only_offers_one_file_or_missing_file(tmp_path) -> None:
    home = tmp_path / "home"
    workspace_root = home / "project"
    workspace_root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    file_path = outside / "new.txt"
    builder = PolicyBuilder(str(home), str(home / "app-data"))
    policy = builder.build("auto", Workspace(str(workspace_root)))
    grant = builder.propose_file_grant(policy, str(file_path))
    assert grant is not None
    assert grant.path == str(file_path)
    assert grant.file
    assert builder.propose_file_grant(policy, str(outside)) is None


def test_file_grant_never_proposes_credential_paths(tmp_path) -> None:
    home = tmp_path / "home"
    workspace_root = home / "project"
    ssh = home / ".ssh"
    workspace_root.mkdir(parents=True)
    ssh.mkdir()
    secret = ssh / "id_ed25519"
    secret.touch()
    builder = PolicyBuilder(str(home), str(home / "app-data"))
    policy = builder.build("auto", Workspace(str(workspace_root)))
    assert builder.propose_file_grant(policy, str(secret)) is None
