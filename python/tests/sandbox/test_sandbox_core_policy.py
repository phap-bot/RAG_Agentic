from __future__ import annotations

import os

import pytest

from rag_agentic.sandbox.policy import (
    CwdOutsideRoots,
    DenyReadCoversWriteRoot,
    NetworkMode,
    Policy,
    WritableRoot,
    path_under,
)


def test_fingerprint_normalizes_set_like_fields_without_mutating_policy(tmp_path) -> None:
    first = Policy(
        writable_roots=[WritableRoot(str(tmp_path / "b"), [str(tmp_path / "b" / "ro")]), WritableRoot(str(tmp_path / "a"))],
        writable_files=[str(tmp_path / "z"), str(tmp_path / "y")],
        readable_roots=[str(tmp_path / "read-b"), str(tmp_path / "read-a")],
        network=NetworkMode.LOOPBACK,
        loopback_ports=[9001, 9000],
        cwd=str(tmp_path / "a"),
    )
    second = Policy(
        writable_roots=[WritableRoot(str(tmp_path / "a")), WritableRoot(str(tmp_path / "b"), [str(tmp_path / "b" / "ro")])],
        writable_files=[str(tmp_path / "y"), str(tmp_path / "z")],
        readable_roots=[str(tmp_path / "read-a"), str(tmp_path / "read-b")],
        network=NetworkMode.LOOPBACK,
        loopback_ports=[9000, 9001],
        cwd=str(tmp_path / "a"),
    )
    assert first.fingerprint() == second.fingerprint()
    assert [root.path for root in first.writable_roots] == [str(tmp_path / "b"), str(tmp_path / "a")]


def test_validate_rejects_deny_read_that_covers_write_root(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    policy = Policy(
        writable_roots=[WritableRoot(str(workspace))],
        deny_read=[str(tmp_path)],
        cwd=str(workspace),
    )
    with pytest.raises(DenyReadCoversWriteRoot):
        policy.validate()


def test_validate_requires_cwd_inside_a_writable_root(tmp_path) -> None:
    policy = Policy(writable_roots=[WritableRoot(str(tmp_path / "workspace"))], cwd=str(tmp_path))
    with pytest.raises(CwdOutsideRoots):
        policy.validate()


def test_path_under_uses_component_boundaries(tmp_path) -> None:
    root = str(tmp_path / "work")
    assert path_under(os.path.join(root, "child"), root)
    assert not path_under(root + "-sibling", root)
