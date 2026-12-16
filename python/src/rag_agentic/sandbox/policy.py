"""Platform-neutral sandbox policy contracts and validation.

Port of ``internal/localsandbox/core/policy.go``. Platform backends compile
this value object into OS restrictions; the Python path guard enforces the
same roots for trusted file operations.

Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/policy.go
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


class NetworkMode(IntEnum):
    DENIED = 0
    LOOPBACK = 1
    UNRESTRICTED = 2


class SandboxPolicyError(ValueError):
    """Base policy validation error."""


class NoWritableRoot(SandboxPolicyError):
    pass


class FilesystemRootDenied(SandboxPolicyError):
    pass


class CwdOutsideRoots(SandboxPolicyError):
    pass


class RelativePolicyPath(SandboxPolicyError):
    pass


class DenyReadCoversWriteRoot(SandboxPolicyError):
    pass


class WorkspaceTooBroad(SandboxPolicyError):
    pass


@dataclass
class WritableRoot:
    path: str
    read_only_subpaths: list[str] = field(default_factory=list)
    protect_git_dirs: bool = False
    protect_bare_git_dirs: bool = False

    def clone(self) -> WritableRoot:
        return WritableRoot(
            self.path,
            list(self.read_only_subpaths),
            self.protect_git_dirs,
            self.protect_bare_git_dirs,
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "Path": self.path,
            "ReadOnlySubpaths": self.read_only_subpaths or None,
            "ProtectGitDirs": self.protect_git_dirs,
            "ProtectBareGitDirs": self.protect_bare_git_dirs,
        }


@dataclass
class Policy:
    writable_roots: list[WritableRoot] = field(default_factory=list)
    writable_files: list[str] = field(default_factory=list)
    readable_roots: list[str] = field(default_factory=list)
    private_roots: list[str] = field(default_factory=list)
    deny_read: list[str] = field(default_factory=list)
    network: NetworkMode = NetworkMode.DENIED
    loopback_ports: list[int] = field(default_factory=list)
    cwd: str = ""

    def clone(self) -> Policy:
        return Policy(
            writable_roots=[root.clone() for root in self.writable_roots],
            writable_files=list(self.writable_files),
            readable_roots=list(self.readable_roots),
            private_roots=list(self.private_roots),
            deny_read=list(self.deny_read),
            network=self.network,
            loopback_ports=list(self.loopback_ports),
            cwd=self.cwd,
        )

    def validate(self) -> None:
        """Check every invariant required by both a backend and PathGuard."""
        for root in self.writable_roots:
            _check_absolute(root.path)
            if _is_filesystem_root(root.path):
                raise FilesystemRootDenied(f"writable root {root.path!r} is a filesystem root")
            if _is_well_known_wide_root(root.path):
                raise WorkspaceTooBroad(f"writable root {root.path!r} is too broad")
            for subpath in root.read_only_subpaths:
                _check_absolute(subpath)
                if not path_under(subpath, root.path):
                    raise SandboxPolicyError(
                        f"read-only subpath {subpath!r} is outside writable root {root.path!r}"
                    )

        for path in self.writable_files + self.readable_roots + self.private_roots + self.deny_read:
            _check_absolute(path)
        for path in self.writable_files:
            if _is_filesystem_root(path):
                raise FilesystemRootDenied(f"writable file {path!r} is a filesystem root")
        for path in self.private_roots + self.deny_read:
            if _is_filesystem_root(path):
                label = "private root" if path in self.private_roots else "deny-read path"
                raise FilesystemRootDenied(f"{label} {path!r} is a filesystem root")

        for denied in self.deny_read:
            for root in self.writable_roots:
                if path_under(root.path, denied):
                    raise DenyReadCoversWriteRoot(f"deny-read path {denied!r} covers {root.path!r}")
            for path in self.writable_files:
                if path_under(path, denied):
                    raise DenyReadCoversWriteRoot(f"deny-read path {denied!r} covers {path!r}")

        for root in self.writable_roots:
            _reject_resolved_grant(self, root.path)
        for path in self.writable_files:
            _reject_resolved_grant(self, path)

        _check_absolute(self.cwd)
        if not self.writable_roots:
            if any(path_under(self.cwd, root) for root in self.readable_roots):
                return
            raise NoWritableRoot("policy has no writable root containing cwd")
        if not any(path_under(self.cwd, root.path) for root in self.writable_roots):
            raise CwdOutsideRoots(f"cwd {self.cwd!r} is outside writable roots")

    def fingerprint(self) -> str:
        """Return the stable Go-compatible SHA256 policy fingerprint."""
        canonical = self.clone()
        for root in canonical.writable_roots:
            root.read_only_subpaths.sort()
        canonical.writable_roots.sort(key=lambda row: row.path)
        canonical.writable_files.sort()
        canonical.readable_roots.sort()
        canonical.private_roots.sort()
        canonical.deny_read.sort()
        canonical.loopback_ports.sort()
        encoded = json.dumps(
            canonical.to_wire(), ensure_ascii=False, separators=(",", ":")
        )
        # encoding/json escapes HTML-sensitive bytes and the JavaScript line
        # separators by default; keep cross-runtime fingerprints identical.
        for char, escape in (("&", r"\u0026"), ("<", r"\u003c"), (">", r"\u003e"),
                             ("\u2028", r"\u2028"), ("\u2029", r"\u2029")):
            encoded = encoded.replace(char, escape)
        payload = encoded.encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_wire(self) -> dict[str, Any]:
        """Serialize with Go struct field names for cross-runtime parity."""
        return {
            "WritableRoots": [root.to_wire() for root in self.writable_roots] or None,
            "WritableFiles": self.writable_files or None,
            "ReadableRoots": self.readable_roots or None,
            "PrivateRoots": self.private_roots or None,
            "DenyRead": self.deny_read or None,
            "Network": int(self.network),
            "LoopbackPorts": self.loopback_ports or None,
            "Cwd": self.cwd,
        }


def path_under(child: str, root: str) -> bool:
    """Return whether a cleaned absolute path is equal to or below root."""
    if not child or not root:
        return False
    child_cmp, root_cmp = _comparison_path(child), _comparison_path(root)
    try:
        return os.path.commonpath((child_cmp, root_cmp)) == root_cmp
    except ValueError:
        return False


def same_path(left: str, right: str) -> bool:
    return bool(left and right and path_under(left, right) and path_under(right, left))


def resolve_existing_prefix(path: str) -> str:
    """Resolve existing symlinks while preserving a not-yet-created suffix."""
    if not path or not os.path.isabs(path):
        raise RelativePolicyPath(f"path {path!r} is not absolute")
    current = os.path.normpath(path)
    remainder: list[str] = []
    while True:
        try:
            resolved = os.path.realpath(current, strict=True)
            return os.path.normpath(os.path.join(resolved, *reversed(remainder)))
        except FileNotFoundError:
            parent, name = os.path.split(current)
            if not parent or parent == current:
                raise FileNotFoundError(f"path {path!r} has no existing ancestor")
            if name:
                remainder.append(name)
            current = parent


def _reject_resolved_grant(policy: Policy, path: str) -> None:
    if _has_git_component(path):
        raise WorkspaceTooBroad(f"git metadata path {path!r} cannot be writable")
    system_roots = ("/System", "/usr", "/bin", "/sbin", "/etc", "/private/etc", "/Library")
    if any(path_under(path, root) for root in system_roots if os.path.isabs(root)):
        raise WorkspaceTooBroad(f"system path {path!r} cannot be writable")
    if any(path_under(path, denied) for denied in policy.deny_read):
        raise WorkspaceTooBroad(f"read-denied path {path!r} cannot be writable")
    if _is_filesystem_root(path) or _is_well_known_wide_root(path):
        raise WorkspaceTooBroad(f"path {path!r} is too broad")
    for private in policy.private_roots:
        if private in {"/Users", "/Volumes", "/var", "/private/var"}:
            continue
        if path_under(private, path) or path_under(path, os.path.join(private, "Library")):
            raise WorkspaceTooBroad(f"path {path!r} would reopen private data")
    for root in policy.writable_roots:
        for read_only in root.read_only_subpaths:
            resolved_read_only = read_only
            try:
                candidate = resolve_existing_prefix(read_only)
                if candidate != read_only:
                    resolved_read_only = candidate
            except OSError:
                pass
            if path_under(path, read_only) or path_under(path, resolved_read_only):
                raise WorkspaceTooBroad(f"path {path!r} is a protected read-only path")


def _check_absolute(path: str) -> None:
    normalized = os.path.normpath(path) if path else ""
    # Keep portable POSIX roots (for example /usr/lib) in policies built on
    # Windows. Go's filepath APIs treat rooted slash paths as absolute too;
    # Windows PathGuard simply cannot match them to a drive-letter workspace.
    windows_root = os.name == "nt" and normalized.replace("\\", "/") == path
    if not path or (not os.path.isabs(path) and not windows_root) or (normalized != path and not windows_root):
        raise RelativePolicyPath(f"policy path must be absolute and normalized: {path!r}")


def _comparison_path(path: str) -> str:
    normalized = os.path.normpath(path)
    return normalized.casefold() if os.name == "nt" or sys.platform == "darwin" else normalized


def _is_filesystem_root(path: str) -> bool:
    return os.path.dirname(path) == path


def _is_well_known_wide_root(path: str) -> bool:
    wide = (
        "/Users", "/Volumes", "/private", "/tmp", "/var", "/etc", "/System", "/Library",
        "/opt", "/home", "/private/var", "/private/tmp", "/private/etc", "/var/folders",
        "/System/Volumes", "/System/Volumes/Data",
    )
    if os.name == "nt":
        root = os.path.splitdrive(path)[0] + os.sep
        wide = tuple(wide) + tuple(os.path.join(root, part) for part in (
            "Users", "Windows", "Program Files", "Program Files (x86)", "ProgramData",
        ))
    return any(os.path.isabs(candidate) and same_path(path, os.path.normpath(candidate)) for candidate in wide)


def _has_git_component(path: str) -> bool:
    return any(part.casefold() == ".git" for part in Path(path).parts)
