"""Build and safely relax policies for sandboxed workspaces.

Port of ``internal/localsandbox/core/policy_builder.go`` and its grant
hardening helpers. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/policy_builder.go
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import glob
import os
from pathlib import Path
import stat

from rag_agentic.sandbox.denial import Denial
from rag_agentic.sandbox.path_guard import PathGuard
from rag_agentic.sandbox.policy import (
    NetworkMode,
    Policy,
    SandboxPolicyError,
    WritableRoot,
    _has_git_component,
    _is_filesystem_root,
    _is_well_known_wide_root,
    _reject_resolved_grant,
    path_under,
    resolve_existing_prefix,
    same_path,
)


class ApprovalMode(StrEnum):
    ASK = "ask"
    AUTO = "auto"
    FULL = "full"

    @classmethod
    def known(cls, value: str) -> bool:
        return value in {item.value for item in cls}

    @property
    def shipped(self) -> bool:
        return self in {ApprovalMode.ASK, ApprovalMode.AUTO}

    @classmethod
    def parse(cls, raw: str) -> ApprovalMode:
        normalized = raw.strip().lower()
        try:
            return cls(normalized)
        except ValueError:
            return cls.ASK


class Access(StrEnum):
    READ = "read"
    WRITE = "write"


class PolicyBuildError(SandboxPolicyError):
    pass


class FullAccessHasNoPolicy(PolicyBuildError):
    pass


class ApprovalModeNotShipped(PolicyBuildError):
    pass


class InstallOutsideSkillsRoot(PolicyBuildError):
    pass


@dataclass(frozen=True)
class Workspace:
    root: str
    kind: str = "project"
    protect_git: bool = False


@dataclass(frozen=True)
class Grant:
    path: str
    access: Access
    file: bool = False


HOME_READABLE_NAMES = (
    ".asdf", ".bun", ".cargo", ".deno", ".gem", ".gradle", ".npm",
    ".nvm", ".pnpm-store", ".pyenv", ".rbenv", ".rustup", ".sdkman",
    ".volta", ".yarn", ".local/bin",
)
CREDENTIAL_PATHS = (
    ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".npmrc", ".config/gh",
    ".netrc", ".git-credentials", ".config/git/credentials", ".pypirc",
    ".password-store", ".config/gcloud", ".azure", ".terraform.d",
    ".cargo/credentials", ".cargo/credentials.toml", ".gem/credentials",
    ".m2/settings.xml", ".gradle/gradle.properties", "Library/Keychains",
)
PRIVATE_ROOTS = ("/Users", "/Volumes", "/var", "/private/var")
PLATFORM_READ_ROOTS = (
    "/usr/lib", "/usr/share", "/usr/bin", "/bin", "/sbin", "/usr/sbin",
    "/usr/libexec", "/System", "/Library/Apple", "/private/etc",
    "/opt/homebrew", "/usr/local",
)
TOOLCHAIN_BIN_NAMES = (
    ".cargo/bin", ".local/bin", ".deno/bin", ".bun/bin", ".pyenv/shims",
    ".rbenv/shims", ".asdf/shims", ".yarn/bin",
)
SYSTEM_ROOTS = ("/System", "/usr", "/bin", "/sbin", "/etc", "/private/etc", "/Library")
PROGRAM_ROOTS = ("/opt", "/Applications")
HOME_PROGRAM_DIRS = ("bin", "sbin", "go/bin", "Applications")
NON_HOME_PRIVATE_ROOTS = ("/Users", "/Volumes", "/var", "/private/var")


class PolicyBuilder:
    """Derive workspace policies and apply approved path grants."""

    def __init__(self, home_dir: str, app_data_dir: str) -> None:
        self.home_dir = os.path.normpath(home_dir) if home_dir else ""
        self.app_data_dir = os.path.normpath(app_data_dir) if app_data_dir else ""
        self.jobs_root = os.path.join(self.home_dir, ".weknora", "jobs") if self.home_dir else ""
        self.skills_root = ""
        self.session_root = ""

    def with_skills_root(self, root: str) -> PolicyBuilder:
        if root.strip():
            self.skills_root = os.path.normpath(root.strip())
        return self

    def with_session_root(self, root: str) -> PolicyBuilder:
        if root.strip():
            self.session_root = os.path.normpath(root.strip())
        return self

    def build(self, mode: ApprovalMode | str, workspace: Workspace) -> Policy:
        mode = ApprovalMode(mode)
        if mode is ApprovalMode.FULL:
            raise FullAccessHasNoPolicy("localsandbox: full access runs without a sandbox policy")
        self._reject_broad_workspace(workspace.root)
        if mode not in {ApprovalMode.ASK, ApprovalMode.AUTO}:
            raise ApprovalModeNotShipped(f"localsandbox: approval mode is not available: {mode}")

        root = WritableRoot(workspace.root)
        if workspace.protect_git:
            root.read_only_subpaths = [os.path.join(workspace.root, ".git")]
            root.protect_git_dirs = True
        policy = Policy(
            writable_roots=[root],
            readable_roots=self._readable_roots(workspace),
            private_roots=self._private_roots(),
            deny_read=self._deny_read(),
            network=NetworkMode.UNRESTRICTED,
            cwd=workspace.root,
        )
        policy.validate()
        return policy

    def build_install(self, directory: str) -> Policy:
        directory = os.path.normpath(directory.strip())
        if (
            not self.skills_root
            or not os.path.isabs(directory)
            or not path_under(directory, self.skills_root)
            or same_path(directory, self.skills_root)
        ):
            raise InstallOutsideSkillsRoot(
                f"localsandbox: install directory is outside the skills root: {directory!r}"
            )
        self._reject_broad_workspace(directory)
        policy = Policy(
            writable_roots=[WritableRoot(directory)],
            readable_roots=self._readable_roots(Workspace(directory)),
            private_roots=self._private_roots(),
            deny_read=self._deny_read(),
            network=NetworkMode.UNRESTRICTED,
            cwd=directory,
        )
        policy.validate()
        return policy

    @property
    def home(self) -> str:
        return self.home_dir

    def toolchain_bins(self) -> list[str]:
        result: list[str] = []
        for name in TOOLCHAIN_BIN_NAMES:
            candidate = os.path.join(self.home_dir, *name.split("/"))
            if os.path.isdir(candidate):
                result.append(candidate)
        node_versions = glob.glob(os.path.join(self.home_dir, ".nvm", "versions", "node", "*", "bin"))
        result.extend(candidate for candidate in node_versions if os.path.isdir(candidate))
        for candidate in ("/opt/homebrew/bin", "/usr/local/bin"):
            if os.path.isdir(candidate):
                result.append(candidate)
        return result

    def relax(self, base: Policy, grant: Grant) -> Policy:
        if grant.file:
            return self._relax_file(base, grant)
        path = resolve_existing_prefix(grant.path)
        try:
            if not stat.S_ISDIR(os.lstat(path).st_mode):
                path = os.path.dirname(path)
        except FileNotFoundError:
            pass
        self._reject_grant_path(base, path)
        output = base.clone()
        if grant.access is Access.WRITE:
            output.writable_roots.append(
                WritableRoot(
                    path,
                    read_only_subpaths=_git_metadata_paths(path),
                    protect_git_dirs=True,
                    protect_bare_git_dirs=True,
                )
            )
        elif grant.access is Access.READ:
            output.readable_roots.append(path)
        else:
            raise PolicyBuildError(f"localsandbox: unknown grant access {grant.access!r}")
        output.validate()
        return output

    def propose_grant(self, policy: Policy, denial: Denial, cwd: str) -> Grant | None:
        """Suggest a directory grant only for a classified, currently denied path."""
        if not denial.is_denied() or not denial.path:
            return None
        target = denial.path
        if not os.path.isabs(target):
            if not cwd:
                return None
            target = os.path.join(cwd, target)
        target = os.path.normpath(target)
        try:
            PathGuard(policy).check_write(target)
            return None
        except (OSError, ValueError):
            pass
        try:
            resolved = resolve_existing_prefix(target)
        except OSError:
            return None
        directory = _grant_directory(resolved)
        if not directory:
            return None
        try:
            self._reject_grant_path(policy, resolved)
            self._reject_grant_path(policy, directory)
        except SandboxPolicyError:
            return None
        return Grant(directory, Access.WRITE)

    def propose_file_grant(self, policy: Policy, path: str) -> Grant | None:
        """Suggest a single-file grant; parent must exist and target be a file."""
        if not os.path.isabs(path):
            return None
        path = os.path.normpath(path)
        try:
            PathGuard(policy).check_write(path)
            return None
        except (OSError, ValueError):
            pass
        try:
            resolved = resolve_existing_prefix(path)
        except OSError:
            return None
        try:
            info = os.lstat(resolved)
        except FileNotFoundError:
            info = None
        except OSError:
            return None
        if info is not None and not stat.S_ISREG(info.st_mode):
            return None
        if not os.path.isdir(os.path.dirname(resolved)):
            return None
        try:
            self._reject_grant_path(policy, resolved)
        except SandboxPolicyError:
            return None
        return Grant(resolved, Access.WRITE, file=True)

    def _relax_file(self, base: Policy, grant: Grant) -> Policy:
        if grant.access is not Access.WRITE:
            raise PolicyBuildError("localsandbox: a file grant must be write")
        path = resolve_existing_prefix(grant.path)
        if not same_path(path, os.path.normpath(grant.path)):
            raise PolicyBuildError(f"localsandbox: granted file {grant.path!r} now resolves to {path!r}")
        try:
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise PolicyBuildError(f"localsandbox: {path!r} is not a regular file")
        except FileNotFoundError:
            pass
        self._reject_grant_path(base, path)
        output = base.clone()
        output.writable_files.append(path)
        output.validate()
        return output

    def _reject_broad_workspace(self, root: str) -> None:
        root = os.path.normpath(root)
        if not root or not os.path.isabs(root):
            raise PolicyBuildError(f"localsandbox: policy paths must be absolute: {root!r}")
        try:
            root = resolve_existing_prefix(root)
        except OSError:
            pass
        if _is_filesystem_root(root):
            raise PolicyBuildError(f"localsandbox: a filesystem root cannot be a workspace: {root!r}")
        if self.home_dir and self.home_dir != os.path.sep:
            home = self.home_dir
            try:
                home = resolve_existing_prefix(home)
            except OSError:
                pass
            if path_under(home, root):
                raise PolicyBuildError(f"localsandbox: {root!r} covers the home directory")
            if path_under(root, os.path.join(home, "Library")):
                raise PolicyBuildError(f"localsandbox: {root!r} is inside the private Library directory")
        if self.jobs_root and (path_under(self.jobs_root, root) or path_under(root, self.jobs_root)):
            raise PolicyBuildError(f"localsandbox: {root!r} overlaps the background jobs directory")
        if _is_well_known_wide_root(root):
            raise PolicyBuildError(f"localsandbox: workspace is too broad: {root!r}")

    def _private_roots(self) -> list[str]:
        roots: list[str] = []
        if self.home_dir and self.home_dir != os.path.sep:
            roots.append(self.home_dir)
        for path in PRIVATE_ROOTS:
            cleaned = os.path.normpath(path)
            if os.path.isabs(cleaned) and not _is_filesystem_root(cleaned) and not same_path(cleaned, self.home_dir):
                roots.append(cleaned)
        return roots

    def _readable_roots(self, workspace: Workspace) -> list[str]:
        roots = [*PLATFORM_READ_ROOTS, workspace.root]
        roots.extend(os.path.join(self.home_dir, *name.split("/")) for name in HOME_READABLE_NAMES)
        if self.skills_root:
            roots.append(self.skills_root)
        return roots

    def _deny_read(self) -> list[str]:
        denied = [os.path.join(self.home_dir, *name.split("/")) for name in CREDENTIAL_PATHS]
        if self.app_data_dir and self.app_data_dir != os.path.sep:
            denied.append(self.app_data_dir)
        if self.jobs_root and not _is_filesystem_root(self.jobs_root):
            denied.append(self.jobs_root)
        return denied

    def _reject_grant_path(self, policy: Policy, path: str) -> None:
        self._reject_broad_workspace(path)
        _reject_resolved_grant(policy, path)
        if _has_git_component(path) or _has_bare_git_component(path):
            raise PolicyBuildError(f"localsandbox: {path!r} is protected git metadata")
        if self.home_dir and not _is_filesystem_root(self.home_dir):
            homes = [self.home_dir]
            try:
                resolved_home = resolve_existing_prefix(self.home_dir)
                if resolved_home != self.home_dir:
                    homes.append(resolved_home)
            except OSError:
                pass
            parts = Path(path).parts
            for home in homes:
                if not path_under(path, home) or same_path(path, home):
                    continue
                home_parts = Path(home).parts
                if len(home_parts) < len(parts) and parts[len(home_parts)].startswith("."):
                    raise PolicyBuildError(f"localsandbox: {path!r} is a hidden directory in home")
            for program_root in PROGRAM_ROOTS:
                if path_under(path, program_root):
                    raise PolicyBuildError(f"localsandbox: {path!r} holds programs")
            program_dirs: list[str] = list(self.toolchain_bins())
            for home in homes:
                program_dirs.extend(os.path.join(home, *name.split("/")) for name in HOME_PROGRAM_DIRS)
            if any(path_under(path, directory) or path_under(directory, path) for directory in program_dirs):
                raise PolicyBuildError(f"localsandbox: {path!r} overlaps a program directory")
        for owned in self._app_owned_roots():
            resolved = owned
            try:
                resolved = resolve_existing_prefix(owned)
            except OSError:
                pass
            if any(path_under(candidate, root) or path_under(root, candidate) for candidate in (path, resolved) for root in (owned, resolved)):
                raise PolicyBuildError(f"localsandbox: {path!r} belongs to the application")

    def _app_owned_roots(self) -> list[str]:
        roots: list[str] = []
        seen: set[str] = set()
        candidates = [self.skills_root, self.session_root]
        candidates.extend(os.path.dirname(os.path.normpath(item)) for item in (self.skills_root, self.session_root) if item)
        for item in candidates:
            cleaned = os.path.normpath(item.strip()) if item else ""
            if not cleaned or cleaned == "." or not os.path.isabs(cleaned) or _is_filesystem_root(cleaned):
                continue
            if same_path(cleaned, self.home_dir) or cleaned in seen:
                continue
            roots.append(cleaned)
            seen.add(cleaned)
        return roots


def _git_metadata_paths(root: str) -> list[str]:
    git_path = os.path.join(root, ".git")
    paths = [git_path]
    try:
        if not stat.S_ISREG(os.lstat(git_path).st_mode):
            return paths
        first_line = Path(git_path).read_text(encoding="utf-8").split("\n", 1)[0].strip()
    except (OSError, UnicodeError):
        return paths
    if not first_line.startswith("gitdir:"):
        return paths
    git_dir = first_line.removeprefix("gitdir:").strip()
    if not os.path.isabs(git_dir):
        git_dir = os.path.join(root, git_dir)
    try:
        resolved = resolve_existing_prefix(git_dir)
    except OSError:
        return paths
    if path_under(resolved, root) and not same_path(resolved, root):
        paths.append(resolved)
    return paths


def _grant_directory(path: str) -> str:
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode):
            path = os.path.realpath(path)
            info = os.lstat(path)
        if stat.S_ISDIR(info.st_mode):
            return path
    except OSError:
        pass
    parent = os.path.dirname(path)
    if not parent or parent == path:
        return ""
    try:
        info = os.lstat(parent)
        if stat.S_ISLNK(info.st_mode):
            parent = os.path.realpath(parent)
            info = os.lstat(parent)
        return parent if stat.S_ISDIR(info.st_mode) else ""
    except OSError:
        return ""


def _has_bare_git_component(path: str) -> bool:
    return any(part.lower().endswith(".git") for part in Path(path).parts)
