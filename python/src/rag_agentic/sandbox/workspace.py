"""Resolve each session to a project or isolated workspace directory.

Port of ``internal/localsandbox/core/workspace.go``. Adapted from Tencent/
WeKnora (MIT): https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/workspace.go
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import stat
from typing import Protocol

from rag_agentic.sandbox.policy_builder import Workspace


class WorkspaceError(ValueError):
    """Workspace selection or allocation failed closed."""


class ProjectLookup(Protocol):
    def project_dir_for_session(self, session_id: str) -> tuple[str, bool]:
        """Return (project path, still approved); raise on lookup/revocation errors."""


@dataclass(frozen=True)
class DirLayout:
    session_root: str


class WorkspaceResolver:
    def __init__(self, layout: DirLayout, projects: ProjectLookup | None = None) -> None:
        self.layout = layout
        self.projects = projects

    def resolve(self, session_id: str) -> Workspace:
        session_id = session_id.strip()
        if not session_id:
            raise WorkspaceError("localsandbox: session id is required")

        if self.projects is not None:
            project_dir, approved = self.projects.project_dir_for_session(session_id)
            if approved and project_dir:
                try:
                    root = os.path.realpath(os.path.normpath(project_dir), strict=True)
                except OSError as exc:
                    raise WorkspaceError(f"localsandbox: resolve project directory: {exc}") from exc
                return Workspace(root=root, kind="project", protect_git=True)

        segment = sanitize_segment(session_id)
        existing = self._existing_session_dir(segment)
        if existing:
            return Workspace(root=existing, kind="session", protect_git=False)

        root = os.path.join(self.layout.session_root, "session-" + segment)
        try:
            os.makedirs(root, mode=0o700, exist_ok=True)
            info = os.lstat(root)
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
                raise WorkspaceError(f"localsandbox: session workspace {root!r} is not a real directory")
            os.chmod(root, 0o700)
            resolved = os.path.realpath(root, strict=True)
        except WorkspaceError:
            raise
        except OSError as exc:
            raise WorkspaceError(f"localsandbox: create session workspace: {exc}") from exc
        return Workspace(root=resolved, kind="session", protect_git=False)

    def _existing_session_dir(self, segment: str) -> str:
        if not self.layout.session_root or not segment:
            return ""
        path = os.path.join(self.layout.session_root, "session-" + segment)
        try:
            info = os.lstat(path)
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
                return ""
            return os.path.realpath(path, strict=True)
        except OSError:
            return ""


def sanitize_segment(session_id: str) -> str:
    """Make a shell/path-safe visible segment and append a collision-resistant suffix."""
    visible = "".join(
        char if char.isascii() and (char.isalnum() or char in "-_") else "-"
        for char in session_id
    )
    if not visible:
        visible = "session"
    suffix = hashlib.sha256(session_id.encode("utf-8")).digest()[:4].hex()
    return f"{visible}-{suffix}"
