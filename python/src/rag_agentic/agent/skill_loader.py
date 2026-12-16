"""Progressive-disclosure loader for installed and local Agent Skills.

Port of ``internal/agent/skills/loader.go``. Resource reads use the Python
sandbox PathGuard so skill bundles cannot use ``..`` or symlink escapes to
read host files. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/agent/skills/loader.go
"""

from __future__ import annotations

import os
from pathlib import PureWindowsPath
import threading

from rag_agentic.agent.skills import (
    SKILL_FILE_NAME,
    Skill,
    SkillFile,
    SkillMetadata,
    is_script,
    parse_skill_file,
)
from rag_agentic.sandbox.path_guard import PathGuard
from rag_agentic.sandbox.policy import Policy


class SkillNotFoundError(LookupError):
    pass


class SkillFileAccessError(PermissionError):
    pass


class SkillLoader:
    """Discover skills and load metadata, instructions, or one resource file."""

    def __init__(self, skill_dirs: list[str] | tuple[str, ...]) -> None:
        self.skill_dirs = list(skill_dirs)
        self.discovered_skills: dict[str, Skill] = {}
        self._lock = threading.RLock()

    def discover_skills(self) -> list[SkillMetadata]:
        metadata: list[SkillMetadata] = []
        for directory in self.skill_dirs:
            try:
                metadata.extend(self._discover_in_directory(directory))
            except OSError:
                # Match Go: an unreadable source does not hide skills in other roots.
                continue
        return metadata

    def _discover_in_directory(self, directory: str) -> list[SkillMetadata]:
        if not os.path.isdir(directory):
            return []
        metadata: list[SkillMetadata] = []
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            raise
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            skill_path = os.path.join(directory, entry.name)
            skill_file = os.path.join(skill_path, SKILL_FILE_NAME)
            try:
                skill = self._load_skill_file(skill_path, skill_file)
            except (OSError, ValueError):
                continue
            with self._lock:
                self.discovered_skills[skill.name] = skill
            metadata.append(skill.to_metadata())
        return metadata

    def load_skill_instructions(self, skill_name: str) -> Skill:
        with self._lock:
            skill = self.discovered_skills.get(skill_name)
            if skill is not None and skill.loaded:
                return skill
        for directory in self.skill_dirs:
            try:
                loaded = self._load_skill_from_directory(directory, skill_name)
            except (OSError, ValueError, SkillNotFoundError):
                continue
            with self._lock:
                self.discovered_skills[skill_name] = loaded
            return loaded
        raise SkillNotFoundError(f"skill not found: {skill_name}")

    def _load_skill_from_directory(self, directory: str, skill_name: str) -> Skill:
        if (
            not skill_name
            or skill_name in {".", ".."}
            or os.path.basename(skill_name) != skill_name
            or PureWindowsPath(skill_name).drive
        ):
            raise SkillNotFoundError(f"invalid skill name: {skill_name}")
        direct_path = os.path.join(directory, skill_name)
        direct_file = os.path.join(direct_path, SKILL_FILE_NAME)
        if os.path.isfile(direct_file):
            return self._load_skill_file(direct_path, direct_file)

        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            raise SkillNotFoundError(f"skill not found in {directory}: {skill_name}") from exc
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            base_path = os.path.join(directory, entry.name)
            file_path = os.path.join(base_path, SKILL_FILE_NAME)
            try:
                skill = self._load_skill_file(base_path, file_path)
            except (OSError, ValueError):
                continue
            if skill.name == skill_name:
                return skill
        raise SkillNotFoundError(f"skill not found in {directory}: {skill_name}")

    def _load_skill_file(self, base_path: str, file_path: str) -> Skill:
        content = self._read_confined(base_path, file_path)
        skill = parse_skill_file(content)
        skill.base_path = base_path
        skill.file_path = file_path
        return skill

    def load_skill_file(self, skill_name: str, relative_path: str) -> SkillFile:
        with self._lock:
            skill = self.discovered_skills.get(skill_name)
        if skill is None:
            try:
                skill = self.load_skill_instructions(skill_name)
            except SkillNotFoundError as exc:
                raise SkillNotFoundError(f"skill not found: {skill_name}") from exc

        clean_path = os.path.normpath(relative_path)
        if (
            clean_path.startswith("..")
            or os.path.isabs(clean_path)
            or PureWindowsPath(relative_path).is_absolute()
            or PureWindowsPath(relative_path).drive
        ):
            raise SkillFileAccessError(f"invalid file path: {relative_path}")

        absolute_skill_path = os.path.abspath(skill.base_path)
        absolute_file_path = os.path.abspath(os.path.join(absolute_skill_path, clean_path))
        try:
            content = self._read_confined(absolute_skill_path, absolute_file_path)
        except OSError as exc:
            raise SkillFileAccessError(f"failed to read file: {relative_path}") from exc
        return SkillFile(
            name=relative_path,
            path=absolute_file_path,
            content=content,
            is_script=is_script(relative_path),
        )

    def list_skill_files(self, skill_name: str) -> list[str]:
        with self._lock:
            skill = self.discovered_skills.get(skill_name)
        if skill is None:
            skill = self.load_skill_instructions(skill_name)
        files: list[str] = []
        for current, directories, names in os.walk(skill.base_path, followlinks=False):
            directories[:] = sorted(
                name for name in directories if not os.path.islink(os.path.join(current, name))
            )
            for name in sorted(names):
                path = os.path.join(current, name)
                files.append(os.path.relpath(path, skill.base_path))
        return sorted(files)

    def get_skill_by_name(self, name: str) -> tuple[Skill | None, bool]:
        with self._lock:
            skill = self.discovered_skills.get(name)
            return skill, skill is not None

    def get_skill_base_path(self, skill_name: str) -> str:
        with self._lock:
            skill = self.discovered_skills.get(skill_name)
        if skill is None:
            skill = self.load_skill_instructions(skill_name)
        return os.path.abspath(skill.base_path)

    def reload(self) -> list[SkillMetadata]:
        with self._lock:
            self.discovered_skills = {}
        return self.discover_skills()

    @staticmethod
    def _read_confined(base_path: str, file_path: str) -> str:
        root = os.path.realpath(base_path, strict=True)
        relative = os.path.relpath(os.path.abspath(file_path), os.path.abspath(base_path))
        # Keep the allowed root and requested target on the same lexical path
        # before opening; PathGuard then rejects symlink traversal at I/O time.
        if relative == ".." or relative.startswith(".." + os.sep):
            raise SkillFileAccessError(f"file path outside skill directory: {file_path}")
        policy = Policy(readable_roots=[root], cwd=root)
        content = PathGuard(policy).read_file(os.path.join(root, relative))
        # Go converts resource bytes directly to string. ``surrogateescape``
        # preserves non-UTF-8 payloads so host skill staging can round-trip
        # binary resources instead of corrupting or rejecting them.
        return content.decode("utf-8", errors="surrogateescape")
