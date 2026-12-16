"""Lifecycle and policy checks for progressive-disclosure Agent Skills.

Port of ``internal/agent/skills/manager.go``. Sources remain behind a small
protocol so tenant-backed bundles can be added without coupling the manager to
storage or sandbox implementations. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/agent/skills/manager.go
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Protocol

from rag_agentic.agent.skill_loader import SkillLoader
from rag_agentic.agent.skills import Skill, SkillFile, SkillMetadata


class SkillSource(Protocol):
    """Storage contract used by the manager at all three disclosure levels."""

    def discover_skills(self) -> list[SkillMetadata]: ...

    def load_skill_instructions(self, name: str) -> Skill: ...

    def load_skill_file(self, name: str, relative_path: str) -> SkillFile: ...

    def list_skill_files(self, name: str) -> list[str]: ...

    def get_skill_base_path(self, name: str) -> str: ...


@dataclass(frozen=True)
class SkillManagerConfig:
    skill_dirs: tuple[str, ...] = ()
    allowed_skills: tuple[str, ...] = ()
    enabled: bool = False


@dataclass
class SkillInfo:
    name: str
    description: str
    base_path: str
    instructions: str
    files: list[str] = field(default_factory=list)


class SkillManager:
    """Coordinate skill discovery, access policy, and source selection."""

    def __init__(
        self,
        config: SkillManagerConfig | None = None,
        sandbox_manager: object | None = None,
    ) -> None:
        config = config or SkillManagerConfig()
        self.loader = SkillLoader(config.skill_dirs)
        self.sandbox_manager = sandbox_manager
        self.skill_dirs = list(config.skill_dirs)
        self.allowed_skills = set(config.allowed_skills)
        self.enabled = config.enabled
        self.skills_root = ""
        self.tenant_source: SkillSource | None = None
        self._metadata_cache: list[SkillMetadata] = []
        self._lock = threading.RLock()
        self._stage_lock = threading.Lock()
        self._staged_skills: dict[str, str] = {}

    def is_enabled(self) -> bool:
        return self.enabled

    def with_tenant_source(self, source: SkillSource) -> SkillManager:
        """Attach the image-backed source before calling :meth:`initialize`."""
        self.tenant_source = source
        return self

    def with_skills_root(self, root: str) -> SkillManager:
        self.skills_root = root.strip()
        return self

    def installed_skills_root(self) -> str:
        if self.skills_root:
            return self.skills_root
        from rag_agentic.agent.skill_runtime import SKILLS_IMAGE_ROOT

        return SKILLS_IMAGE_ROOT

    def _resolve_source(self) -> SkillSource:
        return self.tenant_source if self.tenant_source is not None else self.loader

    def _discover_all_skills(self) -> list[SkillMetadata]:
        if self.tenant_source is not None:
            return self.tenant_source.discover_skills()
        return self.loader.reload()

    def initialize(self) -> None:
        if not self.enabled:
            return
        metadata = self._discover_all_skills()
        if self.allowed_skills:
            metadata = self._filter_allowed_skills(metadata)
        with self._lock:
            self._metadata_cache = metadata

    def _filter_allowed_skills(
        self, metadata: list[SkillMetadata]
    ) -> list[SkillMetadata]:
        return [item for item in metadata if item.name in self.allowed_skills]

    def get_all_metadata(self) -> list[SkillMetadata]:
        if not self.enabled:
            return []
        with self._lock:
            return list(self._metadata_cache)

    def load_skill(self, skill_name: str) -> Skill:
        self._require_allowed(skill_name)
        return self._resolve_source().load_skill_instructions(skill_name)

    def read_skill_file(self, skill_name: str, file_path: str) -> str:
        self._require_allowed(skill_name)
        return self._resolve_source().load_skill_file(skill_name, file_path).content

    def list_skill_files(self, skill_name: str) -> list[str]:
        self._require_allowed(skill_name)
        return self._resolve_source().list_skill_files(skill_name)

    def sandbox_skill_dir(self, skill_name: str) -> tuple[str, bool]:
        """Return a path only for sources that explicitly expose image scripts."""
        if not self.enabled or not self._is_skill_allowed(skill_name):
            return "", False
        source = self._resolve_source()
        image_capabilities = (
            "discover_skills",
            "load_skill_instructions",
            "load_skill_file",
            "list_skill_files",
            "get_skill_base_path",
            "remote_script_path",
        )
        if not all(callable(getattr(source, name, None)) for name in image_capabilities):
            return "", False
        try:
            directory = source.get_skill_base_path(skill_name).strip()
        except Exception:
            return "", False
        return directory, bool(directory)

    def get_skill_info(self, skill_name: str) -> SkillInfo:
        self._require_allowed(skill_name)
        source = self._resolve_source()
        skill = source.load_skill_instructions(skill_name)
        try:
            files = source.list_skill_files(skill_name)
        except Exception:
            files = []
        return SkillInfo(
            name=skill.name,
            description=skill.description,
            base_path=skill.base_path,
            instructions=skill.instructions,
            files=files,
        )

    def reload(self) -> None:
        if not self.enabled:
            return
        metadata = self._discover_all_skills()
        if self.allowed_skills:
            metadata = self._filter_allowed_skills(metadata)
        with self._lock:
            self._metadata_cache = metadata

    def cleanup(self) -> object | None:
        cleanup = getattr(self.sandbox_manager, "cleanup", None)
        return cleanup() if callable(cleanup) else None

    def prepare_shell_environment(
        self,
        session_id: str,
        skill_name: str,
        command: str,
        env: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Stage host resources when needed and prepare a skill-aware shell."""
        from rag_agentic.agent.skill_runtime import prepare_shell_environment

        return prepare_shell_environment(self, session_id, skill_name, command, env)

    def _is_skill_allowed(self, skill_name: str) -> bool:
        return not self.allowed_skills or skill_name in self.allowed_skills

    def _require_allowed(self, skill_name: str) -> None:
        if not self.enabled:
            raise RuntimeError("skills are not enabled")
        if not self._is_skill_allowed(skill_name):
            raise PermissionError(f"skill not allowed: {skill_name}")
