from __future__ import annotations

import pytest

from rag_agentic.agent.skill_manager import (
    SkillInfo,
    SkillManager,
    SkillManagerConfig,
)
from rag_agentic.agent.skills import Skill, SkillFile, SkillMetadata


def _write_skill(directory, name="allowed"):
    skill_dir = directory / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {name} skill\n---\nInstructions",
        encoding="utf-8",
    )
    (skill_dir / "README.md").write_text("readme", encoding="utf-8")
    return skill_dir


def test_disabled_manager_is_inert_and_denies_skill_load(tmp_path) -> None:
    _write_skill(tmp_path)
    manager = SkillManager(SkillManagerConfig((str(tmp_path),)))
    manager.initialize()
    assert not manager.is_enabled()
    assert manager.get_all_metadata() == []
    with pytest.raises(RuntimeError, match="skills are not enabled"):
        manager.load_skill("allowed")


def test_initialization_filters_metadata_and_enforces_allowlist(tmp_path) -> None:
    _write_skill(tmp_path, "allowed")
    _write_skill(tmp_path, "blocked")
    manager = SkillManager(
        SkillManagerConfig((str(tmp_path),), ("allowed",), enabled=True)
    )
    manager.initialize()
    assert [item.name for item in manager.get_all_metadata()] == ["allowed"]
    assert manager.load_skill("allowed").instructions == "Instructions"
    with pytest.raises(PermissionError, match="skill not allowed: blocked"):
        manager.load_skill("blocked")
    with pytest.raises(PermissionError):
        manager.read_skill_file("blocked", "README.md")


def test_read_list_and_info_use_progressive_disclosure_source(tmp_path) -> None:
    skill_dir = _write_skill(tmp_path)
    manager = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True))
    manager.initialize()
    assert manager.read_skill_file("allowed", "README.md") == "readme"
    assert manager.list_skill_files("allowed") == ["README.md", "SKILL.md"]
    assert manager.get_skill_info("allowed") == SkillInfo(
        name="allowed",
        description="allowed skill",
        base_path=str(skill_dir),
        instructions="Instructions",
        files=["README.md", "SKILL.md"],
    )


def test_tenant_source_takes_precedence_for_discovery_and_reads(tmp_path) -> None:
    host_dir = _write_skill(tmp_path, "same")

    class TenantSource:
        def discover_skills(self):
            return [SkillMetadata("tenant", "from snapshot", "/image/tenant")]

        def load_skill_instructions(self, name):
            assert name == "tenant"
            return Skill(name=name, description="from snapshot", instructions="image")

        def load_skill_file(self, name, relative_path):
            return SkillFile(relative_path, "/image/tenant/" + relative_path, "bundle", False)

        def list_skill_files(self, name):
            return ["SKILL.md"]

        def get_skill_base_path(self, name):
            return "/image/tenant"

    manager = SkillManager(
        SkillManagerConfig((str(tmp_path),), enabled=True)
    ).with_tenant_source(TenantSource())
    manager.initialize()
    assert [item.name for item in manager.get_all_metadata()] == ["tenant"]
    assert manager.load_skill("tenant").instructions == "image"
    assert manager.read_skill_file("tenant", "helper.py") == "bundle"
    assert host_dir.exists()


def test_reload_refreshes_host_metadata_and_enabled_empty_allowlist_means_all(tmp_path) -> None:
    skill_dir = _write_skill(tmp_path)
    manager = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True))
    manager.initialize()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: allowed\ndescription: updated\n---\nnew body", encoding="utf-8"
    )
    manager.reload()
    assert manager.get_all_metadata()[0].description == "updated"
    assert manager.load_skill("allowed").instructions == "new body"


def test_info_listing_failure_is_non_fatal(tmp_path) -> None:
    _write_skill(tmp_path)

    class BrokenListingSource:
        def __init__(self, loader):
            self.loader = loader

        def discover_skills(self):
            return self.loader.discover_skills()

        def load_skill_instructions(self, name):
            return self.loader.load_skill_instructions(name)

        def load_skill_file(self, name, relative_path):
            return self.loader.load_skill_file(name, relative_path)

        def list_skill_files(self, name):
            raise OSError("listing unavailable")

        def get_skill_base_path(self, name):
            return self.loader.get_skill_base_path(name)

    manager = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True))
    manager.with_tenant_source(BrokenListingSource(manager.loader))
    assert manager.get_skill_info("allowed").files == []


def test_sandbox_skill_dir_requires_image_source_capability(tmp_path) -> None:
    _write_skill(tmp_path)
    host = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True))
    host.initialize()
    assert host.sandbox_skill_dir("allowed") == ("", False)

    class ImageSource:
        def discover_skills(self):
            return []

        def load_skill_instructions(self, name):
            return Skill(name=name)

        def load_skill_file(self, name, relative_path):
            return SkillFile(relative_path, relative_path, "", False)

        def list_skill_files(self, name):
            return []

        def remote_script_path(self, name, relative_path):
            return "/image/allowed/" + relative_path

        def get_skill_base_path(self, name):
            return " /image/allowed "

    image = SkillManager(SkillManagerConfig(enabled=True)).with_tenant_source(ImageSource())
    assert image.sandbox_skill_dir("allowed") == ("/image/allowed", True)


def test_cleanup_delegates_when_sandbox_manager_is_present() -> None:
    class SandboxManager:
        def __init__(self):
            self.cleaned = False

        def cleanup(self):
            self.cleaned = True
            return "released"

    sandbox = SandboxManager()
    assert SkillManager(sandbox_manager=sandbox).cleanup() == "released"
    assert sandbox.cleaned

