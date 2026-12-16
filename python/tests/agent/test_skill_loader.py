from __future__ import annotations

import os

import pytest

from rag_agentic.agent.skill_loader import (
    SkillFileAccessError,
    SkillLoader,
    SkillNotFoundError,
)


def _write_skill(directory, name="demo"):
    skill_dir = directory / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: A demo capability\n---\n"
        "Use the attached helper.\n",
        encoding="utf-8",
    )
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "run.py").write_text("print('ok')\n", encoding="utf-8")
    (skill_dir / "README.md").write_text("Resource details\n", encoding="utf-8")
    return skill_dir


def test_discovery_caches_metadata_and_loads_instructions(tmp_path) -> None:
    skills = tmp_path / "skills"
    skill_dir = _write_skill(skills)
    loader = SkillLoader([str(skills), str(tmp_path / "missing")])
    discovered = loader.discover_skills()
    assert [(item.name, item.description) for item in discovered] == [
        ("demo", "A demo capability")
    ]
    cached, found = loader.get_skill_by_name("demo")
    assert found and cached is not None
    assert cached.base_path == str(skill_dir)
    assert cached.instructions == "Use the attached helper."
    assert loader.load_skill_instructions("demo") is cached
    assert loader.get_skill_base_path("demo") == os.path.abspath(skill_dir)


def test_load_resource_and_list_skill_files(tmp_path) -> None:
    skills = tmp_path / "skills"
    skill_dir = _write_skill(skills)
    loader = SkillLoader([str(skills)])
    loader.discover_skills()
    resource = loader.load_skill_file("demo", "scripts/run.py")
    assert resource.name == "scripts/run.py"
    assert resource.path == os.path.abspath(skill_dir / "scripts" / "run.py")
    assert resource.content == (skill_dir / "scripts" / "run.py").read_bytes().decode("utf-8")
    assert resource.is_script
    assert loader.list_skill_files("demo") == [
        "README.md", "SKILL.md", os.path.join("scripts", "run.py")
    ]


def test_binary_resources_round_trip_without_utf8_corruption(tmp_path) -> None:
    skills = tmp_path / "skills"
    skill_dir = _write_skill(skills)
    original = b"\x00\xff\x80payload"
    (skill_dir / "asset.bin").write_bytes(original)
    loader = SkillLoader([str(skills)])
    loader.discover_skills()
    resource = loader.load_skill_file("demo", "asset.bin")
    assert resource.content.encode("utf-8", errors="surrogateescape") == original


@pytest.mark.parametrize("path", ["../outside.txt", "../../skills/demo/SKILL.md", "/etc/passwd", "C:\\Windows\\win.ini"])
def test_resource_path_traversal_and_absolute_paths_are_rejected(tmp_path, path) -> None:
    skills = tmp_path / "skills"
    _write_skill(skills)
    loader = SkillLoader([str(skills)])
    loader.discover_skills()
    with pytest.raises(SkillFileAccessError):
        loader.load_skill_file("demo", path)


def test_symlinked_resource_cannot_escape_skill_root(tmp_path) -> None:
    skills = tmp_path / "skills"
    skill_dir = _write_skill(skills)
    secret = tmp_path / "host-secret.txt"
    secret.write_text("do not expose", encoding="utf-8")
    link = skill_dir / "secret.txt"
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    loader = SkillLoader([str(skills)])
    loader.discover_skills()
    with pytest.raises(SkillFileAccessError):
        loader.load_skill_file("demo", "secret.txt")


def test_reload_replaces_cache_and_invalid_skill_is_skipped(tmp_path) -> None:
    skills = tmp_path / "skills"
    skill_dir = _write_skill(skills)
    broken = skills / "broken"
    broken.mkdir()
    (broken / "SKILL.md").write_text("not frontmatter", encoding="utf-8")
    loader = SkillLoader([str(skills)])
    assert [meta.name for meta in loader.discover_skills()] == ["demo"]
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Updated capability\n---\nNew instructions",
        encoding="utf-8",
    )
    assert loader.reload()[0].description == "Updated capability"
    assert loader.load_skill_instructions("demo").instructions == "New instructions"
    with pytest.raises(SkillNotFoundError):
        loader.load_skill_instructions("missing")


def test_discovery_ignores_symlink_directories(tmp_path) -> None:
    skills = tmp_path / "skills"
    skills.mkdir()
    external = tmp_path / "external"
    external_skill = _write_skill(external)
    link = skills / "outside"
    try:
        link.symlink_to(external_skill, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    assert SkillLoader([str(skills)]).discover_skills() == []
