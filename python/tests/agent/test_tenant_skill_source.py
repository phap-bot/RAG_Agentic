from __future__ import annotations

import io
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from rag_agentic.agent.skill_loader import SkillNotFoundError
from rag_agentic.agent.skill_manager import SkillManager, SkillManagerConfig
from rag_agentic.agent.tenant_skill_source import (
    TenantSkillRow,
    TenantSkillSource,
    safe_skill_relative_path,
    skill_bundle_file_index,
)


def _bundle(files: dict[str, bytes | str], *, root: str = "") -> bytes:
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(root + name, content)
    return output.getvalue()


def _row(name="pdf", **changes):
    values = {
        "name": name,
        "description": "PDF tools",
        "instructions": "Extract text from PDFs.",
        "bundle_sha256": "sha-pdf",
    }
    values.update(changes)
    return TenantSkillRow(**values)


def test_discovery_keeps_only_usable_rows_and_preserves_first_name(tmp_path) -> None:
    source = TenantSkillSource(
        [
            _row("pdf"),
            _row("pdf", description="duplicate"),
            _row("disabled", enabled=False),
            _row("pending", status="installing"),
            _row("../escape"),
            None,
        ],
        root="/tmp/image-skills",
    )
    assert source.discover_skills()[0].name == "pdf"
    assert source.discover_skills()[0].description == "PDF tools"
    assert source.get_skill_base_path("pdf") == "/tmp/image-skills/pdf"
    with pytest.raises(SkillNotFoundError):
        source.load_skill_instructions("disabled")


def test_instructions_resources_listing_and_remote_script_path() -> None:
    archive = _bundle(
        {
            "SKILL.md": "metadata from archive is not used",
            "README.md": "Reference",
            "scripts/run.py": "print('ok')",
        }
    )
    source = TenantSkillSource([_row()], lambda row: archive)
    skill = source.load_skill_instructions("pdf")
    assert skill.instructions == "Extract text from PDFs."
    assert skill.loaded
    assert skill.file_path == "/opt/weknora/tenant/skills/pdf/SKILL.md"
    assert source.list_skill_files("pdf") == ["README.md", "SKILL.md", "scripts/run.py"]
    resource = source.load_skill_file("pdf", "scripts/run.py")
    assert resource.path.endswith("/pdf/scripts/run.py")
    assert resource.content == "print('ok')"
    assert resource.is_script
    assert source.remote_script_path("pdf", "scripts/run.py") == resource.path


def test_builtin_has_metadata_without_a_bundle() -> None:
    source = TenantSkillSource([_row(builtin=True)])
    assert source.list_skill_files("pdf") == ["SKILL.md"]
    with pytest.raises(FileNotFoundError):
        source.load_skill_file("pdf", "README.md")


@pytest.mark.parametrize(
    "path", ["", "   ", ".", "..", "../outside", "../../pdf/SKILL.md", "/etc/passwd"]
)
def test_relative_paths_cannot_escape_skill(path) -> None:
    with pytest.raises(ValueError, match="invalid skill file path"):
        safe_skill_relative_path(path)


def test_normalized_internal_parent_components_are_allowed() -> None:
    assert safe_skill_relative_path("scripts/../README.md") == "README.md"


def test_single_root_github_zipball_is_flattened() -> None:
    archive = _bundle(
        {"SKILL.md": "instructions", "scripts/run.py": "pass"},
        root="repo-main/",
    )
    assert sorted(skill_bundle_file_index(archive)) == ["SKILL.md", "scripts/run.py"]


def test_invalid_zip_missing_skill_and_multiple_skill_roots_are_rejected() -> None:
    with pytest.raises(ValueError, match="not a readable zip"):
        skill_bundle_file_index(b"not a zip")
    with pytest.raises(ValueError, match="SKILL.md is missing"):
        skill_bundle_file_index(_bundle({"README.md": "no skill entry"}))
    with pytest.raises(ValueError, match="more than one skill"):
        skill_bundle_file_index(
            _bundle({"one/SKILL.md": "one", "two/SKILL.md": "two"})
        )


def test_zip_paths_that_escape_and_symlinks_are_rejected_or_ignored() -> None:
    escape = io.BytesIO()
    with ZipFile(escape, "w") as archive:
        archive.writestr("../outside.txt", "secret")
    with pytest.raises(ValueError, match="escapes the archive root"):
        skill_bundle_file_index(escape.getvalue())

    link_bundle = io.BytesIO()
    with ZipFile(link_bundle, "w") as archive:
        archive.writestr("SKILL.md", "instructions")
        symlink = ZipInfo("secret")
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(symlink, "../../secret")
    assert "secret" not in skill_bundle_file_index(link_bundle.getvalue())


def test_bundle_is_downloaded_once_and_lru_cache_is_bounded(monkeypatch) -> None:
    first = _row("one", bundle_sha256="first")
    second = _row("two", bundle_sha256="second")
    third = _row("three", bundle_sha256="third")
    downloads: list[str] = []

    def download(row):
        downloads.append(row.name)
        return _bundle({"SKILL.md": row.name})

    monkeypatch.setattr("rag_agentic.agent.tenant_skill_source.CACHED_BUNDLE_COUNT", 2)
    source = TenantSkillSource([first, second, third], download)
    source.list_skill_files("one")
    source.list_skill_files("one")
    source.list_skill_files("two")
    source.list_skill_files("three")
    assert downloads == ["one", "two", "three"]
    assert [bundle.key for bundle in source._cache] == ["third", "second"]


def test_manager_can_use_tenant_skill_source_as_authoritative_source() -> None:
    source = TenantSkillSource([_row()])
    manager = SkillManager(SkillManagerConfig(enabled=True)).with_tenant_source(source)
    manager.initialize()
    assert [item.name for item in manager.get_all_metadata()] == ["pdf"]
    assert manager.get_skill_info("pdf").instructions == "Extract text from PDFs."
