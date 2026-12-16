from __future__ import annotations

import pytest

from rag_agentic.agent.skills import (
    Skill,
    SkillParseError,
    get_script_language,
    is_on_demand_installer_path,
    is_script,
    parse_skill_file,
    parse_skill_metadata,
    unmarshal_skill_frontmatter,
)


def test_parse_repairs_keys_accidentally_indented_under_scalar_name() -> None:
    skill = parse_skill_file(
        "---\n"
        "name: 命理大师\n"
        "  version: 1.2.6\n"
        "  description: |\n"
        "    全体系命理大师 — 八字四柱。\n"
        "    仅作文化参考。\n"
        "metadata:\n"
        '  displayName: "命理大师"\n'
        "  version: 1.2.0\n"
        "---\n"
        "# Body\n"
    )
    assert skill.frontmatter_repaired
    assert skill.name == "命理大师"
    assert "全体系命理大师" in skill.description
    assert skill.instructions == "# Body"


def test_parse_quotes_unquoted_colon_in_description() -> None:
    skill = parse_skill_file(
        "---\nname: university-applications\n"
        "description: Apply to universities: resume, essays, and interviews\n---\nBody\n"
    )
    assert skill.frontmatter_repaired
    assert skill.name == "university-applications"
    assert skill.description == "Apply to universities: resume, essays, and interviews"


def test_valid_nested_yaml_is_not_rewritten() -> None:
    source = 'compatibility:\n  python: "3.11"\nname: pdf-tools\ndescription: Extract text\n'
    data, repaired = unmarshal_skill_frontmatter(source)
    assert not repaired
    assert data["compatibility"] == {"python": "3.11"}
    assert data["name"] == "pdf-tools"


def test_invalid_yaml_fails_without_partial_object_state() -> None:
    skill = Skill(name="original", description="original")
    with pytest.raises(SkillParseError):
        unmarshal_skill_frontmatter(":\n  - oops")
    assert skill == Skill(name="original", description="original")


def test_repair_does_not_accept_other_broken_yaml() -> None:
    source = (
        "tags:\n  - a\n  - b\nname: alpha\n  version: 9.9.9\n"
        "  description: |\n    hello\nmetadata:\n  openclaw:\n"
        "    install:\n      - kind: node\n      package: iztro\n"
    )
    with pytest.raises(SkillParseError):
        unmarshal_skill_frontmatter(source)


def test_display_name_prefers_slug_or_slugifies_but_keeps_unicode_identity() -> None:
    titled = parse_skill_file(
        "---\nname: Word / DOCX\nslug: word-docx\n"
        "description: Create and edit Word documents.\n---\nBody\n"
    )
    assert titled.name == "word-docx"
    slugified = parse_skill_file(
        "---\nname: Word / DOCX\ndescription: Create and edit Word documents.\n---\nBody\n"
    )
    assert slugified.name == "word-docx"
    unicode_name = parse_skill_file(
        "---\nname: 律师助手\ndescription: 法律文书助手\n---\nBody\n"
    )
    assert unicode_name.name == "律师助手"


@pytest.mark.parametrize(
    "content",
    [
        "# no frontmatter",
        "---\nname: missing-close\ndescription: description\n",
        "---\nname: ///\ndescription: description\n---\nBody",
        "---\nname: claude-tools\ndescription: description\n---\nBody",
        "---\nname: valid-name\ndescription: <script>bad</script>\n---\nBody",
        "---\nname: valid-name\n---\nBody",
    ],
)
def test_invalid_frontmatter_or_metadata_is_rejected(content: str) -> None:
    with pytest.raises(SkillParseError):
        parse_skill_file(content)


def test_metadata_view_and_bom_are_supported() -> None:
    metadata = parse_skill_metadata(
        "\ufeff---\nname: sample\ndescription: test skill\n---\nBody\n"
    )
    assert metadata.name == "sample"
    assert metadata.description == "test skill"
    assert metadata.base_path == ""


def test_script_language_and_deferred_dependency_installer_detection() -> None:
    assert is_script("scripts/run.PY")
    assert get_script_language("scripts/run.PY") == "python"
    assert get_script_language("scripts/run.unknown") == "unknown"
    assert is_on_demand_installer_path("scripts/install_deps.py")
    assert is_on_demand_installer_path("scripts/setup_deps.py")
    assert is_on_demand_installer_path("scripts/bootstrap_deps.py")
    assert not is_on_demand_installer_path("scripts/run.py")
