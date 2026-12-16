"""Parse and validate progressive-disclosure Agent Skills.

Port of ``internal/agent/skills/skill.go`` and ``skill_frontmatter.go``.
Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/agent/skills/skill.go
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import PurePosixPath
import re
import unicodedata
from typing import Any

import yaml


MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
SKILL_FILE_NAME = "SKILL.md"
_XML_TAG_PATTERN = re.compile(r"<[^>]+>")
_UNQUOTED_COLON_SCALAR = re.compile(
    r'''^(\s*(?:name|description)\s*:\s*)([^"'|>{\[\s#].*:.+)$'''
)


class SkillParseError(ValueError):
    pass


@dataclass
class SkillMetadata:
    name: str
    description: str
    base_path: str = ""


@dataclass
class SkillFile:
    name: str
    path: str
    content: str
    is_script: bool


@dataclass
class Skill:
    # Always-loaded Level 1 metadata.
    name: str = ""
    description: str = ""
    slug: str = ""
    base_path: str = ""
    file_path: str = ""
    # Loaded Level 2 instructions; resources are read one-at-a-time at Level 3.
    instructions: str = ""
    loaded: bool = False
    frontmatter_repaired: bool = False

    def validate(self) -> None:
        if not self.name:
            raise SkillParseError("skill name is required")
        if len(self.name) > MAX_NAME_LENGTH:
            raise SkillParseError(
                f"skill name is {len(self.name)} characters; maximum is {MAX_NAME_LENGTH}"
            )
        if not _installable_name(self.name):
            raise SkillParseError("skill name must contain only letters, numbers, hyphens, and underscores")
        for reserved in ("anthropic", "claude"):
            if reserved in self.name:
                raise SkillParseError(f"skill name cannot contain reserved word: {reserved}")
        if _XML_TAG_PATTERN.search(self.name):
            raise SkillParseError("skill name cannot contain XML tags")
        if not self.description:
            raise SkillParseError("skill description is required")
        if len(self.description) > MAX_DESCRIPTION_LENGTH:
            raise SkillParseError(
                f"skill description is {len(self.description)} characters; maximum is {MAX_DESCRIPTION_LENGTH}"
            )
        if _XML_TAG_PATTERN.search(self.description):
            raise SkillParseError("skill description cannot contain XML tags")

    def apply_install_name(self) -> None:
        if _installable_name(self.name):
            self.name = self.name.strip()
            return
        if _installable_name(self.slug):
            self.name = self.slug.strip()
            return
        derived = _slugify(self.name)
        if _installable_name(derived):
            self.name = derived
            return
        raise SkillParseError(
            "skill name must contain only letters, numbers, hyphens, and underscores (or set slug)"
        )

    def to_metadata(self) -> SkillMetadata:
        return SkillMetadata(self.name, self.description, self.base_path)


def parse_skill_file(content: str) -> Skill:
    """Parse SKILL.md frontmatter/body and enforce its install identity."""
    content = content.removeprefix("\ufeff")
    if not content.strip().startswith("---"):
        raise SkillParseError("SKILL.md must start with YAML frontmatter (---)")

    frontmatter_lines: list[str] = []
    body_lines: list[str] = []
    in_frontmatter = False
    frontmatter_ended = False
    for line in content.splitlines():
        if not in_frontmatter and not frontmatter_ended and line.strip() == "---":
            in_frontmatter = True
            continue
        if in_frontmatter and line.strip() == "---":
            in_frontmatter = False
            frontmatter_ended = True
            continue
        if in_frontmatter:
            frontmatter_lines.append(line)
        elif frontmatter_ended:
            body_lines.append(line)
    if not frontmatter_ended:
        raise SkillParseError("SKILL.md frontmatter is not properly closed with ---")

    frontmatter, repaired = unmarshal_skill_frontmatter("\n".join(frontmatter_lines))
    skill = Skill(
        name=_string_field(frontmatter, "name"),
        description=_string_field(frontmatter, "description"),
        slug=_string_field(frontmatter, "slug"),
        instructions="\n".join(body_lines).strip(),
        loaded=True,
        frontmatter_repaired=repaired,
    )
    skill.apply_install_name()
    try:
        skill.validate()
    except SkillParseError as exc:
        raise SkillParseError(f"skill validation failed: {exc}") from exc
    return skill


def parse_skill_metadata(content: str) -> SkillMetadata:
    return parse_skill_file(content).to_metadata()


def unmarshal_skill_frontmatter(frontmatter: str) -> tuple[dict[str, Any], bool]:
    """Decode YAML, retrying only the two conservative third-party repairs."""
    try:
        return _unmarshal_copy(frontmatter), False
    except (yaml.YAMLError, TypeError, ValueError) as first_error:
        for candidate in _frontmatter_repair_candidates(frontmatter):
            if candidate == frontmatter:
                continue
            try:
                return _unmarshal_copy(candidate), True
            except (yaml.YAMLError, TypeError, ValueError):
                pass
        raise SkillParseError(str(first_error)) from first_error


def _unmarshal_copy(source: str) -> dict[str, Any]:
    value = yaml.safe_load(source)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("frontmatter must be a YAML mapping")
    if any(not isinstance(key, str) or not key for key in value):
        raise TypeError("frontmatter mapping keys must be non-empty strings")
    return value


def _frontmatter_repair_candidates(source: str) -> list[str]:
    outdented = _repair_accidental_nested_frontmatter(source)
    quoted = _quote_colon_in_unquoted_scalars(source)
    both = _quote_colon_in_unquoted_scalars(outdented)
    return [outdented, quoted, both]


def _repair_accidental_nested_frontmatter(source: str) -> str:
    lines = source.split("\n")
    output: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        output.append(line)
        index += 1
        if not _is_plain_scalar_mapping(line.strip()):
            continue
        indent = _leading_whitespace(line)
        if index >= len(lines):
            break
        next_line = lines[index]
        while index < len(lines) and not lines[index].strip():
            output.append(lines[index])
            index += 1
            if index < len(lines):
                next_line = lines[index]
        if index >= len(lines):
            break
        next_indent = _leading_whitespace(next_line)
        if next_indent <= indent or not _looks_like_yaml_key(next_line.strip()):
            continue
        extra = next_indent - indent
        while index < len(lines):
            current = lines[index]
            if not current.strip():
                output.append(current)
                index += 1
                continue
            current_indent = _leading_whitespace(current)
            if current_indent < next_indent:
                break
            output.append(_strip_leading_whitespace(current, extra))
            index += 1
    return "\n".join(output)


def _quote_colon_in_unquoted_scalars(source: str) -> str:
    output: list[str] = []
    for line in source.split("\n"):
        match = _UNQUOTED_COLON_SCALAR.match(line)
        if not match:
            output.append(line)
            continue
        value = match.group(2).strip()
        if value.startswith(('"', "'")):
            output.append(line)
            continue
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        output.append(match.group(1) + '"' + escaped + '"')
    return "\n".join(output)


def _is_plain_scalar_mapping(trimmed: str) -> bool:
    if not trimmed or trimmed.startswith("#") or ":" not in trimmed:
        return False
    key, value = trimmed.split(":", 1)
    value = value.strip()
    if not key.strip() or not value or value.startswith("#"):
        return False
    return not (value.startswith(("|", ">", "{", "[")))


def _looks_like_yaml_key(trimmed: str) -> bool:
    if not trimmed or trimmed.startswith(("#", "-")) or ":" not in trimmed:
        return False
    key = trimmed.split(":", 1)[0].strip()
    if not key:
        return False
    if key.startswith(('"', "'")):
        return True
    for index, char in enumerate(key):
        category = unicodedata.category(char)
        if index == 0:
            if not (category.startswith("L") or char == "_"):
                return False
        elif not (category.startswith("L") or category == "Nd" or char in "_-."):
            return False
    return True


def _leading_whitespace(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _strip_leading_whitespace(line: str, count: int) -> str:
    index = 0
    while index < min(count, len(line)) and line[index] in " \t":
        index += 1
    return line[index:]


def _string_field(data: dict[str, Any], name: str) -> str:
    value = data.get(name, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SkillParseError(f"skill frontmatter {name!r} must be a string")
    return value


def _installable_name(name: str) -> bool:
    name = name.strip()
    return bool(name) and all(
        unicodedata.category(char).startswith(("L", "N")) or char in "_-"
        for char in name
    )


def _slugify(name: str) -> str:
    lowered = name.strip().lower()
    slug: list[str] = []
    in_separator = False
    for char in lowered:
        if unicodedata.category(char).startswith(("L", "N")):
            slug.append(char)
            in_separator = False
        else:
            if not in_separator:
                slug.append("-")
            in_separator = True
    return "".join(slug).strip("-_")


def is_on_demand_installer_path(script_path: str) -> bool:
    base = PurePosixPath(script_path.strip().replace("\\", "/")).name.lower()
    return "install_dep" in base or base in {"setup_deps.py", "bootstrap_deps.py"}


_SCRIPT_LANGUAGES = {
    ".py": "python", ".sh": "bash", ".bash": "bash", ".js": "node",
    ".mjs": "node", ".cjs": "node", ".ts": "ts-node", ".rb": "ruby",
    ".pl": "perl", ".php": "php",
}


def is_script(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in _SCRIPT_LANGUAGES


def get_script_language(path: str) -> str:
    return _SCRIPT_LANGUAGES.get(os.path.splitext(path)[1].lower(), "unknown")
