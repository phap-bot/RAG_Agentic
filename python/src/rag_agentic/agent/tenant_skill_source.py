"""Tenant installed-skill source backed by metadata rows and ZIP bundles.

Port of ``internal/agent/skills/tenant_source.go``. Metadata and instructions
come from the served tenant row; individual files are read lazily from the
stored archive with entry and cache limits. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/agent/skills/tenant_source.go
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import io
import posixpath
import stat
import threading
from zipfile import BadZipFile, ZipFile, ZipInfo

from rag_agentic.agent.skills import SKILL_FILE_NAME, Skill, SkillFile, SkillMetadata, is_script
from rag_agentic.agent.skill_loader import SkillNotFoundError
from rag_agentic.agent.skill_manager import SkillSource


SKILLS_IMAGE_ROOT = "/opt/weknora/tenant/skills"
MAX_BUNDLE_ZIP_ENTRIES = 100_000
MAX_BUNDLE_ENTRIES = 20_000
MAX_BUNDLE_ENTRY_BYTES = 32 << 20
MAX_BUNDLE_BYTES = 512 << 20
CACHED_BUNDLE_COUNT = 4
CACHED_BUNDLE_BYTES = 64 << 20
SKILL_STATUS_READY = "ready"


@dataclass
class TenantSkillRow:
    """Small Python projection of the Go ``TenantSkillEntity`` fields read here."""

    name: str
    description: str = ""
    instructions: str = ""
    status: str = SKILL_STATUS_READY
    enabled: bool = True
    builtin: bool = False
    bundle_sha256: str = ""
    bundle_ref: str = ""
    catalog_id: str = ""
    id: str = ""


@dataclass(frozen=True)
class _CachedBundle:
    key: str
    archive: bytes


class TenantSkillSource(SkillSource):
    """Expose the skills installed in one sandbox image snapshot."""

    def __init__(
        self,
        rows: Iterable[TenantSkillRow | None] = (),
        load_bundle: Callable[[TenantSkillRow], bytes] | None = None,
        *,
        root: str = SKILLS_IMAGE_ROOT,
    ) -> None:
        self.root = root
        self.load_bundle = load_bundle
        self.by_name: dict[str, TenantSkillRow] = {}
        self.order: list[str] = []
        for row in rows:
            if not self._usable_row(row):
                continue
            assert row is not None
            if row.name in self.by_name:
                continue
            self.by_name[row.name] = row
            self.order.append(row.name)
        self._cache: list[_CachedBundle] = []
        self._lock = threading.RLock()

    def discover_skills(self) -> list[SkillMetadata]:
        return [
            SkillMetadata(row.name, row.description, self._skill_dir(row.name))
            for name in self.order
            if (row := self.by_name[name])
        ]

    def load_skill_instructions(self, name: str) -> Skill:
        row = self._row(name)
        base_path = self._skill_dir(row.name)
        return Skill(
            name=row.name,
            description=row.description,
            base_path=base_path,
            file_path=posixpath.join(base_path, SKILL_FILE_NAME),
            instructions=row.instructions,
            loaded=True,
        )

    def load_skill_file(self, name: str, relative_path: str) -> SkillFile:
        row = self._row(name)
        if row.builtin:
            raise FileNotFoundError(f"file not found in skill {name}: {relative_path}")
        clean = safe_skill_relative_path(relative_path)
        archive = self._bundle_archive(row)
        index = skill_bundle_file_index(archive)
        entry = index.get(clean)
        if entry is None:
            raise FileNotFoundError(f"file not found in skill {name}: {relative_path}")
        content = _read_limited_entry(archive, entry)
        base_path = self._skill_dir(row.name)
        return SkillFile(
            name=relative_path,
            path=posixpath.join(base_path, clean),
            content=content.decode("utf-8", errors="surrogateescape"),
            is_script=is_script(clean),
        )

    def list_skill_files(self, name: str) -> list[str]:
        row = self._row(name)
        if row.builtin:
            return [SKILL_FILE_NAME]
        return sorted(skill_bundle_file_index(self._bundle_archive(row)))

    def get_skill_base_path(self, name: str) -> str:
        return self._skill_dir(self._row(name).name)

    def remote_script_path(self, name: str, relative_path: str) -> str:
        row = self._row(name)
        clean = safe_skill_relative_path(relative_path)
        return posixpath.join(self._skill_dir(row.name), clean)

    def _row(self, name: str) -> TenantSkillRow:
        row = self.by_name.get(name)
        if row is None:
            raise SkillNotFoundError(f"skill not found: {name}")
        return row

    def _skill_dir(self, name: str) -> str:
        if not is_valid_skill_name(name):
            raise ValueError(f"invalid skill name: {name!r}")
        root = posixpath.normpath(self.root.strip())
        if not posixpath.isabs(root) or root == "/":
            raise ValueError(f"invalid skills root: {self.root!r}")
        return posixpath.join(root, name)

    @staticmethod
    def _usable_row(row: TenantSkillRow | None) -> bool:
        return bool(
            row is not None
            and row.enabled
            and row.status == SKILL_STATUS_READY
            and is_valid_skill_name(row.name)
        )

    def _bundle_archive(self, row: TenantSkillRow) -> bytes:
        if self.load_bundle is None:
            raise RuntimeError("skill bundles are not available in this deployment")
        key = next(
            (
                value.strip()
                for value in (row.bundle_sha256, row.bundle_ref, row.catalog_id, row.id)
                if value.strip()
            ),
            "",
        )
        cached = self._cached(key)
        if cached is not None:
            return cached
        try:
            archive = self.load_bundle(row)
        except Exception as exc:
            raise RuntimeError(f"download bundle of skill {row.name}: {exc}") from exc
        if not archive:
            raise RuntimeError(
                f"skill {row.name} has no stored bundle; its files cannot be read"
            )
        self._store(key, archive)
        return archive

    def _cached(self, key: str) -> bytes | None:
        if not key:
            return None
        with self._lock:
            for index, entry in enumerate(self._cache):
                if entry.key == key:
                    self._cache.insert(0, self._cache.pop(index))
                    return entry.archive
        return None

    def _store(self, key: str, archive: bytes) -> None:
        if not key or not archive or len(archive) > MAX_BUNDLE_BYTES:
            return
        with self._lock:
            self._cache = [entry for entry in self._cache if entry.key != key]
            self._cache.insert(0, _CachedBundle(key, archive))
            while len(self._cache) > 1 and (
                len(self._cache) > CACHED_BUNDLE_COUNT
                or sum(len(entry.archive) for entry in self._cache) > CACHED_BUNDLE_BYTES
            ):
                self._cache.pop()


def is_valid_skill_name(name: str) -> bool:
    name = name.strip()
    return bool(name) and name not in {".", ".."} and not any(
        char in name for char in ("/", "\\", "\x00")
    )


def safe_skill_relative_path(relative_path: str) -> str:
    trimmed = relative_path.strip()
    clean = posixpath.normpath(trimmed)
    if (
        not trimmed
        or posixpath.isabs(trimmed)
        or clean in {".", ".."}
        or clean.startswith("../")
    ):
        raise ValueError(f"invalid skill file path: {relative_path}")
    return clean


def skill_bundle_file_index(archive: bytes) -> dict[str, ZipInfo]:
    """Index files from a ZIP or a single-root GitHub zipball without inflating."""
    try:
        with ZipFile(io.BytesIO(archive)) as bundle:
            entries = bundle.infolist()
            if len(entries) > MAX_BUNDLE_ZIP_ENTRIES:
                raise ValueError(
                    f"archive holds more than {MAX_BUNDLE_ZIP_ENTRIES} entries"
                )
            raw: dict[str, ZipInfo] = {}
            for entry in entries:
                mode = entry.external_attr >> 16
                if entry.is_dir() or stat.S_ISLNK(mode):
                    continue
                name = posixpath.normpath(entry.filename)
                if (
                    name in {".", ".."}
                    or posixpath.isabs(name)
                    or name.startswith("../")
                ):
                    raise ValueError(f"entry {entry.filename!r} escapes the archive root")
                raw[name] = entry
            prefix = _skill_zip_root_prefix(raw)
            if prefix:
                output = {
                    name[len(prefix) + 1 :]: entry
                    for name, entry in raw.items()
                    if name.startswith(prefix + "/")
                }
                if SKILL_FILE_NAME not in output:
                    raise ValueError(f"{SKILL_FILE_NAME} is missing from the archive")
            else:
                output = raw
            if len(output) > MAX_BUNDLE_ENTRIES:
                raise ValueError(f"archive holds more than {MAX_BUNDLE_ENTRIES} files")
            # ZipInfo remains usable after ZipFile closes because it carries its
            # offsets and metadata; opening it later requires a fresh ZipFile.
            return output
    except BadZipFile as exc:
        raise ValueError(f"not a readable zip archive: {exc}") from exc


def _skill_zip_root_prefix(raw: dict[str, ZipInfo]) -> str:
    if SKILL_FILE_NAME in raw:
        return ""
    prefixes = {
        posixpath.dirname(name)
        for name in raw
        if posixpath.basename(name) == SKILL_FILE_NAME
        and posixpath.dirname(name) != "."
        and "/" not in posixpath.dirname(name)
    }
    if len(prefixes) > 1:
        raise ValueError("archive holds more than one skill")
    if not prefixes:
        raise ValueError(f"{SKILL_FILE_NAME} is missing from the archive")
    return next(iter(prefixes))


def _read_limited_entry(archive: bytes, entry: ZipInfo) -> bytes:
    try:
        with ZipFile(io.BytesIO(archive)) as bundle:
            with bundle.open(entry) as stream:
                content = stream.read(MAX_BUNDLE_ENTRY_BYTES + 1)
    except (BadZipFile, OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read {entry.filename!r}: {exc}") from exc
    if len(content) > MAX_BUNDLE_ENTRY_BYTES:
        raise ValueError(f"entry {entry.filename!r} is too large")
    return content
