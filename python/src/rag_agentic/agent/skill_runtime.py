"""Prepare shell runtime paths and stage host-backed Agent Skills.

Port of ``internal/agent/skills/shell_environment.go`` and
``shell_staging.go``. Staging copies resource bytes into a session filesystem;
it never runs installer code on the host. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/agent/skills/shell_staging.go
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import posixpath
from typing import Protocol

from rag_agentic.agent.skills import SKILL_FILE_NAME


SESSION_WORKSPACE_ROOT = "/workspace"
SESSION_INPUT_ROOT = "/workspace/input"
SESSION_OUTPUT_ROOT = "/workspace/output"
SKILLS_IMAGE_ROOT = "/opt/weknora/tenant/skills"

ARTIFACT_OUTPUT_ENV_VAR = "WEKNORA_SKILL_OUTPUT_DIR"
SESSION_INPUT_ENV_VAR = "WEKNORA_SESSION_INPUT_DIR"
ARTIFACT_HISTORY_ENV_VAR = "WEKNORA_SKILL_HISTORY_ROOT"
SKILL_DIR_ENV_VAR = "WEKNORA_SKILL_DIR"
NODE_PATH_ENV_VAR = "NODE_PATH"

MAX_STAGED_SKILL_FILES = 1000
MAX_STAGED_SKILL_BYTES = 32 * 1024 * 1024
_SKIP_STAGED_PARTS = {".venv", "node_modules", ".git", "__pycache__"}


def injected_sandbox_env_vars() -> list[str]:
    """Names reserved for skill runtime setup and excluded from stored envs."""
    return [
        ARTIFACT_OUTPUT_ENV_VAR,
        SESSION_INPUT_ENV_VAR,
        ARTIFACT_HISTORY_ENV_VAR,
        SKILL_DIR_ENV_VAR,
        "PYTHONPATH",
        NODE_PATH_ENV_VAR,
    ]


@dataclass(frozen=True)
class SessionWorkspaceFile:
    path: str
    content: bytes


@dataclass(frozen=True)
class SessionFileStat:
    type: str
    size: int = 0


@dataclass(frozen=True)
class SkillRuntimeLayout:
    root: str = SESSION_WORKSPACE_ROOT
    kind: str = "remote"
    output_dir: str = SESSION_OUTPUT_ROOT
    input_dir: str = SESSION_INPUT_ROOT

    def is_host(self) -> bool:
        return self.kind == "host"

    def is_shared_remote(self) -> bool:
        return self.kind == "shared_remote"


class SessionFileStore(Protocol):
    """Session filesystem capability required for host-skill staging."""

    def write_session_workspace_files(
        self, session_id: str, files: list[SessionWorkspaceFile]
    ) -> None: ...

    def stat_session_file(self, session_id: str, path: str) -> SessionFileStat | None: ...

    def read_session_file(self, session_id: str, path: str) -> bytes: ...


def prepare_shell_environment(
    manager,
    session_id: str,
    skill_name: str,
    command: str,
    env: dict[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    if not manager.enabled or not manager._is_skill_allowed(skill_name):
        raise PermissionError(f"skill {skill_name!r} is not available to this agent")

    directory, is_image_skill = manager.sandbox_skill_dir(skill_name)
    if not is_image_skill:
        directory = _stage_shell_skill(manager, session_id, skill_name)
    elif not _validated_skill_dir(manager.installed_skills_root(), directory):
        raise ValueError(f"invalid installed directory for skill {skill_name!r}")

    runtime_env = dict(env or {})
    _append_skill_node_path(runtime_env, directory)
    runtime_env[SKILL_DIR_ENV_VAR] = directory

    output_dir, input_dir = artifact_output_dir(), SESSION_INPUT_ROOT
    layout = _session_layout(manager, session_id)
    if layout is not None:
        if layout.is_host() and layout.root:
            output_dir, input_dir = layout.root, ""
        elif layout.is_shared_remote():
            output_dir, input_dir = layout.output_dir, layout.input_dir
    runtime_env[ARTIFACT_OUTPUT_ENV_VAR] = output_dir
    runtime_env[ARTIFACT_HISTORY_ENV_VAR] = output_dir
    if input_dir:
        runtime_env[SESSION_INPUT_ENV_VAR] = input_dir

    prefix = skill_command_path(directory)
    wrapped = (
        f"export PATH={shell_quote(prefix)}:\"$PATH\"; "
        "exec /bin/bash --noprofile --norc -c "
        f"{shell_quote(command)}"
    )
    return wrapped, runtime_env


def artifact_output_dir(environ: dict[str, str] | None = None) -> str:
    environ = environ if environ is not None else os.environ
    override = environ.get(ARTIFACT_OUTPUT_ENV_VAR, "").strip()
    if override:
        validated = validated_session_output_dir(override)
        if validated:
            return validated
    return SESSION_OUTPUT_ROOT


def validated_session_output_dir(directory: str) -> str:
    clean = posixpath.normpath(directory.strip())
    if not clean.startswith(SESSION_WORKSPACE_ROOT + "/"):
        return ""
    return clean


def skill_command_path(directory: str) -> str:
    return ":".join(
        (
            posixpath.join(directory, ".venv", "bin"),
            posixpath.join(directory, "node_modules", ".bin"),
            posixpath.join(directory, ".weknora", "bin"),
        )
    )


def shell_quote(value: str) -> str:
    if value and all(char.isascii() and (char.isalnum() or char in "-_/.,:=+") for char in value):
        return value
    return "'" + value.replace("'", "'\\''") + "'"


def _append_skill_node_path(env: dict[str, str], directory: str) -> None:
    node_modules = posixpath.join(directory, "node_modules")
    current = env.get(NODE_PATH_ENV_VAR, "").strip()
    env[NODE_PATH_ENV_VAR] = f"{current}:{node_modules}" if current else node_modules


def _session_layout(manager, session_id: str) -> SkillRuntimeLayout | None:
    provider = getattr(manager.sandbox_manager, "session_workspace_layout", None)
    if not callable(provider):
        return None
    try:
        layout = provider(session_id)
    except Exception:
        return None
    if isinstance(layout, SkillRuntimeLayout):
        return layout
    # Allow Python sandbox adapters to expose an equivalent dataclass/protocol.
    root = str(getattr(layout, "root", "") or "")
    kind = str(getattr(layout, "kind", "remote") or "remote")
    output_dir = str(getattr(layout, "output_dir", "") or "")
    input_dir = str(getattr(layout, "input_dir", "") or "")
    if not root:
        return None
    return SkillRuntimeLayout(
        root=root,
        kind=kind,
        output_dir=output_dir or posixpath.join(root, "output"),
        input_dir=input_dir or posixpath.join(root, "input"),
    )


def _stage_shell_skill(manager, session_id: str, name: str) -> str:
    if not session_id:
        raise ValueError(f"a session is required to prepare skill {name!r}")
    if not _valid_skill_name(name):
        raise ValueError(f"invalid skill name: {name!r}")
    if not any(meta.name == name for meta in manager.get_all_metadata()):
        raise LookupError(f"skill {name!r} is not available to this agent")

    store = _session_file_store(manager.sandbox_manager)
    if store is None:
        raise RuntimeError(f"preparing host skill {name!r} requires a session filesystem")

    key = session_id + "\x00" + name
    with manager._stage_lock:
        cached_dir = manager._staged_skills.get(key, "")
        if cached_dir:
            intact = _staged_skill_still_intact(manager, store, session_id, name, cached_dir)
            if intact:
                return cached_dir
            manager._staged_skills.pop(key, None)

        source = manager._resolve_source()
        files = sorted(source.list_skill_files(name))
        if len(files) > MAX_STAGED_SKILL_FILES:
            raise ValueError(
                f"skill {name!r} exceeds the {MAX_STAGED_SKILL_FILES}-file staging limit; "
                "install it into the sandbox image"
            )

        resources: list[SessionWorkspaceFile] = []
        total_bytes = 0
        digest = hashlib.sha256()
        for listed_path in files:
            relative_path = listed_path.replace("\\", "/")
            _validate_staged_relative_path(relative_path)
            if _skip_staged_skill_path(relative_path):
                continue
            resource = source.load_skill_file(name, relative_path)
            content = resource.content.encode("utf-8", errors="surrogateescape")
            total_bytes += len(content)
            if total_bytes > MAX_STAGED_SKILL_BYTES:
                raise ValueError(
                    f"skill {name!r} exceeds the {MAX_STAGED_SKILL_BYTES}-byte staging limit; "
                    "install it into the sandbox image"
                )
            path_bytes = relative_path.encode("utf-8")
            digest.update(f"{len(path_bytes)}:{relative_path}:{len(content)}:".encode("utf-8"))
            digest.update(content)
            resources.append(SessionWorkspaceFile(relative_path, content))

        if not resources:
            raise ValueError(f"skill {name!r} has no resources to stage")
        layout = _session_layout(manager, session_id)
        root = SESSION_WORKSPACE_ROOT
        if layout is not None and layout.is_shared_remote():
            root = layout.root
        directory = posixpath.join(
            root,
            ".skills",
            name,
            digest.hexdigest()[:24],
        )
        payload = [
            SessionWorkspaceFile(posixpath.join(directory, item.path), item.content)
            for item in resources
        ]
        try:
            store.write_session_workspace_files(session_id, payload)
        except Exception as exc:
            raise RuntimeError(f"prepare skill {name!r}: {exc}; command was not started") from exc
        manager._staged_skills[key] = directory
        return directory


def _staged_skill_still_intact(manager, store, session_id: str, name: str, directory: str) -> bool:
    manifest = posixpath.join(directory, SKILL_FILE_NAME)
    manifest_stat = _stat_session_file(store, session_id, manifest)
    if manifest_stat is None:
        return False
    if _entry_type(manifest_stat) != "file":
        raise RuntimeError("staged skill manifest is not a regular file; existing data was preserved")

    source = manager._resolve_source()
    try:
        expected = source.load_skill_file(name, SKILL_FILE_NAME).content.encode(
            "utf-8", errors="surrogateescape"
        )
    except Exception:
        return False
    try:
        actual = store.read_session_file(session_id, manifest)
    except FileNotFoundError:
        return False
    except Exception as exc:
        raise RuntimeError(f"inspect staged skill {name!r}: {exc}; command was not started") from exc
    if actual != expected:
        return False

    try:
        files = source.list_skill_files(name)
    except Exception:
        return False
    for item in files:
        relative_path = item.replace("\\", "/")
        if _skip_staged_skill_path(relative_path):
            continue
        entry = _stat_session_file(store, session_id, posixpath.join(directory, relative_path))
        if entry is None or _entry_type(entry) != "file":
            return False
    return True


def _stat_session_file(store, session_id: str, path: str):
    try:
        return store.stat_session_file(session_id, path)
    except FileNotFoundError:
        return None
    except Exception as exc:
        raise RuntimeError(f"inspect staged skill: {exc}; command was not started") from exc


def _entry_type(entry) -> str:
    if isinstance(entry, dict):
        return str(entry.get("type", ""))
    return str(getattr(entry, "type", ""))


def _session_file_store(manager):
    if manager is None:
        return None
    store = getattr(manager, "session_file_store", None)
    return store() if callable(store) else store


def _valid_skill_name(name: str) -> bool:
    trimmed = name.strip()
    return bool(trimmed) and trimmed not in {".", ".."} and not any(
        char in trimmed for char in ("/", "\\", "\x00")
    )


def _validated_skill_dir(root: str, directory: str) -> bool:
    clean_root = posixpath.normpath(root.strip())
    clean_directory = posixpath.normpath(directory.strip())
    if not posixpath.isabs(clean_root) or clean_root == "/":
        return False
    base = posixpath.basename(clean_directory)
    return _valid_skill_name(base) and posixpath.join(clean_root, base) == clean_directory


def _validate_staged_relative_path(relative_path: str) -> None:
    clean = posixpath.normpath(relative_path)
    if (
        not relative_path
        or posixpath.isabs(relative_path)
        or clean != relative_path
        or clean == ".."
        or clean.startswith("../")
    ):
        raise ValueError(f"invalid skill resource path {relative_path!r}")


def _skip_staged_skill_path(relative_path: str) -> bool:
    return any(part in _SKIP_STAGED_PARTS for part in relative_path.split("/"))

