from __future__ import annotations

from dataclasses import dataclass

import pytest

from rag_agentic.agent.skill_manager import SkillManager, SkillManagerConfig
from rag_agentic.agent.skill_runtime import (
    ARTIFACT_HISTORY_ENV_VAR,
    ARTIFACT_OUTPUT_ENV_VAR,
    NODE_PATH_ENV_VAR,
    SESSION_INPUT_ENV_VAR,
    SKILL_DIR_ENV_VAR,
    SessionFileStat,
    SessionWorkspaceFile,
    SkillRuntimeLayout,
    artifact_output_dir,
    injected_sandbox_env_vars,
    validated_session_output_dir,
)
from rag_agentic.agent.skills import Skill, SkillFile, SkillMetadata
from rag_agentic.agent.tenant_skill_source import TenantSkillRow, TenantSkillSource


def _write_host_skill(directory, name="host-skill"):
    skill_dir = directory / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: host skill\n---\nInstructions",
        encoding="utf-8",
    )
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "run.py").write_text("print('ready')\n", encoding="utf-8")
    (skill_dir / "asset.bin").write_bytes(b"\x00\xff\x80")
    (skill_dir / ".venv").mkdir()
    (skill_dir / ".venv" / "ignored").write_text("skip", encoding="utf-8")
    return skill_dir


class MemorySessionStore:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.batch_count = 0

    def write_session_workspace_files(self, session_id, files: list[SessionWorkspaceFile]):
        self.batch_count += 1
        for file in files:
            self.files[f"{session_id}:{file.path}"] = file.content

    def stat_session_file(self, session_id, path):
        content = self.files.get(f"{session_id}:{path}")
        return SessionFileStat("file", len(content)) if content is not None else None

    def read_session_file(self, session_id, path):
        key = f"{session_id}:{path}"
        if key not in self.files:
            raise FileNotFoundError(path)
        return self.files[key]


class HostSandbox:
    def __init__(self, store, layout=None):
        self.store = store
        self.layout = layout

    def session_file_store(self):
        return self.store

    def session_workspace_layout(self, session_id):
        if self.layout is None:
            raise LookupError("layout not available")
        return self.layout


@dataclass
class _ImageLayout:
    root: str
    kind: str
    output_dir: str
    input_dir: str


def test_installed_skill_environment_preserves_caller_env_and_wraps_command() -> None:
    source = TenantSkillSource([TenantSkillRow(name="pdf")])
    manager = SkillManager(SkillManagerConfig(allowed_skills=("pdf",), enabled=True))
    manager.with_tenant_source(source).with_skills_root("/opt/weknora/tenant/skills").initialize()
    caller_env = {
        "TOKEN": "keep",
        "PYTHONPATH": "/workspace/custom",
        NODE_PATH_ENV_VAR: "/custom/node_modules",
    }
    command = "python3 -c 'print(\"a; b\")'"
    wrapped, runtime_env = manager.prepare_shell_environment("s1", "pdf", command, caller_env)
    assert "if" not in wrapped
    assert "/pdf/.venv/bin" in wrapped
    assert "/pdf/node_modules/.bin" in wrapped
    assert "--noprofile --norc" in wrapped
    assert "'\\''" in wrapped
    assert runtime_env["TOKEN"] == "keep"
    assert runtime_env["PYTHONPATH"] == "/workspace/custom"
    assert runtime_env[NODE_PATH_ENV_VAR] == "/custom/node_modules:/opt/weknora/tenant/skills/pdf/node_modules"
    assert runtime_env[SKILL_DIR_ENV_VAR] == "/opt/weknora/tenant/skills/pdf"
    assert runtime_env[ARTIFACT_OUTPUT_ENV_VAR] == "/workspace/output"
    assert runtime_env[ARTIFACT_HISTORY_ENV_VAR] == "/workspace/output"
    assert runtime_env[SESSION_INPUT_ENV_VAR] == "/workspace/input"
    assert caller_env[NODE_PATH_ENV_VAR] == "/custom/node_modules"


def test_host_resources_are_staged_once_per_session_and_binary_safe(tmp_path) -> None:
    _write_host_skill(tmp_path)
    store = MemorySessionStore()
    manager = SkillManager(
        SkillManagerConfig((str(tmp_path),), ("host-skill",), enabled=True),
        HostSandbox(store),
    )
    manager.initialize()
    command = 'python3 "$WEKNORA_SKILL_DIR/scripts/run.py"'
    _, env = manager.prepare_shell_environment("session-1", "host-skill", command)
    directory = env[SKILL_DIR_ENV_VAR]
    assert directory.startswith("/workspace/.skills/host-skill/")
    assert store.files[f"session-1:{directory}/asset.bin"] == b"\x00\xff\x80"
    assert store.files[f"session-1:{directory}/scripts/run.py"] == b"print('ready')\r\n"
    assert not any("/.venv/" in key for key in store.files)
    assert env[ARTIFACT_OUTPUT_ENV_VAR] == "/workspace/output"
    assert store.batch_count == 1

    manager.prepare_shell_environment("session-1", "host-skill", command)
    assert store.batch_count == 1
    manager.prepare_shell_environment("session-2", "host-skill", command)
    assert store.batch_count == 2
    with pytest.raises(PermissionError):
        manager.prepare_shell_environment("session-1", "../other", command)


def test_staging_is_rebuilt_after_manifest_removal_or_mutation(tmp_path) -> None:
    skill_dir = _write_host_skill(tmp_path)
    store = MemorySessionStore()
    manager = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True), HostSandbox(store))
    manager.initialize()
    _, env = manager.prepare_shell_environment("s1", "host-skill", "true")
    directory = env[SKILL_DIR_ENV_VAR]
    assert store.batch_count == 1

    del store.files[f"s1:{directory}/SKILL.md"]
    manager.prepare_shell_environment("s1", "host-skill", "true")
    assert store.batch_count == 2

    store.files[f"s1:{directory}/SKILL.md"] = b"model changed this"
    manager.prepare_shell_environment("s1", "host-skill", "true")
    assert store.batch_count == 3
    assert store.files[f"s1:{directory}/SKILL.md"] == (skill_dir / "SKILL.md").read_bytes()


def test_staging_failure_does_not_publish_cache_and_can_retry(tmp_path) -> None:
    _write_host_skill(tmp_path)
    store = MemorySessionStore()

    def fail_once(session_id, files):
        raise OSError("permission denied")

    store.write_session_workspace_files = fail_once
    manager = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True), HostSandbox(store))
    manager.initialize()
    with pytest.raises(RuntimeError, match="command was not started"):
        manager.prepare_shell_environment("s1", "host-skill", "true")
    assert manager._staged_skills == {}
    store.write_session_workspace_files = lambda session_id, files: MemorySessionStore.write_session_workspace_files(
        store, session_id, files
    )
    manager.prepare_shell_environment("s1", "host-skill", "true")
    assert len(manager._staged_skills) == 1


def test_staging_rejects_unsafe_listed_paths(tmp_path) -> None:
    class UnsafeSource:
        def discover_skills(self):
            return [SkillMetadata("host-skill", "unsafe", "/host/host-skill")]

        def load_skill_instructions(self, name):
            return Skill(name=name)

        def load_skill_file(self, name, relative_path):
            return SkillFile(relative_path, relative_path, "unsafe", False)

        def list_skill_files(self, name):
            return ["../outside"]

        def get_skill_base_path(self, name):
            return "/host/host-skill"

    store = MemorySessionStore()
    manager = SkillManager(SkillManagerConfig(enabled=True), HostSandbox(store))
    manager.with_tenant_source(UnsafeSource()).initialize()
    with pytest.raises(ValueError, match="invalid skill resource path"):
        manager.prepare_shell_environment("s1", "host-skill", "true")
    assert store.batch_count == 0


def test_staging_enforces_file_count_and_byte_limits(tmp_path, monkeypatch) -> None:
    _write_host_skill(tmp_path)
    store = MemorySessionStore()
    manager = SkillManager(SkillManagerConfig((str(tmp_path),), enabled=True), HostSandbox(store))
    manager.initialize()

    monkeypatch.setattr("rag_agentic.agent.skill_runtime.MAX_STAGED_SKILL_FILES", 1)
    with pytest.raises(ValueError, match="file staging limit"):
        manager.prepare_shell_environment("s1", "host-skill", "true")
    monkeypatch.setattr("rag_agentic.agent.skill_runtime.MAX_STAGED_SKILL_FILES", 1000)
    monkeypatch.setattr("rag_agentic.agent.skill_runtime.MAX_STAGED_SKILL_BYTES", 4)
    with pytest.raises(ValueError, match="byte staging limit"):
        manager.prepare_shell_environment("s1", "host-skill", "true")
    assert store.batch_count == 0


def test_shared_remote_layout_controls_staging_and_artifact_paths(tmp_path) -> None:
    _write_host_skill(tmp_path)
    store = MemorySessionStore()
    layout = SkillRuntimeLayout(
        root="/workspace/sessions/abc",
        kind="shared_remote",
        output_dir="/workspace/sessions/abc/output",
        input_dir="/workspace/sessions/abc/input",
    )
    manager = SkillManager(
        SkillManagerConfig((str(tmp_path),), enabled=True), HostSandbox(store, layout)
    )
    manager.initialize()
    _, env = manager.prepare_shell_environment("s1", "host-skill", "true")
    assert env[SKILL_DIR_ENV_VAR].startswith("/workspace/sessions/abc/.skills/")
    assert env[ARTIFACT_OUTPUT_ENV_VAR] == layout.output_dir
    assert env[ARTIFACT_HISTORY_ENV_VAR] == layout.output_dir
    assert env[SESSION_INPUT_ENV_VAR] == layout.input_dir


def test_host_layout_uses_host_workspace_and_omits_default_input(tmp_path) -> None:
    _write_host_skill(tmp_path)
    store = MemorySessionStore()
    layout = SkillRuntimeLayout(root="/home/alice/project", kind="host", output_dir="", input_dir="")
    manager = SkillManager(
        SkillManagerConfig((str(tmp_path),), enabled=True), HostSandbox(store, layout)
    )
    manager.initialize()
    _, env = manager.prepare_shell_environment("s1", "host-skill", "true")
    assert env[ARTIFACT_OUTPUT_ENV_VAR] == layout.root
    assert env[ARTIFACT_HISTORY_ENV_VAR] == layout.root
    assert SESSION_INPUT_ENV_VAR not in env


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("/workspace/output/custom/", "/workspace/output/custom"),
        ("/workspace", ""),
        ("/workspace/../tmp", ""),
        ("relative/output", ""),
    ],
)
def test_output_override_must_remain_inside_workspace(raw, expected) -> None:
    assert validated_session_output_dir(raw) == expected
    assert artifact_output_dir({ARTIFACT_OUTPUT_ENV_VAR: raw}) == (
        expected or "/workspace/output"
    )


def test_injected_environment_names_are_stable_and_reserved() -> None:
    assert injected_sandbox_env_vars() == [
        ARTIFACT_OUTPUT_ENV_VAR,
        SESSION_INPUT_ENV_VAR,
        ARTIFACT_HISTORY_ENV_VAR,
        SKILL_DIR_ENV_VAR,
        "PYTHONPATH",
        NODE_PATH_ENV_VAR,
    ]

