from __future__ import annotations

import os

from rag_agentic.sandbox.environment import build_command_env, env_slice, filter_inherited_env


def test_filter_inherited_env_keeps_runtime_and_locale_only() -> None:
    filtered = filter_inherited_env(
        [
            "PATH=/bin",
            "HOME=/home/user",
            "LC_CTYPE=UTF-8",
            "LC_CUSTOM=custom",
            "AWS_SECRET_ACCESS_KEY=secret",
            "GITHUB_TOKEN=token",
            "BROKEN",
        ]
    )
    assert filtered == ["PATH=/bin", "HOME=/home/user", "LC_CTYPE=UTF-8", "LC_CUSTOM=custom"]


def test_build_command_env_filters_host_and_overlays_explicit_values() -> None:
    result = build_command_env(
        {
            "AWS_SECRET_ACCESS_KEY": "request-secret",
            "PYTHONPATH": "./vendor",
            "BASH_ENV": "./evil.sh",
            "DYLD_INSERT_LIBRARIES": "./evil.dylib",
            "LD_PRELOAD": "./evil.so",
            "BASH_FUNC_ls%%": "() { :; }",
            "": "discarded",
        },
        environ=["PATH=/bin:/usr/bin", "AWS_SECRET_ACCESS_KEY=host-secret", "GITHUB_TOKEN=host-token"],
    )
    assert result["AWS_SECRET_ACCESS_KEY"] == "request-secret"
    assert result["PYTHONPATH"] == "./vendor"
    assert result["PATH"] == "/bin:/usr/bin"
    assert "GITHUB_TOKEN" not in result
    for key in ("BASH_ENV", "DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "BASH_FUNC_ls%%"):
        assert key not in result


def test_build_command_env_prepends_and_deduplicates_toolchain_path() -> None:
    path = os.pathsep.join(("/bin", "/usr/bin", "/bin"))
    result = build_command_env(
        {},
        ["/opt/tools/bin", "", "/opt/tools/bin"],
        environ=[f"PATH={path}"],
    )
    assert result["PATH"].split(os.pathsep) == ["/opt/tools/bin", "/bin", "/usr/bin"]


def test_empty_explicit_environment_does_not_clear_filtered_path() -> None:
    empty = build_command_env(None, None, environ=["PATH=/safe", "AWS_SECRET_ACCESS_KEY=secret"])
    empty_map = build_command_env({}, [], environ=["PATH=/safe", "AWS_SECRET_ACCESS_KEY=secret"])
    assert empty == empty_map == {"PATH": "/safe"}


def test_env_slice_preserves_name_value_pairs() -> None:
    assert env_slice({"A": "one=two", "B": ""}) == ["A=one=two", "B="]
