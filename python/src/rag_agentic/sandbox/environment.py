"""Build a minimal, reviewable environment for sandbox child processes.

Port of ``internal/localsandbox/core/env.go``. Adapted from Tencent/WeKnora
(MIT): https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/env.go
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence


_INHERITED_NAMES = frozenset(
    {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "TZ"}
)
_BLOCKED_EXPLICIT_NAMES = frozenset(
    {
        "BASH_ENV", "ENV", "ZDOTDIR", "SHELLOPTS", "BASHOPTS", "PS4", "PROMPT_COMMAND",
        "PERL5OPT", "PERL5LIB", "PYTHONSTARTUP", "PYTHONINSPECT", "NODE_OPTIONS", "RUBYOPT", "RUBYLIB",
    }
)
_BLOCKED_EXPLICIT_PREFIXES = ("DYLD_", "LD_", "BASH_FUNC_")


def filter_inherited_env(environ: Iterable[str]) -> list[str]:
    """Keep only host variables needed for locale, identity, and executable lookup."""
    result: list[str] = []
    for item in environ:
        name, separator, _ = item.partition("=")
        if not separator:
            continue
        if name in _INHERITED_NAMES or name.startswith("LC_"):
            result.append(item)
    return result


def env_slice(environment: Mapping[str, str]) -> list[str]:
    """Flatten environment keys and values into process API entries."""
    return [f"{name}={value}" for name, value in environment.items()]


def build_command_env(
    explicit: Mapping[str, str] | None = None,
    extra_path: Sequence[str] | None = None,
    *,
    environ: Iterable[str] | None = None,
) -> dict[str, str]:
    """Filter inherited variables, overlay safe explicit values, then prepend PATH.

    Explicit application secrets such as API tokens remain supported; callers
    must pass only request-scoped values and must never pass the full host env.
    """
    inherited = os.environ if environ is None else environ
    output = _environ_to_map(filter_inherited_env(inherited))
    for name, value in (explicit or {}).items():
        if not name or _blocked_explicit_env(name):
            continue
        output[name] = value
    if extra_path:
        output["PATH"] = _join_path(extra_path, output.get("PATH", ""))
    return output


def _blocked_explicit_env(name: str) -> bool:
    return name in _BLOCKED_EXPLICIT_NAMES or any(name.startswith(prefix) for prefix in _BLOCKED_EXPLICIT_PREFIXES)


def _environ_to_map(environ: Iterable[str]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in environ:
        name, separator, value = item.partition("=")
        if separator and name:
            output[name] = value
    return output


def _join_path(extra: Sequence[str], existing: str) -> str:
    unique: list[str] = []
    seen: set[str] = set()
    for part in (*extra, *existing.split(os.pathsep)):
        if not part or part in seen:
            continue
        unique.append(part)
        seen.add(part)
    return os.pathsep.join(unique)
