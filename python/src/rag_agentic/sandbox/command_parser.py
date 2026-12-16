"""Best-effort command parsing used to show executable scripts for approval.

Ports the ``ScriptPaths`` path from ``internal/localsandbox/core/command.go``.
This names visible script inputs only; it is not a shell parser or security
boundary. Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/command.go
"""

from __future__ import annotations

import os
import re


_COMMAND_SEPARATORS = re.compile(r"&&|\|\||[;|&\n]")
_WRAPPERS = frozenset({"sudo", "env", "command", "exec", "builtin", "nice", "nohup", "time", "xargs"})
_WRAPPER_VALUE_OPTIONS = {
    "xargs": frozenset({"-n", "-L", "-I", "-P", "-s", "-d", "-E", "-a"}),
    "sudo": frozenset({"-u", "-g", "-C", "-h", "-p", "-U"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
}
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "mksh", "fish", "csh", "tcsh"})
_SCRIPT_RUNNERS = frozenset(
    {
        "ash", "bash", "dash", "ksh", "sh", "zsh", "node", "nodejs", "ruby", "perl", "php",
        "lua", "tclsh", "rscript", "deno", "bun", "tsx", "ts-node", "source", ".",
    }
)


def script_paths(command: str, home_dir: str) -> list[str]:
    """Return visible script paths, expanding only explicit home references."""
    return _script_paths_at(command, home_dir, 0)


def _script_paths_at(command: str, home_dir: str, depth: int) -> list[str]:
    if depth > 6:
        return []
    output: list[str] = []
    for segment in _COMMAND_SEPARATORS.split(command):
        words = _shell_words(segment)
        script = _segment_script(words)
        if script is not None:
            output.extend(_script_paths_at(script, home_dir, depth + 1))
            continue
        index = _program_index(words)
        if index >= len(words):
            continue
        target = _segment_script_path(words[index], words[index + 1 :])
        expanded = _expand_home(target, home_dir)
        if expanded is not None and expanded:
            output.append(expanded)
    return output


def _segment_script_path(program: str, args: list[str]) -> str:
    name = _program_name(program).lower()
    if name not in _SCRIPT_RUNNERS and not name.startswith(("python", "pypy")):
        return program if "/" in program else ""
    for arg in args:
        if (
            arg in {"--eval", "--print"}
            or arg.startswith(("-c", "-e", "-m", "-p"))
            or (name == "php" and arg == "-r")
        ):
            return ""
        if arg.startswith("-") or (name in {"deno", "bun"} and arg == "run"):
            continue
        return arg
    return ""


def _expand_home(argument: str, home_dir: str) -> str | None:
    if any(char in argument for char in "<>"):
        return None
    for prefix in ("~", "$HOME", "${HOME}"):
        if argument == prefix or argument.startswith(prefix + "/"):
            if not home_dir:
                return None
            suffix = argument[len(prefix) :].lstrip("/")
            separator = "\\" if "\\" in home_dir else "/"
            suffix = suffix.replace("/", separator)
            return home_dir.rstrip("/\\") + (separator + suffix if suffix else "")
    if any(char in argument for char in "$`") or argument.startswith("~"):
        return None
    return argument


def _shell_words(segment: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    in_word = False
    quote = ""

    def flush() -> None:
        nonlocal in_word
        word = "".join(current).strip("(){}")
        if in_word and word:
            words.append(word)
        current.clear()
        in_word = False

    index = 0
    while index < len(segment):
        char = segment[index]
        if quote:
            if char == quote:
                quote = ""
            elif char == "\\" and quote == '"' and index + 1 < len(segment):
                index += 1
                current.append(segment[index])
            else:
                current.append(char)
        elif char in "'\"":
            quote = char
            in_word = True
        elif char == "\\" and index + 1 < len(segment):
            index += 1
            current.append(segment[index])
            in_word = True
        elif char in " \t\r":
            flush()
        else:
            current.append(char)
            in_word = True
        index += 1
    flush()
    return words


def _segment_script(words: list[str]) -> str | None:
    index = _program_index(words)
    if index >= len(words):
        return None
    program = _program_name(words[index])
    args = words[index + 1 :]
    if program == "eval":
        return " ".join(args)
    if program not in _SHELLS:
        return None
    for position, arg in enumerate(args):
        if arg == "-c" or (arg.startswith("-") and not arg.startswith("--") and "c" in arg):
            return " ".join(args[position + 1 :])
    return None


def _program_index(words: list[str]) -> int:
    wrapper = ""
    index = 0
    while index < len(words):
        word = words[index]
        name = _program_name(word)
        if _is_assignment(word):
            pass
        elif name in _WRAPPERS:
            wrapper = name
        elif word.startswith("-"):
            if word in _WRAPPER_VALUE_OPTIONS.get(wrapper, ()):
                index += 1
        else:
            return index
        index += 1
    return len(words)


def _program_name(word: str) -> str:
    base = re.split(r"[/\\]", word)[-1]
    if os.name == "nt" or os.sys.platform == "darwin":
        base = base.lower()
        if base.endswith(".exe"):
            base = base[:-4]
    return base


def _is_assignment(word: str) -> bool:
    position = word.find("=")
    return position > 0 and not word.startswith("-")
