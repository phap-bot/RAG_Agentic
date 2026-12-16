"""Best-effort analysis of visible shell deletes for approval UX.

Ports delete classification and target extraction from
``internal/localsandbox/core/command.go``. This analysis helps choose an
approval prompt; the sandbox remains the enforcement boundary.
Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/command.go
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import posixpath
import re
from typing import Sequence

from rag_agentic.sandbox.command_parser import (
    _COMMAND_SEPARATORS,
    _program_index,
    _program_name,
    _segment_script,
    _shell_words,
)


@dataclass(frozen=True)
class CommandVerdict:
    deletes: bool = False
    dangerous: bool = False


@dataclass(frozen=True)
class DeleteRule:
    program: str = ""
    flags: tuple[str, ...] = ()

    def __str__(self) -> str:
        return " ".join((self.program, *self.flags)) if self.flags else self.program

    def covers(self, other: DeleteRule) -> bool:
        return bool(self.program and self.program == other.program and set(other.flags) <= set(self.flags))


@dataclass(frozen=True)
class CommandSegment:
    text: str
    dangerous: bool = False
    opaque: bool = False
    rule: DeleteRule = field(default_factory=DeleteRule)


@dataclass(frozen=True)
class DeleteLocation:
    path: str
    directory: bool = False


_SHELL_PROGRAMS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "mksh", "fish", "csh", "tcsh"})
_SUBSTITUTION_MARKERS = ("$(", "`", "<(", ">(")
_QUOTED_DELETE = re.compile(r"(^|[\s'\"(`])[/\\]*(?:[\w.+-]+[/\\]+)*\\*(rm|rmdir|unlink)(\s|$)")
_ESCAPED_DELETE = re.compile(r"(^|[\s'\"(`])\\(rm|rmdir|unlink)(\s|$)")
_DELETE_PROGRAM_TEXT = re.compile(r"rm|unlink")


def classify_command(command: str, home_dir: str) -> CommandVerdict:
    segments = delete_segments(command, home_dir)
    return CommandVerdict(bool(segments), any(segment.dangerous for segment in segments))


def delete_segments(command: str, home_dir: str) -> list[CommandSegment]:
    output = _visible_delete_segments(command, home_dir)
    hidden = (
        _quoted_or_escaped_delete(command)
        or _nested_script_deletes(command, home_dir)
        or _expanded_delete_program(command)
    )
    if hidden and not output:
        text = _whole_command(command)
        if text:
            output.append(CommandSegment(text, _mentions_dangerous_delete(command, home_dir), True))
    if not _hides_delete(command) or not output:
        return output
    text = _whole_command(command)
    if not text:
        return output
    return [
        CommandSegment(
            text=text,
            dangerous=any(segment.dangerous for segment in output)
            or _mentions_dangerous_delete(command, home_dir),
            opaque=True,
        )
    ]


def delete_targets(command: str, home_dir: str) -> list[str]:
    if _hides_delete(command):
        return []
    output: list[str] = []
    for segment in _COMMAND_SEPARATORS.split(command):
        words = _shell_words(segment)
        index = _program_index(words)
        if index >= len(words) or _program_name(words[index]) not in {"rm", "rmdir", "unlink"}:
            continue
        for operand in _delete_operands(words[index + 1 :]):
            expanded = _expand_home(operand, home_dir)
            if expanded is not None:
                output.append(expanded)
    return output


def delete_locations(command: str, home_dir: str) -> list[DeleteLocation]:
    if _hides_delete(command):
        return []
    output: list[DeleteLocation] = []
    for segment in _COMMAND_SEPARATORS.split(command):
        words = _shell_words(segment)
        index = _program_index(words)
        if index >= len(words):
            continue
        args = words[index + 1 :]
        program = _program_name(words[index])
        if program in {"rm", "rmdir", "unlink"}:
            for operand in _delete_operands(args):
                target = _expand_home(operand, home_dir)
                if target is not None:
                    output.append(DeleteLocation(target))
        elif program == "find" and _find_actions(args):
            for root in _find_roots(args):
                target = _expand_home(root, home_dir)
                if target is not None:
                    output.append(DeleteLocation(target, directory=True))
        elif program == "git":
            subcommand, _ = _git_subcommand_args(args)
            if subcommand not in {"rm", "clean"}:
                continue
            for position, arg in enumerate(args[:-1]):
                if arg == "-C":
                    target = _expand_home(args[position + 1], home_dir)
                    if target is not None:
                        output.append(DeleteLocation(target, directory=True))
    return output


def deletes_stay_below(command: str, cwd: str, home_dir: str) -> bool:
    if _hides_delete(command) or not cwd:
        return False
    for segment in _COMMAND_SEPARATORS.split(command):
        words = _shell_words(segment)
        index = _program_index(words)
        if index >= len(words):
            continue
        args = words[index + 1 :]
        program = _program_name(words[index])
        if program in {"rm", "rmdir", "unlink"}:
            if any(not _operand_below(arg, cwd, home_dir, allow_cwd=False) for arg in _delete_operands(args)):
                return False
        elif program == "find" and _find_actions(args):
            if any(not _operand_below(root, cwd, home_dir, allow_cwd=True) for root in _find_roots(args)):
                return False
        elif program == "git":
            subcommand, _ = _git_subcommand_args(args)
            if subcommand in {"rm", "clean"}:
                for position, arg in enumerate(args[:-1]):
                    if arg == "-C" and not _operand_below(args[position + 1], cwd, home_dir, allow_cwd=True):
                        return False
    return True


def _visible_delete_segments(command: str, home_dir: str) -> list[CommandSegment]:
    output: list[CommandSegment] = []
    for segment in _COMMAND_SEPARATORS.split(command):
        words = _shell_words(segment)
        deletes, dangerous = _classify_segment(words, home_dir)
        if not deletes:
            continue
        text = _apparent_command(words)
        if not text:
            continue
        index = _program_index(words)
        output.append(CommandSegment(text, dangerous, rule=_delete_rule(words[index:])))
    return output


def _classify_segment(words: list[str], home_dir: str) -> tuple[bool, bool]:
    index = _program_index(words)
    if index >= len(words):
        return False, False
    program, args = _program_name(words[index]), words[index + 1 :]
    if program == "rm":
        return True, _recursive_on_home(args, home_dir)
    if program in {"rmdir", "unlink"}:
        return True, False
    if program == "git":
        subcommand, _ = _git_subcommand_args(args)
        return subcommand in {"rm", "clean"}, _git_clean_root_or_home(args, home_dir)
    if program == "find" and _find_actions(args):
        return True, _find_deletes_root_or_home(args, home_dir)
    return False, False


def _delete_rule(words: list[str]) -> DeleteRule:
    if not words:
        return DeleteRule()
    program, args = _program_name(words[0]), words[1:]
    if program == "git":
        subcommand, rest = _git_subcommand_args(args)
        return DeleteRule(f"git {subcommand}", tuple(_option_set(rest)))
    if program == "find":
        return DeleteRule("find", tuple(_find_actions(args)))
    return DeleteRule(program, tuple(_option_set(args)))


def _option_set(args: Sequence[str]) -> list[str]:
    flags: list[str] = []
    for arg in args:
        if arg == "--":
            break
        if arg.startswith("--"):
            flags.append(arg)
        elif arg.startswith("-") and len(arg) > 1:
            flags.extend("-" + char for char in arg[1:])
    return sorted(set(flags))


def _find_actions(args: Sequence[str]) -> list[str]:
    actions: list[str] = []
    for index, arg in enumerate(args):
        if arg == "-delete":
            actions.append(arg)
        elif arg in {"-exec", "-execdir", "-ok", "-okdir"} and index + 1 < len(args):
            program = _program_name(args[index + 1])
            if program in {"rm", "rmdir", "unlink"}:
                actions.append(f"{arg} {program}")
    return sorted(set(actions))


def _delete_operands(args: Sequence[str]) -> list[str]:
    output: list[str] = []
    operands = False
    for arg in args:
        if not operands:
            if arg == "--":
                operands = True
                continue
            if arg.startswith("-") and len(arg) > 1:
                continue
        output.append(arg)
    return output


def _find_roots(args: Sequence[str]) -> list[str]:
    roots: list[str] = []
    for arg in args:
        if arg.startswith("-") or arg in {"(", "!"}:
            break
        roots.append(arg)
    return roots or ["."]


def _find_deletes_root_or_home(args: Sequence[str], home_dir: str) -> bool:
    return bool(_find_actions(args)) and any(_is_root_or_home(root, home_dir) for root in _find_roots(args))


def _git_clean_root_or_home(args: Sequence[str], home_dir: str) -> bool:
    subcommand, _ = _git_subcommand_args(args)
    if subcommand != "clean":
        return False
    return any(args[index] == "-C" and _is_root_or_home(args[index + 1], home_dir) for index in range(len(args) - 1))


def _git_subcommand_args(args: Sequence[str]) -> tuple[str, list[str]]:
    index = 0
    while index < len(args):
        if args[index] in {"-C", "-c"}:
            index += 2
        elif args[index].startswith("-"):
            index += 1
        else:
            return args[index], list(args[index + 1 :])
    return "", []


def _recursive_on_home(args: Sequence[str], home_dir: str) -> bool:
    recursive = False
    targets: list[str] = []
    for arg in args:
        if arg == "--recursive":
            recursive = True
        elif arg.startswith("--"):
            continue
        elif arg.startswith("-") and len(arg) > 1:
            recursive |= any(char in arg[1:] for char in "rR")
        else:
            targets.append(arg)
    return recursive and any(_is_root_or_home(target, home_dir) for target in targets)


def _is_root_or_home(target: str, home_dir: str) -> bool:
    if target.rstrip("/") in {"", "/*", "~", "~/*", "$HOME", "${HOME}", "$HOME/*"}:
        return True
    if not home_dir:
        return False
    home, cleaned = posixpath.normpath(home_dir), posixpath.normpath(target)
    return cleaned in {home, home + "/*"}


def _operand_below(arg: str, cwd: str, home_dir: str, *, allow_cwd: bool) -> bool:
    target = _expand_home(arg, home_dir)
    if target is None:
        return False
    if target.startswith("/") and cwd.startswith("/"):
        target = posixpath.relpath(posixpath.normpath(target), posixpath.normpath(cwd))
    elif os.path.isabs(target):
        try:
            target = os.path.relpath(os.path.normpath(target), os.path.normpath(cwd))
        except ValueError:
            return False
    target = os.path.normpath(target)
    if target == ".":
        return allow_cwd
    if target == ".." or target.startswith(".." + os.sep):
        return False
    first = target.replace("\\", "/").split("/", 1)[0]
    return bool(first.strip("*.")) or "/" in target.replace("\\", "/")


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


def _expanded_delete_program(command: str) -> bool:
    if not _DELETE_PROGRAM_TEXT.search(command):
        return False
    for segment in _COMMAND_SEPARATORS.split(command):
        words = _shell_words(segment)
        index = _program_index(words)
        if index < len(words) and any(char in words[index] for char in "$`"):
            return True
    return False


def _quoted_or_escaped_delete(command: str) -> bool:
    flags = re.IGNORECASE if _case_insensitive_paths() else 0
    return bool(
        re.search(_QUOTED_DELETE.pattern, command, flags)
        or re.search(_ESCAPED_DELETE.pattern, command, flags)
    )


def _nested_script_deletes(command: str, home_dir: str) -> bool:
    return _scripts_delete(_hidden_scripts(command), home_dir, 0)


def _scripts_delete(scripts: Sequence[str], home_dir: str, depth: int) -> bool:
    if depth > 6:
        return False
    for script in scripts:
        script = script.strip()
        if not script:
            continue
        if _visible_delete_segments(script, home_dir) or _quoted_or_escaped_delete(script):
            return True
        if _scripts_delete(_hidden_scripts(script), home_dir, depth + 1):
            return True
    return False


def _hidden_scripts(command: str) -> list[str]:
    output: list[str] = []
    for segment in _COMMAND_SEPARATORS.split(command):
        script = _segment_script(_shell_words(segment))
        if script:
            output.append(script)
    return output


def _hides_delete(command: str) -> bool:
    if re.search(_ESCAPED_DELETE.pattern, command, re.IGNORECASE if _case_insensitive_paths() else 0):
        return True
    if _expanded_delete_program(command) or any(marker in command for marker in _SUBSTITUTION_MARKERS):
        return True
    return any(_segment_script(_shell_words(segment)) is not None for segment in _COMMAND_SEPARATORS.split(command))


def _mentions_dangerous_delete(command: str, home_dir: str) -> bool:
    flattened = command.translate(str.maketrans({"'": " ", '"': " ", "`": " ", "\\": " "}))
    words = flattened.split()
    for index, word in enumerate(words):
        args = words[index + 1 :]
        program = _program_name(word)
        if program == "rm" and _recursive_on_home(args, home_dir):
            return True
        if program == "find" and _find_deletes_root_or_home(args, home_dir):
            return True
        if program == "git" and _git_clean_root_or_home(args, home_dir):
            return True
    return False


def _apparent_command(words: Sequence[str]) -> str:
    index = _program_index(list(words))
    if index >= len(words):
        return ""
    normalized = list(words[index:])
    normalized[0] = _program_name(normalized[0])
    return " ".join(normalized)


def _whole_command(command: str) -> str:
    return " ".join(command.split())


def _case_insensitive_paths() -> bool:
    return os.name == "nt" or os.sys.platform == "darwin"
