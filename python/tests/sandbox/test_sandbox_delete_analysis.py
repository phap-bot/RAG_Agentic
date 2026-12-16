from __future__ import annotations

import pytest

from rag_agentic.sandbox.delete_analysis import (
    CommandSegment,
    DeleteLocation,
    DeleteRule,
    classify_command,
    delete_locations,
    delete_segments,
    delete_targets,
    deletes_stay_below,
)


@pytest.mark.parametrize(
    ("command", "deletes", "dangerous"),
    [
        ("ls -la", False, False),
        ("echo hi > a.txt", False, False),
        ("docker run --rm alpine true", False, False),
        ("git status", False, False),
        ("rm a.txt", True, False),
        ("rm -f build/*.o", True, False),
        ("rmdir empty", True, False),
        ("unlink a.txt", True, False),
        ("/bin/rm a.txt", True, False),
        ("sudo rm a.txt", True, False),
        ("env FOO=1 rm a.txt", True, False),
        ("FOO=1 rm a.txt", True, False),
        ("find . -name '*.o' | xargs rm", True, False),
        ("git status && rm -rf dist", True, False),
        ("git rm a.txt", True, False),
        ("git -C repo rm a.txt", True, False),
        ("git clean -fdx", True, False),
        ('git -C "my repo" clean -fd', True, False),
        ("find . -name '*.tmp' -delete", True, False),
        ("find . -name '*.tmp' -exec rm {} +", True, False),
        ("find . -type f -print", False, False),
        ('bash -c "rm -rf out"', True, False),
        ('bash -c "/bin/rm -rf out"', True, False),
        ('bash -c "find . -delete"', True, False),
        ('sh -c "git clean -fdx"', True, False),
        ('eval "find /path -delete"', True, False),
        (r"\rm -rf out", True, False),
        ("rm -rf ~", True, True),
        ("rm -rf ~/project/dist", True, False),
        ("find ~ -delete", True, True),
        ("find / -name x -delete", True, True),
        ("find ~/Desktop -delete", True, False),
        ("git -C ~ clean -fdx", True, True),
        ("git -C ~/Desktop clean -fdx", True, False),
        ("bash -c 'find ~ -delete'", True, True),
    ],
)
def test_classify_command_matches_go_delete_and_danger_cases(command, deletes, dangerous) -> None:
    verdict = classify_command(command, "/Users/dev")
    assert verdict.deletes is deletes
    assert verdict.dangerous is dangerous


def test_delete_segments_keep_only_visible_delete_and_normalize_program() -> None:
    assert delete_segments("git status && sudo rm -f a.txt && echo ok", "/Users/dev") == [
        CommandSegment("rm -f a.txt", rule=DeleteRule("rm", ("-f",)))
    ]
    assert delete_segments("/bin/rm a.txt", "/Users/dev") == [
        CommandSegment("rm a.txt", rule=DeleteRule("rm"))
    ]


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        ("rm a.txt", "rm"),
        ("rm -rf build", "rm -f -r"),
        ("rm -fr dist", "rm -f -r"),
        ("rm -r -f out", "rm -f -r"),
        ("sudo /bin/rm -f a", "rm -f"),
        ("rm --recursive --force a", "rm --force --recursive"),
        ("rm -- -f", "rm"),
        ("rmdir -p a/b", "rmdir -p"),
        ("git rm --cached a.txt", "git rm --cached"),
        ("git -C repo clean -fdx", "git clean -d -f -x"),
        ("find . -name '*.o' -delete", "find -delete"),
        ("find src -type f -exec rm {} +", "find -exec rm"),
        ("ls | xargs -n 1 rm -f", "rm -f"),
    ],
)
def test_delete_rule_excludes_operands_and_normalizes_options(command, rule) -> None:
    segments = delete_segments(command, "/Users/dev")
    assert len(segments) == 1
    assert str(segments[0].rule) == rule


def test_rule_coverage_is_same_program_and_subset_of_options() -> None:
    recursive_force = DeleteRule("rm", ("-f", "-r"))
    assert recursive_force.covers(DeleteRule("rm", ("-r",)))
    assert recursive_force.covers(DeleteRule("rm"))
    assert not DeleteRule("rm").covers(recursive_force)
    assert not recursive_force.covers(DeleteRule("rm", ("-v",)))
    assert not recursive_force.covers(DeleteRule("rmdir"))
    assert not DeleteRule().covers(DeleteRule())


@pytest.mark.parametrize(
    "command",
    [
        "rm a.txt; echo $(rm -rf .)",
        "rm a.txt; echo `rm -rf .`",
        "rm a.txt; cat <(rm -rf .)",
        "rm a.txt; dash -c 'rm -rf .'",
        "rm a.txt; ksh -c 'rm -rf .'",
        "echo $(rm -rf .)",
        "${RM:-rm} -rf build",
        "x=rm; $x -rf build",
        "$(printf rm) -rf build",
        "`echo rm` -rf build",
    ],
)
def test_hidden_or_dynamic_deletes_become_opaque(command) -> None:
    segments = delete_segments(command, "/Users/dev")
    assert len(segments) == 1
    assert segments[0].opaque
    assert segments[0].rule == DeleteRule()
    assert delete_targets(command, "/Users/dev") == []


def test_visible_delete_with_shell_script_is_not_remembered_as_prefix_rule() -> None:
    segments = delete_segments("rm a.txt; bash -c 'echo safe'", "/Users/dev")
    assert len(segments) == 1
    assert segments[0].opaque
    assert segments[0].text == "rm a.txt; bash -c 'echo safe'"


def test_delete_targets_expands_home_and_preserves_quoted_operands() -> None:
    assert delete_targets("sudo rm -f $HOME/a ${HOME}/b ~", "/Users/dev") == [
        "/Users/dev/a", "/Users/dev/b", "/Users/dev"
    ]
    assert delete_targets('rm "/Users/dev/My File.txt" \'b c\'', "/Users/dev") == [
        "/Users/dev/My File.txt", "b c"
    ]
    assert delete_targets("rm $TMPDIR/x", "/Users/dev") == []


def test_delete_locations_cover_file_parents_and_directory_walks() -> None:
    assert delete_locations("rm a.txt; find src -delete", "/Users/dev") == [
        DeleteLocation("a.txt"), DeleteLocation("src", directory=True)
    ]
    assert delete_locations("git -C repo clean -fdx", "/Users/dev") == [
        DeleteLocation("repo", directory=True)
    ]
    assert delete_locations("rm a; bash -c 'rm b'", "/Users/dev") == []


@pytest.mark.parametrize(
    ("command", "below"),
    [
        ("rm a.txt", True),
        ("rm -rf build dist/cache", True),
        ("rm -f *.log", True),
        ("rm -rf */node_modules", True),
        ("rm -rf /Users/dev/proj/build", True),
        ("find . -name '*.tmp' -delete", True),
        ("find -name '*.tmp' -delete", True),
        ("find src -type f -exec rm {} +", True),
        ("git clean -fdx", True),
        ("git -C sub rm a.txt", True),
        ("echo hi", True),
        ("rm -rf .", False),
        ("rm -rf ./", False),
        ("rm -rf *", False),
        ("rm -rf .*", False),
        ("rm -rf ./*", False),
        ("rm -rf ..", False),
        ("rm -rf ../other", False),
        ("rm -rf build/../..", False),
        ("rm -rf /Users/dev/proj", False),
        ("rm -rf /Users/dev/Desktop/a", False),
        ("rm -rf ~/Desktop/*", False),
        ("rm -rf $DIR", False),
        ("rm a.txt && rm -rf ../x", False),
        ("find .. -delete", False),
        ("find /tmp -name x -delete", False),
        ("git -C .. clean -fdx", False),
        ("bash -c 'rm a.txt'", False),
    ],
)
def test_session_delete_rule_only_covers_paths_strictly_below_cwd(command, below) -> None:
    assert deletes_stay_below(command, "/Users/dev/proj", "/Users/dev") is below


def test_session_delete_rule_requires_a_cwd() -> None:
    assert not deletes_stay_below("rm a.txt", "", "/Users/dev")
