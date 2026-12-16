from __future__ import annotations

import pytest

from rag_agentic.sandbox.command_parser import script_paths


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("python3 x.py a b", ["x.py"]),
        ("python3 -u tools/x.py", ["tools/x.py"]),
        ("bash ./run.sh && echo ok", ["./run.sh"]),
        ("./run.sh --fast", ["./run.sh"]),
        ("source env.sh; node app.js", ["env.sh", "app.js"]),
        (". env.sh", ["env.sh"]),
        ("env A=1 ruby x.rb", ["x.rb"]),
        ("bash -c 'python3 inner.py'", ["inner.py"]),
        ("python3 -c 'print(1)'", []),
        ("python3 -m http.server", []),
        ("node -e 'x'", []),
        ("ls a.py", []),
        ("cat run.sh | grep x", []),
        ("bash", []),
        ("python3 ~/x.py", ["/h/x.py"]),
        ("bash $SCRIPT", []),
        ("python3 ${HOME}/x.py", ["/h/x.py"]),
        ("sudo -u runner python3 -u src/main.py", ["src/main.py"]),
        ("deno run task.ts", ["task.ts"]),
        ("python3 -c 'print(1)' && ./next.sh", ["./next.sh"]),
    ],
)
def test_script_paths_matches_go_reference_cases(command: str, expected: list[str]) -> None:
    assert script_paths(command, "/h") == expected


def test_script_paths_does_not_expand_ambiguous_variables_or_redirects() -> None:
    assert script_paths("python3 $SCRIPT", "/h") == []
    assert script_paths("python3 <(printf x)", "/h") == []
    assert script_paths("python3 ~other/script.py", "/h") == []


def test_script_paths_limits_nested_script_recursion() -> None:
    command = "python3 inner.py"
    for _ in range(8):
        command = f"eval {command}"
    assert script_paths(command, "/h") == []
    command = "python3 inner.py"
    for _ in range(3):
        command = f"eval {command}"
    assert script_paths(command, "/h") == ["inner.py"]
