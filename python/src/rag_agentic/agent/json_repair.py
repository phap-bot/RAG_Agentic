"""Small JSON repairs used for model-generated tool arguments.

Ports ``internal/agent/tools/json_repair.go``. Repairs that close an open
string or bracket are marked truncated so tool execution can refuse partial
payloads.
"""

from __future__ import annotations

_VALID_ESCAPES = frozenset('"\\/bfnrtu')


def repair_json_detail(value: str) -> tuple[str, bool]:
    """Repair common JSON wire mistakes and report whether input was cut off."""
    value = value.strip()
    if not value:
        return "{}", False
    if not value.startswith("{"):
        if ":" in value or "=" in value:
            value = "{" + value + "}"
        else:
            return value, False

    value = _fix_invalid_escapes(value)
    value = _trim_after_top_level_value(value)
    value = _fix_trailing_commas(value)
    return _balance_brackets(value)


def _fix_invalid_escapes(value: str) -> str:
    output: list[str] = []
    in_string = False
    index = 0
    while index < len(value):
        char = value[index]
        if not in_string:
            output.append(char)
            if char == '"':
                in_string = True
            index += 1
            continue
        if char == '"':
            output.append(char)
            in_string = False
            index += 1
            continue
        if char != "\\":
            output.append(char)
            index += 1
            continue
        if index + 1 >= len(value):
            output.append("\\\\")
            index += 1
            continue
        next_char = value[index + 1]
        if next_char in _VALID_ESCAPES:
            output.extend((char, next_char))
        else:
            output.extend(("\\\\", next_char))
        index += 2
    return "".join(output)


def _trim_after_top_level_value(value: str) -> str:
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if in_string:
            if char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                end = index + 1
                return value if not value[end:].strip() else value[:end]
    return value


def _fix_trailing_commas(value: str) -> str:
    output: list[str] = []
    in_string = False
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            output.append(char)
            continue
        if char == "\\" and in_string:
            escaped = True
            output.append(char)
            continue
        if char == '"':
            in_string = not in_string
            output.append(char)
            continue
        if in_string or char != ",":
            output.append(char)
            continue
        next_index = index + 1
        while next_index < len(value) and value[next_index].isspace():
            next_index += 1
        if next_index >= len(value) or value[next_index] not in "}]":
            output.append(char)
    return "".join(output)


def _balance_brackets(value: str) -> tuple[str, bool]:
    stack: list[str] = []
    in_string = False
    escaped = False
    for char in value:
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]" and stack and stack[-1] == char:
            stack.pop()

    truncated = in_string or bool(stack)
    if in_string:
        value += '"'
    value += "".join(reversed(stack))
    return value, truncated
