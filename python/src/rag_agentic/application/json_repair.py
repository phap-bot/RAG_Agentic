"""Conservative repairs for malformed JSON returned by language models."""

from __future__ import annotations

import json


def repair_unescaped_value_quotes(source: str) -> str:
    """Escape stray ASCII quotes inside object string values.

    Quotes in object keys and array elements are ambiguous, so malformed
    content there is returned unchanged. Callers must still validate the
    repaired document with their normal JSON parser.
    """
    try:
        json.loads(source)
    except (json.JSONDecodeError, TypeError):
        pass
    else:
        return source

    output: list[str] = []
    in_string = False
    object_value = False
    escaped = False
    index = 0
    while index < len(source):
        char = source[index]
        if not in_string:
            if char == '"':
                in_string = True
                previous = index - 1
                while previous >= 0 and source[previous] in " \n\r\t":
                    previous -= 1
                object_value = previous >= 0 and source[previous] == ":"
            output.append(char)
            index += 1
            continue

        if escaped:
            escaped = False
            output.append(char)
            index += 1
            continue
        if char == "\\":
            escaped = True
        elif char == '"':
            following = index + 1
            while following < len(source) and source[following] in " \t\n\r":
                following += 1
            if following < len(source) and source[following] not in ":,}]":
                if not object_value:
                    return source
                output.append('\\"')
                index += 1
                continue
            in_string = False
        output.append(char)
        index += 1
    return "".join(output)


__all__ = ["repair_unescaped_value_quotes"]
