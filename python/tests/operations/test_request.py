"""Behavioral parity for Go's operations request builder."""

import json

import pytest

from rag_agentic.operations import Operation, Param, ParamError, build_call


def p(name: str, location: str, kind: str, **kwargs: object) -> Param:
    return Param(name=name, location=location, type=kind, **kwargs)  # type: ignore[arg-type]


def test_build_validates_allowlist_null_and_required_values() -> None:
    op = Operation("things.get", "GET", "/things/:id", [p("id", "path", "string", required=True)])
    assert build_call(op, {"id": " x% "}).path == "/things/x%25"
    with pytest.raises(ParamError, match="id: is required"):
        build_call(op, {"id": None})
    with pytest.raises(ParamError, match="unknown parameter; allowed: id"):
        build_call(op, {"id": "x", "tenant_id": 7})


def test_build_catch_all_path_escapes_each_segment() -> None:
    op = Operation("wiki.get", "GET", "/wiki/*slug", [p("slug", "path", "string", required=True)])
    assert build_call(op, {"slug": "concept/a b+%"}).path == "/wiki/concept/a%20b+%25"
    for invalid in ("", "/a", "a/", "a//b", "a/../b", "a\\b", "a?b", "a#b"):
        with pytest.raises(ParamError):
            build_call(op, {"slug": invalid})


def test_query_is_sorted_repeats_lists_and_encodes_values() -> None:
    op = Operation(
        "things.list",
        "GET",
        "/things",
        [
            p("tags", "query", "string_list", key="tag"),
            p("limit", "query", "integer"),
            p("active", "query", "boolean"),
        ],
    )
    call = build_call(op, {"tags": ["a b", "c"], "limit": 4, "active": True})
    assert call.uri == "/things?active=true&limit=4&tag=a+b&tag=c"
    assert call.body is None


def test_nested_json_body_and_html_escaping() -> None:
    op = Operation(
        "things.create",
        "POST",
        "/things",
        [p("name", "body", "string"), p("enabled", "body", "boolean", key="settings.enabled")],
    )
    call = build_call(op, {"name": " <one> & ", "enabled": True})
    assert json.loads(call.body or b"") == {"name": "<one> &", "settings": {"enabled": True}}
    assert b"\\u003c" in (call.body or b"") and b"\\u0026" in (call.body or b"")


def test_body_is_empty_object_when_declared_optional_params_are_absent() -> None:
    op = Operation("things.create", "POST", "/things", [p("name", "body", "string")])
    assert build_call(op, {}).body == b"{}"


def test_manual_markdown_content_keeps_edge_whitespace() -> None:
    content = "  ```py\nprint('ok')\n```\n\n"
    op = Operation(
        "knowledge.create_manual",
        "POST",
        "/knowledge",
        [p("content", "body", "string", required=True, max_bytes=MAX_CONTENT_BYTES)],
    )
    call = build_call(op, {"content": content})
    assert json.loads(call.body or b"")["content"] == content

    ordinary = Operation("knowledge.create", "POST", "/knowledge", [p("content", "body", "string")])
    assert json.loads(build_call(ordinary, {"content": content}).body or b"")["content"] == content.strip()


MAX_CONTENT_BYTES = 800_000


@pytest.mark.parametrize("value", [True, 1.0, "1", 2**63, -(2**63) - 1])
def test_integer_rejects_non_integer_and_out_of_int64_values(value: object) -> None:
    op = Operation("things.get", "GET", "/things/:id", [p("id", "path", "integer", required=True)])
    with pytest.raises(ParamError, match="id: must be an integer"):
        build_call(op, {"id": value})


def test_integer_bounds_and_integer_list_validation() -> None:
    op = Operation(
        "things.list",
        "GET",
        "/things",
        [p("limit", "query", "integer", minimum=1, maximum=20), p("ids", "body", "integer_list", required=True)],
    )
    call = build_call(op, {"limit": 4, "ids": [1, 2]})
    assert call.uri.endswith("?limit=4")
    assert json.loads(call.body or b"") == {"ids": [1, 2]}
    with pytest.raises(ParamError, match="between 1 and 20"):
        build_call(op, {"limit": 21, "ids": [1]})
    with pytest.raises(ParamError, match="array of integers"):
        build_call(op, {"ids": [1, False]})


def test_string_validation_uses_utf8_bytes_enum_and_control_rules() -> None:
    op = Operation("things.list", "GET", "/things", [p("q", "query", "string", required=True, enum=["ok", "文"])])
    assert build_call(op, {"q": " 文 "}).uri == "/things?q=%E6%96%87"
    with pytest.raises(ParamError, match="must be one of"):
        build_call(op, {"q": "bad"})
    with pytest.raises(ParamError, match="control characters"):
        build_call(Operation("x", "GET", "/", [p("q", "query", "string")]), {"q": "a\x00b"})
    with pytest.raises(ParamError, match="is too long"):
        build_call(Operation("x", "GET", "/", [p("q", "query", "string", max_bytes=2)]), {"q": "文"})


def test_required_list_must_be_present_but_can_allow_empty() -> None:
    op = Operation("things.create", "POST", "/things", [p("tags", "body", "string_list", required=True, allow_empty=True)])
    assert json.loads(build_call(op, {"tags": []}).body or b"") == {"tags": []}
    with pytest.raises(ParamError, match="is required"):
        build_call(op, {})
    with pytest.raises(ParamError, match="empty items"):
        build_call(op, {"tags": [" "]})


def test_dotted_body_conflicts_are_reported() -> None:
    op = Operation(
        "things.create",
        "POST",
        "/things",
        [p("settings", "body", "string"), p("enabled", "body", "boolean", key="settings.enabled")],
    )
    with pytest.raises(ValueError, match="conflicts"):
        build_call(op, {"settings": "flat", "enabled": True})
