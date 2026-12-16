import json

import pytest

from rag_agentic.operations import Field, Result, project_response


def test_project_keeps_declared_fields_meta_and_nested_allowlisted_values_only():
    result = Result(
        root="data",
        fields=[
            Field("id", as_name="knowledge_id"),
            Field("title"),
            Field("status.parse", as_name="parse_status"),
            Field("tags", items=[
                Field("id", as_name="tag_id"),
                Field("seq_id", as_name="tag_seq_id"),
                Field("name"),
            ]),
            Field("metadata", map_key="public_label", as_name="label"),
        ],
        meta=[Field("total"), Field("page"), Field("page_size")],
    )
    body = {
        "success": True,
        "total": 3,
        "page": 1,
        "page_size": 2,
        "data": {
            "id": "k1",
            "title": "Handbook",
            "status": {"parse": "completed", "internal": "hidden"},
            "tags": [{"id": "t1", "seq_id": 7, "name": "Ops", "tenant_id": 99}],
            "metadata": {"public_label": "safe", "secret": "hidden"},
            "tenant_id": 99,
            "file_path": "private://document",
        },
    }

    projected = project_response(json.dumps(body), result)

    assert projected.to_wire() == {
        "data": {
            "knowledge_id": "k1",
            "title": "Handbook",
            "parse_status": "completed",
            "tags": [{"tag_id": "t1", "tag_seq_id": 7, "name": "Ops"}],
            "label": "safe",
        },
        "meta": {"total": 3, "page": 1, "page_size": 2},
    }
    assert projected.label("title") == "Handbook"
    assert projected.label("tenant_id") == ""


def test_project_truncates_unicode_fields_lists_and_nested_objects():
    body = {
        "data": {
            "description": "文" * 2_005,
            "labels": ["x" * 2_001, "ok", 12, True, None, {"hidden": "value"}],
            "rows": [{"name": "r"}] * 101,
            "hidden_object": {"secret": "value"},
        },
    }
    result = Result(root="data", fields=[
        Field("description"),
        Field("labels"),
        Field("rows", items=[Field("name")]),
        Field("hidden_object"),
    ])

    projected = project_response(json.dumps(body, ensure_ascii=False), result)

    assert projected.truncated is True
    assert len(projected.data["description"]) == 2_001
    assert projected.data["description"].endswith("…")
    assert projected.data["labels"] == ["x" * 2_000 + "…", "ok", 12, True]
    assert len(projected.data["rows"]) == 100
    assert "hidden_object" not in projected.data


def test_project_caps_top_level_list_and_drops_non_object_items_in_order():
    result = Result(root="data", list_result=True, max_items=2, fields=[Field("name")])
    projected = project_response('{"data":[{"name":"a"},null,{"name":"c"}]}', result)
    assert projected.data == [{"name": "a"}]
    assert projected.truncated is True


def test_project_missing_root_returns_an_empty_shape_and_keeps_meta():
    object_result = project_response('{"total":0}', Result(root="data", meta=[Field("total")]))
    list_result = project_response('{"total":0}', Result(root="data", list_result=True, meta=[Field("total")]))
    assert object_result.to_wire() == {"data": {}, "meta": {"total": 0}}
    assert list_result.to_wire() == {"data": [], "meta": {"total": 0}}


@pytest.mark.parametrize(
    ("body", "result", "message"),
    [
        ('not json', Result(), "response is not JSON"),
        ('{"data":[]}', Result(root="data"), "is not an object"),
        ('{"data":{}}', Result(root="data", list_result=True), "is not a list"),
        ('{"x":NaN}', Result(), "response is not JSON"),
    ],
)
def test_project_reports_invalid_json_and_shape_mismatches(body, result, message):
    with pytest.raises(ValueError, match=message):
        project_response(body, result)


def test_project_decodes_only_first_json_value_like_go_decoder():
    projected = project_response('{"data":{"name":"ok"}} trailing', Result(root="data", fields=[Field("name")]))
    assert projected.data == {"name": "ok"}
