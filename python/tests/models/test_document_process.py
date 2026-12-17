import json

import pytest

from rag_agentic.models.document_process import DocumentProcessPayload


def test_task_payload_encoding_matches_go_field_names_and_omitempty():
    payload = DocumentProcessPayload(
        request_id="req-1",
        tenant_id=7,
        knowledge_id="knowledge-1",
        knowledge_base_id="kb-1",
        file_path="objects/doc.pdf",
        file_name="doc.pdf",
        file_type="pdf",
        file_url="https://files.example/doc.pdf",
        url="https://example.com/article",
        passages=("first", "second"),
        enable_multimodel=True,
        enable_question_generation=True,
        question_count=4,
        language="vi-VN",
        attempt=3,
        lf_trace_id="trace-1",
        lf_parent_obs_id="parent-1",
        lf_traceparent="00-trace-span-01",
        lf_user_id="tenant-7",
        lf_session_id="session-1",
    )

    assert json.loads(payload.to_json()) == {
        "request_id": "req-1",
        "tenant_id": 7,
        "knowledge_id": "knowledge-1",
        "knowledge_base_id": "kb-1",
        "file_path": "objects/doc.pdf",
        "file_name": "doc.pdf",
        "file_type": "pdf",
        "url": "https://example.com/article",
        "file_url": "https://files.example/doc.pdf",
        "passages": ["first", "second"],
        "enable_multimodel": True,
        "enable_question_generation": True,
        "question_count": 4,
        "language": "vi-VN",
        "attempt": 3,
        "lf_trace_id": "trace-1",
        "lf_parent_obs_id": "parent-1",
        "lf_traceparent": "00-trace-span-01",
        "lf_user_id": "tenant-7",
        "lf_session_id": "session-1",
    }
    assert DocumentProcessPayload.from_json(payload.to_json()) == payload


def test_zero_value_encoding_keeps_non_omitempty_fields():
    assert json.loads(DocumentProcessPayload().to_json()) == {
        "request_id": "",
        "tenant_id": 0,
        "knowledge_id": "",
        "knowledge_base_id": "",
        "enable_multimodel": False,
        "enable_question_generation": False,
    }


def test_task_payload_decoding_uses_go_zero_values_and_ignores_unknown_fields():
    payload = DocumentProcessPayload.from_json(
        b'{"tenant_id":7,"knowledge_id":"k","unknown":"ignored",'
        b'"enable_multimodel":true,"passages":[],"attempt":2}'
    )

    assert payload.tenant_id == 7
    assert payload.knowledge_id == "k"
    assert payload.knowledge_base_id == ""
    assert payload.enable_multimodel is True
    assert payload.passages == ()
    assert payload.attempt == 2
    assert payload.request_id == ""


def test_null_fields_and_null_struct_preserve_go_zero_value_behavior():
    payload = DocumentProcessPayload.from_json(
        '{"request_id":null,"tenant_id":null,"passages":null,'
        '"enable_question_generation":null}'
    )
    assert payload == DocumentProcessPayload()
    assert DocumentProcessPayload.from_json("null") == DocumentProcessPayload()


@pytest.mark.parametrize(
    "raw",
    [
        "not-json",
        "[]",
        '{"tenant_id":true}',
        '{"tenant_id":-1}',
        '{"tenant_id":18446744073709551616}',
        '{"attempt":1.0}',
        '{"attempt":NaN}',
        '{"enable_multimodel":1}',
        '{"passages":["one",2]}',
        '{"file_name":false}',
    ],
)
def test_invalid_wire_values_are_rejected(raw):
    with pytest.raises(ValueError, match="invalid document process payload"):
        DocumentProcessPayload.from_json(raw)


def test_go_style_case_insensitive_field_matching():
    payload = DocumentProcessPayload.from_json(
        '{"TENANT_ID":7,"Knowledge_ID":"k","Enable_Multimodel":true}'
    )

    assert payload.tenant_id == 7
    assert payload.knowledge_id == "k"
    assert payload.enable_multimodel


def test_last_case_insensitive_field_wins_like_go_json_unmarshal():
    payload = DocumentProcessPayload.from_json(
        '{"tenant_id":2,"TENANT_ID":3}'
    )

    assert payload.tenant_id == 3


def test_json_strings_match_go_surrogate_and_invalid_utf8_handling():
    escaped = DocumentProcessPayload.from_json(
        r'{"file_name":"\ud83d\ude00|\ud800"}'
    )
    invalid_utf8 = DocumentProcessPayload.from_json(b'{"file_name":"\xff"}')

    assert escaped.file_name == "😀|\ufffd"
    assert invalid_utf8.file_name == "\ufffd"


def test_encoding_uses_go_field_order_and_html_escaping():
    payload = DocumentProcessPayload(
        lf_trace_id="trace",
        request_id="request",
        file_name="<doc&name>",
    )

    encoded = payload.to_json()
    assert encoded.startswith(b'{"lf_trace_id":"trace","request_id":"request"')
    assert b"\\u003cdoc\\u0026name\\u003e" in encoded
