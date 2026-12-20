import pytest

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.rerank_contracts import RerankSettings
from rag_agentic.models.protocols.tei_rerank_client import TeiRerankClient


def _client(base_url="https://tei.example/v1"):
    return TeiRerankClient(
        Endpoint(base_url=base_url, model="server-model"),
        RerankSettings(
            extra_body={
                "query": "override",
                "texts": ["override"],
                "raw_scores": True,
                "truncate": False,
                "truncation_direction": "Left",
            }
        ),
    )


def test_tei_request_is_native_and_extra_body_cannot_replace_owned_fields():
    assert _client().build_request_body("q", ["a", "b"]) == {
        "query": "q",
        "texts": ["a", "b"],
        "raw_scores": False,
        "truncate": False,
        "truncation_direction": "Left",
    }


def test_path_defaults_to_rerank_and_does_not_duplicate_full_endpoint():
    assert _client().url() == "https://tei.example/v1/rerank"
    assert _client("https://tei.example/rerank/").url() == "https://tei.example/rerank"


def test_response_is_bare_array_and_indices_are_preserved(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **kwargs: (
            [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]
            if kwargs.get("allow_array_response")
            else None
        ),
    )

    results = client.rerank("q", ["a", "b"])

    assert [(item.index, item.score) for item in results] == [(1, 0.9), (0, 0.2)]


def test_null_text_matches_go_zero_value(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: [
            {"index": 0, "score": 0.5, "text": None}
        ],
    )

    result = client.rerank("q", ["a"])[0]

    assert (result.index, result.score, result.text) == (0, 0.5, "")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([{"index": 0}], "score is missing"),
        ([{"score": 0.5}], "index is missing"),
        ([{"index": 2, "score": 0.5}], "out of range"),
        ([], "0 ranks for 1"),
    ],
)
def test_tei_rejects_invalid_or_short_responses(monkeypatch, payload, message):
    client = _client()
    monkeypatch.setattr(
        client.endpoint,
        "post_json_with_retry",
        lambda *_args, **_kwargs: payload,
    )

    with pytest.raises(ValueError, match=message):
        client.rerank("q", ["a"])
