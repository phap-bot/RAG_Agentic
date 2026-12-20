import pytest

from rag_agentic.models.embedding_contracts import (
    BatchLimits,
    EmbeddingAPI,
    EmbeddingBatch,
    EmbeddingImage,
    EmbeddingsSettings,
    EmbedInputType,
    place_embeddings,
    split_batches,
)


def test_embedding_protocol_identifiers_are_typed_and_known():
    assert EmbeddingAPI.OPENAI.known()
    assert EmbeddingAPI.DASHSCOPE.known()
    assert EmbeddingAPI.ARK.known()
    assert EmbeddingAPI.GOOGLE.known()
    assert not EmbeddingAPI("vendor-private").known()
    assert EmbedInputType.QUERY == "query"


def test_default_embedding_settings_are_minimal_with_legacy_timeout():
    settings = EmbeddingsSettings.default()

    assert settings.request_timeout_seconds == 60
    assert settings.batch_limits() == BatchLimits()
    assert settings.openai_image_format() == ""
    assert settings.input_type_value(EmbedInputType.DOCUMENT) == ""


def test_embedding_settings_map_input_kind_and_image_format():
    settings = EmbeddingsSettings(
        input_type_field="task",
        input_type_values={"document": "retrieval.passage", "query": "retrieval.query"},
        image_field="image",
    )

    assert settings.input_type_value(EmbedInputType.DOCUMENT) == "retrieval.passage"
    assert settings.input_type_value(EmbedInputType.QUERY) == "retrieval.query"
    assert settings.openai_image_format() == "object"
    assert (
        EmbeddingsSettings(image_format="messages").openai_image_format() == "messages"
    )
    assert (
        EmbeddingImage(b"image", "image/png").data_uri()
        == "data:image/png;base64,aW1hZ2U="
    )


def test_message_batch_limits_match_server_batch_capability():
    settings = EmbeddingsSettings(
        max_batch_size=12,
        max_image_batch_size=7,
        text_as_messages=True,
        image_format="messages",
    )

    assert settings.batch_limits() == BatchLimits(max_items=1)
    assert settings.image_batch_limit() == 1

    settings.batch_messages = True
    assert settings.batch_limits() == BatchLimits(max_items=12)
    assert settings.image_batch_limit() == 7


def test_split_batches_obeys_item_and_total_character_limits_in_order():
    batches = split_batches(
        ["ab", "cd", "e", "f"],
        fixed_runes=1,
        limits=BatchLimits(max_items=3, max_item_runes=2, max_total_runes=5),
    )

    assert [(batch.start, batch.items) for batch in batches] == [
        (0, ["ab", "cd"]),
        (2, ["e", "f"]),
    ]


@pytest.mark.parametrize(
    ("items", "fixed", "limits", "message"),
    [
        (["long"], 0, BatchLimits(max_item_runes=3), "document at index 0"),
        (["ab"], 4, BatchLimits(max_total_runes=4), "query is 4 characters"),
        (["ab"], 2, BatchLimits(max_total_runes=3), "document at index 0"),
    ],
)
def test_split_batches_rejects_inputs_that_exceed_vendor_limits(
    items, fixed, limits, message
):
    with pytest.raises(ValueError, match=message):
        split_batches(items, fixed_runes=fixed, limits=limits)


def test_split_batches_counts_unicode_code_points_and_keeps_empty_input_empty():
    assert split_batches(["猫", "鳥"], limits=BatchLimits(max_total_runes=1)) == [
        EmbeddingBatch(0, ["猫"]),
        EmbeddingBatch(1, ["鳥"]),
    ]
    assert split_batches([], limits=BatchLimits(max_items=1)) == []


def test_place_embeddings_orders_indices_and_rebases_merged_gateway_indices():
    assert place_embeddings(
        2,
        [(8, [8.0]), (7, [7.0])],
    ) == [[7.0], [8.0]]
    assert place_embeddings(2, [(None, [1.0]), (None, [2.0])]) == [[1.0], [2.0]]


@pytest.mark.parametrize(
    ("want", "items", "message"),
    [
        (2, [(0, [1.0]), (0, [2.0])], "returned twice"),
        (2, [(0, [1.0])], "no embedding returned for input 1"),
        (2, [(4, [1.0])], "out of range"),
        (1, [(0, [])], "no embedding returned for input 0"),
    ],
)
def test_place_embeddings_rejects_duplicates_gaps_and_invalid_counts(
    want, items, message
):
    with pytest.raises(ValueError, match=message):
        place_embeddings(want, items)
