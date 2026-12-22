import math

from rag_agentic.application.memory_embeddings import (
    MEMORY_TOPIC_MAX_RUNES,
    cosine_similarity,
    decode_embedding,
    embeddable_text,
    encode_embedding,
    sanitize_memory_topic,
    usable_embedding,
)


def test_memory_topic_sanitizing_collapses_controls_and_caps_codepoints():
    assert sanitize_memory_topic("  database\n engine\x00  ") == "database engine"
    assert sanitize_memory_topic("界" * (MEMORY_TOPIC_MAX_RUNES + 2)) == "界" * MEMORY_TOPIC_MAX_RUNES


def test_embedding_binary_codec_matches_little_endian_float32_and_ignores_tail():
    encoded = encode_embedding((0.5, -0.25, 0.125))
    assert encoded == bytes.fromhex("0000003f000080be0000003e")
    assert decode_embedding(encoded + b"x") == (0.5, -0.25, 0.125)
    assert decode_embedding(b"\x00\x00\x00") == ()
    assert encode_embedding(()) == b""


def test_embedding_validation_and_cosine_similarity_guard_bad_vectors():
    assert usable_embedding((1.0, -2.0))
    assert not usable_embedding(())
    assert not usable_embedding((0.0, 0.0))
    assert not usable_embedding((math.inf, 1.0))
    assert cosine_similarity((1.0, 0.0), (0.5, 0.0)) == 1.0
    assert cosine_similarity((1.0,), (1.0, 2.0)) == 0.0
    assert cosine_similarity((0.0,), (1.0,)) == 0.0


def test_embedding_text_joins_topic_content_and_unique_aliases():
    assert embeddable_text("PostgreSQL 17", "production database", [
        "database", "production database", "database", "other topic\n",
    ]) == "production database：PostgreSQL 17；database；other topic"
    assert embeddable_text("same", "same") == "same"
    assert embeddable_text("", "") == ""
