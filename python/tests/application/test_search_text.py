from rag_agentic.application.search_text import token_overlap_ratio, tokenize_simple


def test_tokenize_simple_filters_short_and_punctuation_only_tokens():
    assert tokenize_simple("Alpha, beta! x ?!") == {"alpha,", "beta!"}


def test_tokenize_simple_matches_go_per_rune_lowercase():
    # Go's strings.ToLower uses the simple, one-rune mapping. Python's full
    # lowercase expands U+0130 and applies final-sigma context across a word.
    assert tokenize_simple("İ") == set()
    assert tokenize_simple("ΟΣ") == {"οσ"}
    assert tokenize_simple("Οσ") == {"οσ"}
    assert tokenize_simple("alpha\x1cbeta") == {"alpha\x1cbeta"}
    assert tokenize_simple("\x1cAlpha\x1c") == {"\x1calpha\x1c"}


def test_tokenize_simple_uses_search_segmentation_for_han_text():
    tokens = tokenize_simple("退款政策")

    assert tokens
    assert token_overlap_ratio(tokens, tokens) == 1.0


def test_token_overlap_ratio_measures_coverage_of_smaller_token_set():
    query = {"refund", "seven", "days"}
    passage = query | {f"unrelated-{index}" for index in range(100)}

    assert token_overlap_ratio(query, passage) == 1.0
    assert token_overlap_ratio(query, {"refund", "other", "words", "extra"}) == 1 / 3
    assert token_overlap_ratio(set(), passage) == 0.0

