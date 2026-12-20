from rag_agentic.application.model_governance import ModelUsageEstimate, Price


def test_token_cost_prices_cache_subsets_and_uncategorized_tokens():
    price = Price("USD", input=1.0, output=2.0, cache_read=2.0, cache_write=3.0)
    usage = ModelUsageEstimate(
        input_tokens=100,
        output_tokens=20,
        total_tokens=140,
        cache_read_tokens=20,
        cache_write_tokens=10,
    )

    assert price.cost_micros(usage) == 220


def test_reservation_prices_input_tokens_at_highest_cache_rate():
    price = Price("USD", input=1.0, output=2.0, cache_read=2.0, cache_write=3.0)
    usage = ModelUsageEstimate(
        input_tokens=100,
        output_tokens=20,
        total_tokens=140,
        cache_read_tokens=20,
        cache_write_tokens=10,
    )

    assert price.cost_micros(usage, reserve=True) == 380


def test_missing_cache_rates_fall_back_to_input_rate():
    price = Price("USD", input=0.5, output=1.0)
    usage = ModelUsageEstimate(
        input_tokens=10,
        output_tokens=10,
        total_tokens=20,
        cache_read_tokens=4,
        cache_write_tokens=2,
    )

    assert price.cost_micros(usage) == 15


def test_flat_price_is_rounded_up_to_currency_micros():
    assert Price("USD", per_call=0.0000001).cost_micros(ModelUsageEstimate()) == 1
