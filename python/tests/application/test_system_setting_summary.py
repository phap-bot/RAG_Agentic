from rag_agentic.application.system_setting_summary import summarize_system_settings


def test_summary_uses_registry_hides_secrets_and_invalid_values():
    rows = [
        None,
        {"key": "unknown.api_key", "value": "secret"},
        {"key": "auth.registration_mode", "value": "invite_only", "is_secret": True},
        {"key": "sandbox.docker_enabled", "value": False},
        {"key": "ssrf.whitelist", "value": ["example.com"]},
        {"key": "asynq.core_concurrency", "value": "invalid"},
        {"key": "asynq.core_concurrency", "value": 1.0},
    ]

    summaries = summarize_system_settings(rows)

    assert [item["key"] for item in summaries] == [
        "auth.registration_mode",
        "sandbox.docker_enabled",
        "ssrf.whitelist",
        "asynq.core_concurrency",
        "asynq.core_concurrency",
    ]
    assert summaries[0]["value_hidden"] is True
    assert "value_json" not in summaries[0]
    assert summaries[1]["value_json"] == "false"
    assert summaries[2]["value_json"] == '["example.com"]'
    assert summaries[3]["value_hidden"] is True
    assert summaries[4]["value_hidden"] is True
    assert summaries[3]["requires_restart"] is True


def test_summary_preserves_large_integer_and_json_escapes_html():
    rows = [
        {"key": "model.max_concurrency", "value": 9007199254740993},
        {"key": "gallery.policy", "value": "<tag>&\u2028"},
    ]

    summaries = summarize_system_settings(rows)

    assert summaries[0]["value_json"] == "9007199254740993"
    assert summaries[1]["value_json"] == '"\\u003ctag\\u003e\\u0026\\u2028"'


def test_summary_hides_values_over_4096_encoded_bytes_and_filters_exact_key():
    rows = [
        {"key": "gallery.policy", "value": "x" * 4095},
        {"key": "model.max_concurrency", "value": 8},
    ]

    all_rows = summarize_system_settings(rows)
    filtered = summarize_system_settings(rows, "model.max_concurrency")

    assert all_rows[0]["value_hidden"] is True
    assert "value_json" not in all_rows[0]
    assert len(filtered) == 1
    assert filtered[0]["key"] == "model.max_concurrency"
    assert filtered[0]["value_json"] == "8"
