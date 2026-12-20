from __future__ import annotations

import pytest

from rag_agentic.agent.data_analysis_consistency import (
    check_query_result_consistency,
)


def test_warns_when_grand_total_disagrees_with_detail_sum() -> None:
    rows = [
        {"地区": "华东", "销售额": "100", "单价": "10"},
        {"地区": "华南", "销售额": "200", "单价": "12"},
        {"地区": "合计", "销售额": "450", "单价": "11"},
    ]
    warnings = check_query_result_consistency(
        'SELECT "地区", "销售额", "单价" FROM dataset', rows
    )
    assert len(warnings) == 1
    assert 'Column "销售额"' in warnings[0]
    assert "sum of detail rows (300)" in warnings[0]
    assert 'does not match the "合计" row (450)' in warnings[0]
    assert 'Column "单价"' not in warnings[0]


def test_matching_total_and_non_additive_columns_do_not_warn() -> None:
    rows = [
        {"地区": "华东", "销售额": "100", "单价": "10"},
        {"地区": "华南", "销售额": "200", "单价": "12"},
        {"地区": "总计", "销售额": "300", "单价": "11"},
    ]
    assert check_query_result_consistency("SELECT * FROM dataset", rows) == []


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["0.50", "0.35"], "0.85 (expected ~1.00"),
        (["50%", "35%"], "85% (expected ~100%"),
        (["50", "35"], "85 (expected ~100"),
    ],
)
def test_warns_when_share_sum_is_incomplete(values: list[str], expected: str) -> None:
    rows = [{"地区": "华东", "占比": values[0]}, {"地区": "华南", "占比": values[1]}]
    warnings = check_query_result_consistency("SELECT * FROM dataset", rows)
    assert len(warnings) == 1
    assert 'Column "占比"' in warnings[0]
    assert expected in warnings[0]


def test_filtered_or_limited_query_skips_share_warning() -> None:
    rows = [
        {"地区": "华东", "占比": "0.50"},
        {"地区": "华南", "占比": "0.35"},
    ]
    assert (
        check_query_result_consistency(
            "SELECT * FROM dataset WHERE \"地区\" <> '华北'", rows
        )
        == []
    )
    assert check_query_result_consistency("SELECT * FROM dataset LIMIT 1", rows) == []
    assert check_query_result_consistency("SELECT * FROM dataset OFFSET 1", rows) == []


def test_valid_share_and_rate_columns_do_not_warn() -> None:
    rows = [
        {"地区": "华东", "占比": "0.50", "同比增长率": "0.15", "weight": "12.5"},
        {"地区": "华南", "占比": "0.35", "同比增长率": "0.20", "weight": "8.3"},
        {"地区": "华北", "占比": "0.15", "同比增长率": "0.10", "weight": "4.2"},
    ]
    assert check_query_result_consistency("SELECT * FROM dataset", rows) == []


def test_skips_missing_mixed_negative_or_zero_share_values() -> None:
    assert (
        check_query_result_consistency(
            "SELECT * FROM dataset",
            [{"share": "0.3"}, {"share": "-0.1"}],
        )
        == []
    )
    assert (
        check_query_result_consistency(
            "SELECT * FROM dataset",
            [{"share": "0.3"}, {"share": "30%"}],
        )
        == []
    )
    assert (
        check_query_result_consistency(
            "SELECT * FROM dataset",
            [{"share": "0"}, {"share": "0"}],
        )
        == []
    )


def test_excel_sheet_name_is_not_treated_as_a_grand_total_label() -> None:
    rows = [
        {"__sheet_name": "Sheet 1", "amount": "10"},
        {"__sheet_name": "Sheet 2", "amount": "20"},
        {"__sheet_name": "总计", "amount": "40"},
    ]
    assert check_query_result_consistency("SELECT * FROM dataset", rows) == []
