
import pandas as pd
import pytest

from data_engine.cleaning_intelligence import (
    generate_cleaning_priority_report,
    _classify_priority
)


def test_priority_report_detects_missing_values():
    df = pd.DataFrame({
        "Age": [20, 25, None, 30, 35]
    })

    result = generate_cleaning_priority_report(df)

    assert result["has_issues"] is True
    assert result["total_recommendations"] > 0
    assert result["recommendations"][0]["issue_type"] == "missing_values"


def test_priority_report_detects_duplicate_rows():
    df = pd.DataFrame({
        "Name": ["A", "B", "B"],
        "Age": [20, 25, 25]
    })

    result = generate_cleaning_priority_report(df)

    duplicate_issue = next(
        item for item in result["recommendations"]
        if item["issue_type"] == "duplicate_rows"
    )

    assert duplicate_issue["affected_count"] == 1


def test_priority_report_detects_data_type_issue():
    df = pd.DataFrame({
        "Sales": ["100", "200", "300", "400"]
    })

    result = generate_cleaning_priority_report(df)

    type_issue = next(
        item for item in result["recommendations"]
        if item["issue_type"] == "data_type"
    )

    assert type_issue["affected_count"] == 4


def test_priority_report_detects_outliers():
    df = pd.DataFrame({
        "Sales": [10, 11, 12, 13, 14, 15, 1000]
    })

    result = generate_cleaning_priority_report(df)

    outlier_issue = next(
        item for item in result["recommendations"]
        if item["issue_type"] == "potential_outliers"
    )

    assert outlier_issue["affected_count"] >= 1


@pytest.mark.parametrize(
    "score, expected",
    [
        (90, "Critical"),
        (70, "High"),
        (45, "Medium"),
        (20, "Low")
    ]
)
def test_priority_classification(score, expected):
    assert _classify_priority(score) == expected


def test_recommendations_are_sorted_by_priority():
    df = pd.DataFrame({
        "Age": [20, None, 30, 40, 50, 60],
        "Sales": [10, 11, 12, 13, 14, 1000]
    })

    result = generate_cleaning_priority_report(df)

    scores = [
        item["priority_score"]
        for item in result["recommendations"]
    ]

    assert scores == sorted(scores, reverse=True)


def test_original_dataframe_is_not_modified():
    df = pd.DataFrame({
        "Age": [20, None, 30],
        "Sales": [10, 20, 30]
    })

    original = df.copy(deep=True)

    generate_cleaning_priority_report(df)

    pd.testing.assert_frame_equal(df, original)


def test_empty_dataframe_raises_error():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        generate_cleaning_priority_report(df)


def test_invalid_input_raises_error():
    with pytest.raises(TypeError):
        generate_cleaning_priority_report([1, 2, 3])


def test_existing_recommendation_fields_are_preserved():
    df = pd.DataFrame({
        "Age": [20, None, 30]
    })

    result = generate_cleaning_priority_report(df)

    recommendation = result["recommendations"][0]

    assert "issue_type" in recommendation
    assert "severity" in recommendation
    assert "description" in recommendation
    assert "suggested_action" in recommendation
    assert "reason" in recommendation
    assert "priority_score" in recommendation


import pandas as pd
import pytest

from data_engine.cleaning_intelligence import (
    select_cleaning_strategy,
    generate_cleaning_strategy_report
)


def test_numeric_symmetric_data_selects_mean():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40, None, 50]
    })

    result = select_cleaning_strategy(
        df,
        {"issue_type": "missing_values", "column": "Sales"}
    )

    assert result["strategy"] == "fill_mean"
    assert result["parameters"]["strategy"] == "fill_mean"
    assert result["status"] == "ready_for_preview"


def test_skewed_numeric_data_selects_median():
    df = pd.DataFrame({
        "Sales": [10, 11, 12, 13, 1000, None]
    })

    result = select_cleaning_strategy(
        df,
        {"issue_type": "missing_values", "column": "Sales"}
    )

    assert result["strategy"] == "fill_median"


def test_categorical_data_selects_mode():
    df = pd.DataFrame({
        "Region": ["North", "South", "North", None, "North"]
    })

    result = select_cleaning_strategy(
        df,
        {"issue_type": "missing_values", "column": "Region"}
    )

    assert result["strategy"] == "mode_imputation"
    assert result["parameters"]["strategy"] == "fill_value"
    assert result["parameters"]["value"] == "North"


def test_entirely_missing_column_requires_manual_review():
    df = pd.DataFrame({
        "Sales": [None, None, None]
    })

    result = select_cleaning_strategy(
        df,
        {"issue_type": "missing_values", "column": "Sales"}
    )

    assert result["status"] == "manual_review"
    assert result["action"] is None


def test_duplicate_strategy_uses_supported_action():
    df = pd.DataFrame({
        "Product": ["Laptop", "Laptop", "Mobile"]
    })

    result = select_cleaning_strategy(
        df,
        {"issue_type": "duplicate_rows", "column": None}
    )

    assert result["action"] == "remove_duplicates"
    assert result["parameters"]["keep"] == "first"


def test_type_conversion_selects_supported_action():
    df = pd.DataFrame({
        "Quantity": ["10", "20", "30"]
    })

    result = select_cleaning_strategy(
        df,
        {"issue_type": "data_type", "column": "Quantity"}
    )

    assert result["action"] == "convert_column_type"
    assert result["parameters"]["target_type"] == "integer"


def test_outliers_require_manual_review():
    df = pd.DataFrame({
        "Sales": [10, 12, 11, 13, 1000]
    })

    result = select_cleaning_strategy(
        df,
        {
            "issue_type": "potential_outliers",
            "column": "Sales"
        }
    )

    assert result["status"] == "manual_review"
    assert result["action"] is None


def test_strategy_report_contains_status_counts():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40, 1000],
        "Region": ["North", "South", None, "North", "South"]
    })

    result = generate_cleaning_strategy_report(df)

    assert (
        result["ready_for_preview"]
        + result["manual_review_required"]
        == result["total_recommendations"]
    )


def test_strategy_selection_does_not_modify_original_data():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40]
    })

    original = df.copy(deep=True)

    select_cleaning_strategy(
        df,
        {"issue_type": "missing_values", "column": "Sales"}
    )

    pd.testing.assert_frame_equal(df, original)


def test_strategy_report_preserves_priority_scores():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40]
    })

    result = generate_cleaning_strategy_report(df)

    recommendation = result["recommendations"][0]

    assert "priority_score" in recommendation
    assert "priority" in recommendation
    assert "strategy" in recommendation
