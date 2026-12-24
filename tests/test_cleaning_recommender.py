
import pandas as pd
import pytest

from data_engine.cleaning_recommender import (
    generate_cleaning_recommendations
)


# 1. Recommend handling missing values.
def test_recommend_missing_value_handling():

    df = pd.DataFrame({
        "Sales": [100, None, 300, 400]
    })

    result = generate_cleaning_recommendations(df)

    recommendation = result["recommendations"][0]

    assert recommendation["issue_type"] == "missing_values"
    assert recommendation["column"] == "Sales"
    assert recommendation["severity"] == "medium"


# 2. Identify an entirely missing column.
def test_recommendation_for_entirely_missing_column():

    df = pd.DataFrame({
        "Sales": [None, None, None]
    })

    result = generate_cleaning_recommendations(df)

    recommendation = result["recommendations"][0]

    assert recommendation["severity"] == "high"
    assert "entire column" in recommendation["description"]


# 3. Recommend reviewing duplicate rows.
def test_recommend_duplicate_removal():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [100, 200, 100]
    })

    result = generate_cleaning_recommendations(df)

    duplicate_recommendations = [
        item for item in result["recommendations"]
        if item["issue_type"] == "duplicate_rows"
    ]

    assert len(duplicate_recommendations) == 1
    assert "1 duplicate row" in duplicate_recommendations[0]["description"]


# 4. Recommend correcting numeric values stored as strings.
def test_recommend_numeric_type_conversion():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    result = generate_cleaning_recommendations(df)

    type_recommendations = [
        item for item in result["recommendations"]
        if item["issue_type"] == "data_type"
    ]

    assert len(type_recommendations) == 1
    assert type_recommendations[0]["column"] == "Sales"
    assert "integer" in type_recommendations[0]["suggested_action"]


# 5. Recommend reviewing boolean values stored as strings.
def test_recommend_boolean_type_conversion():

    df = pd.DataFrame({
        "Active": ["yes", "no", "yes"]
    })

    result = generate_cleaning_recommendations(df)

    type_recommendations = [
        item for item in result["recommendations"]
        if item["issue_type"] == "data_type"
    ]

    assert len(type_recommendations) == 1
    assert "boolean" in type_recommendations[0]["suggested_action"]


# 6. Recommend inspecting potential outliers.
def test_recommend_outlier_inspection():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108, 5000]
    })

    result = generate_cleaning_recommendations(df)

    outlier_recommendations = [
        item for item in result["recommendations"]
        if item["issue_type"] == "potential_outliers"
    ]

    assert len(outlier_recommendations) == 1
    assert outlier_recommendations[0]["column"] == "Sales"


# 7. Return no recommendations for a clean dataset.
def test_no_recommendations_for_clean_dataset():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet", "Monitor"],
        "Sales": [100, 110, 105, 120]
    })

    result = generate_cleaning_recommendations(df)

    assert result["has_issues"] is False
    assert result["total_recommendations"] == 0
    assert result["recommendations"] == []


# 8. Summarize issue categories.
def test_issue_counts_summary():

    df = pd.DataFrame({
        "Sales": [100, None, 300, 100],
    })

    result = generate_cleaning_recommendations(df)

    assert result["issue_counts"]["missing_values"] == 1
    assert result["issue_counts"]["duplicate_rows"] == 1


# 9. Preserve the original dataset.
def test_original_dataframe_remains_unchanged():

    df = pd.DataFrame({
        "Sales": [100, None, 300, 5000]
    })

    original_df = df.copy()

    generate_cleaning_recommendations(df)

    pd.testing.assert_frame_equal(df, original_df)


# 10. Reject duplicate column names.
def test_reject_duplicate_column_names():

    df = pd.DataFrame(
        [[100, 200], [300, 400]],
        columns=["Sales", "Sales"]
    )

    with pytest.raises(
        ValueError,
        match="duplicate column names"
    ):
        generate_cleaning_recommendations(df)


import pandas as pd
import pytest

from data_engine.cleaning_pipeline import DataCleaningPipeline


def test_get_cleaning_strategy_report():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40, 50]
    })

    pipeline = DataCleaningPipeline(df)

    report = pipeline.get_cleaning_strategy_report()

    assert report["total_recommendations"] > 0
    assert "recommendations" in report
    assert "ready_for_preview" in report
    assert "manual_review_required" in report


def test_preview_recommended_cleaning():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40, 50]
    })

    pipeline = DataCleaningPipeline(df)

    recommendation = {
        "action": "handle_missing_values",
        "parameters": {
            "column": "Sales",
            "strategy": "fill_median"
        },
        "status": "ready_for_preview"
    }

    preview = pipeline.preview_recommended_cleaning(
        recommendation
    )

    assert preview["preview_data"]["Sales"].isna().sum() == 0
    assert pipeline.get_current_data()["Sales"].isna().sum() == 1


def test_apply_recommended_cleaning():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40, 50]
    })

    pipeline = DataCleaningPipeline(df)

    recommendation = {
        "action": "handle_missing_values",
        "parameters": {
            "column": "Sales",
            "strategy": "fill_median"
        },
        "status": "ready_for_preview"
    }

    result = pipeline.apply_recommended_cleaning(
        recommendation,
        approved=True
    )

    assert result["cleaned_data"]["Sales"].isna().sum() == 0
    assert len(pipeline.get_cleaning_history()) == 1
    assert len(pipeline.get_versions()) == 2


def test_reject_unapproved_recommended_cleaning():
    df = pd.DataFrame({
        "Sales": [10, None, 30]
    })

    pipeline = DataCleaningPipeline(df)

    recommendation = {
        "action": "handle_missing_values",
        "parameters": {
            "column": "Sales",
            "strategy": "fill_median"
        },
        "status": "ready_for_preview"
    }

    with pytest.raises(ValueError):
        pipeline.apply_recommended_cleaning(
            recommendation,
            approved=False
        )

    assert pipeline.get_current_data()["Sales"].isna().sum() == 1
    assert len(pipeline.get_cleaning_history()) == 0
    assert len(pipeline.get_versions()) == 1


def test_reject_manual_review_recommendation():
    df = pd.DataFrame({
        "Sales": [10, 20, 1000]
    })

    pipeline = DataCleaningPipeline(df)

    recommendation = {
        "action": None,
        "parameters": {},
        "status": "manual_review"
    }

    with pytest.raises(ValueError):
        pipeline.preview_recommended_cleaning(
            recommendation
        )

    with pytest.raises(ValueError):
        pipeline.apply_recommended_cleaning(
            recommendation,
            approved=True
        )


def test_original_dataframe_remains_unchanged_after_execution():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40]
    })

    original = df.copy(deep=True)

    pipeline = DataCleaningPipeline(df)

    recommendation = {
        "action": "handle_missing_values",
        "parameters": {
            "column": "Sales",
            "strategy": "fill_median"
        },
        "status": "ready_for_preview"
    }

    pipeline.apply_recommended_cleaning(
        recommendation,
        approved=True
    )

    pd.testing.assert_frame_equal(df, original)
