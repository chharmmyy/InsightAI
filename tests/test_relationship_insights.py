
import pandas as pd
import pytest

from data_engine.relationship_analyzer import (
    generate_relationship_insights,
)


@pytest.fixture
def relationship_data():
    return pd.DataFrame({
        "Sales": [10, 20, 30, 40, 50, 60, 70, 80],
        "Quantity": [1, 2, 3, 4, 5, 6, 7, 8],
        "Region": [
            "North", "North", "South", "South",
            "East", "East", "West", "West",
        ],
        "Segment": [
            "Retail", "Retail", "Retail", "Retail",
            "Corporate", "Corporate", "Corporate", "Corporate",
        ],
    })


def test_generates_all_three_relationship_types(relationship_data):
    result = generate_relationship_insights(relationship_data)

    types = {
        insight["relationship_type"]
        for insight in result["insights"]
    }

    assert "numerical_numerical" in types
    assert "categorical_numerical" in types
    assert "categorical_categorical" in types


def test_generates_numerical_correlation_insight(relationship_data):
    result = generate_relationship_insights(relationship_data)

    numerical_insights = [
        item for item in result["insights"]
        if item["relationship_type"] == "numerical_numerical"
    ]

    assert len(numerical_insights) == 1

    insight = numerical_insights[0]

    assert "Sales" in insight["title"]
    assert "Quantity" in insight["title"]
    assert insight["evidence"]["pearson_correlation"] == pytest.approx(1.0)
    assert "causation" in insight["caution"].lower()


def test_generates_categorical_numeric_insights(relationship_data):
    result = generate_relationship_insights(relationship_data)

    insights = [
        item for item in result["insights"]
        if item["relationship_type"] == "categorical_numerical"
    ]

    assert len(insights) == 4

    for insight in insights:
        assert "highest_mean_category" in insight["evidence"]
        assert "lowest_mean_category" in insight["evidence"]
        assert "mean_difference" in insight["evidence"]
        assert "significance" in insight["caution"].lower()


def test_generates_categorical_association_insight(relationship_data):
    result = generate_relationship_insights(relationship_data)

    insights = [
        item for item in result["insights"]
        if item["relationship_type"] == "categorical_categorical"
    ]

    assert len(insights) == 1

    evidence = insights[0]["evidence"]

    assert "p_value" in evidence
    assert "cramers_v" in evidence
    assert "chi_square" in evidence


def test_summary_counts_match_generated_insights(relationship_data):
    result = generate_relationship_insights(relationship_data)

    summary = result["summary"]

    assert summary["total_insights"] == len(result["insights"])

    assert summary["total_insights"] == (
        summary["numerical_insights"]
        + summary["categorical_numeric_insights"]
        + summary["categorical_insights"]
    )


def test_multiple_comparison_warning_is_generated(relationship_data):
    result = generate_relationship_insights(relationship_data)

    overall_warnings = [
        warning for warning in result["warnings"]
        if warning["relationship"] == "Overall analysis"
    ]

    assert len(overall_warnings) == 1
    assert "multiple comparisons" in overall_warnings[0]["reason"].lower()


def test_constant_numerical_columns_generate_no_correlation_insight():
    df = pd.DataFrame({
        "A": [5, 5, 5, 5],
        "B": [1, 2, 3, 4],
    })

    result = generate_relationship_insights(df)

    assert result["summary"]["numerical_insights"] == 0


def test_weak_correlations_are_not_reported():
    df = pd.DataFrame({
        "A": [1, 4, 2, 5, 3, 6],
        "B": [6, 2, 5, 1, 4, 3],
    })

    result = generate_relationship_insights(
        df,
        correlation_threshold=0.9,
    )

    assert result["summary"]["total_insights"] == 0


def test_invalid_parameters_are_rejected(relationship_data):
    with pytest.raises(ValueError):
        generate_relationship_insights(
            relationship_data,
            max_categories=1,
        )

    with pytest.raises(ValueError):
        generate_relationship_insights(
            relationship_data,
            correlation_threshold=1.5,
        )


def test_original_dataframe_is_not_modified(relationship_data):
    original = relationship_data.copy(deep=True)

    generate_relationship_insights(relationship_data)

    pd.testing.assert_frame_equal(relationship_data, original)


def test_insights_contain_structured_evidence(relationship_data):
    result = generate_relationship_insights(relationship_data)

    for insight in result["insights"]:
        assert isinstance(insight["title"], str)
        assert isinstance(insight["description"], str)
        assert isinstance(insight["evidence"], dict)
        assert isinstance(insight["caution"], str)


def test_discovery_results_are_preserved(relationship_data):
    result = generate_relationship_insights(relationship_data)

    assert "discovery" in result
    assert "summary" in result["discovery"]
    assert "numerical_relationships" in result["discovery"]
    assert "categorical_numeric_relationships" in result["discovery"]
    assert "categorical_relationships" in result["discovery"]
