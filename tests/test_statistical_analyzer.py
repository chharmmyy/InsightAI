
import numpy as np
import pandas as pd
import pytest

from data_engine.statistical_analyzer import (
    analyze_distribution,
    detect_zscore_anomalies,
    generate_anomaly_insights,
)


# --------------------------------------------------
# Distribution analysis
# --------------------------------------------------

def test_distribution_returns_correct_statistics():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40, 50]
    })

    result = analyze_distribution(df)["Sales"]

    assert result["count"] == 5
    assert result["mean"] == 30
    assert result["median"] == 30
    assert result["min"] == 10
    assert result["max"] == 50
    assert result["q1"] == 20
    assert result["q3"] == 40
    assert result["variance"] == 250
    assert result["std_dev"] == pytest.approx(np.sqrt(250))


def test_distribution_handles_missing_values():
    df = pd.DataFrame({
        "Sales": [10, 20, np.nan, 40, 50]
    })

    result = analyze_distribution(df)["Sales"]

    assert result["count"] == 4
    assert result["missing_count"] == 1
    assert result["mean"] == 30


def test_distribution_handles_infinite_values():
    df = pd.DataFrame({
        "Sales": [10, 20, np.inf, 40, 50]
    })

    result = analyze_distribution(df)["Sales"]

    assert result["count"] == 4
    assert result["non_finite_count"] == 1
    assert result["mean"] == 30


def test_distribution_handles_all_missing_column():
    df = pd.DataFrame({
        "Sales": [np.nan, np.nan]
    })

    result = analyze_distribution(df)["Sales"]

    assert result["count"] == 0
    assert result["mean"] is None
    assert result["warning"] is not None


def test_distribution_handles_single_observation():
    df = pd.DataFrame({
        "Sales": [100]
    })

    result = analyze_distribution(df)["Sales"]

    assert result["count"] == 1
    assert result["mean"] == 100
    assert result["variance"] is None
    assert result["std_dev"] is None


def test_distribution_excludes_boolean_columns():
    df = pd.DataFrame({
        "Sales": [10, 20, 30],
        "Active": [True, False, True],
    })

    result = analyze_distribution(df)

    assert "Sales" in result
    assert "Active" not in result


def test_distribution_can_select_specific_columns():
    df = pd.DataFrame({
        "Sales": [10, 20, 30],
        "Quantity": [1, 2, 3],
    })

    result = analyze_distribution(df, columns=["Sales"])

    assert list(result.keys()) == ["Sales"]


# --------------------------------------------------
# Z-score anomaly detection
# --------------------------------------------------

def test_zscore_detects_anomaly():
    df = pd.DataFrame({
        "Sales": [10, 11, 10, 12, 11, 10, 100]
    })

    result = detect_zscore_anomalies(
        df,
        threshold=1.5,
    )["Sales"]

    assert result["anomaly_count"] == 1
    assert result["anomaly_indices"] == [6]
    assert result["anomalies"][0]["value"] == 100


def test_zscore_returns_correct_percentage():
    df = pd.DataFrame({
        "Sales": [10, 11, 10, 12, 11, 10, 100]
    })

    result = detect_zscore_anomalies(
        df,
        threshold=1.5,
    )["Sales"]

    assert result["anomaly_percentage"] == pytest.approx(
        100 / 7
    )


def test_zscore_preserves_original_dataframe():
    df = pd.DataFrame({
        "Sales": [10, 11, 10, 12, 11, 10, 100]
    })

    original = df.copy(deep=True)

    detect_zscore_anomalies(df, threshold=1.5)

    pd.testing.assert_frame_equal(df, original)


def test_zscore_handles_missing_values():
    df = pd.DataFrame({
        "Sales": [10, 11, np.nan, 12, 11, 10, 100]
    })

    result = detect_zscore_anomalies(
        df,
        threshold=1.5,
    )["Sales"]

    assert result["total_observations"] == 6
    assert result["anomaly_count"] == 1


def test_zscore_handles_constant_column():
    df = pd.DataFrame({
        "Sales": [10, 10, 10, 10]
    })

    result = detect_zscore_anomalies(df)["Sales"]

    assert result["anomaly_count"] == 0
    assert result["warning"] is not None


def test_zscore_handles_single_observation():
    df = pd.DataFrame({
        "Sales": [100]
    })

    result = detect_zscore_anomalies(df)["Sales"]

    assert result["anomaly_count"] == 0
    assert result["warning"] is not None


def test_zscore_preserves_original_indices():
    df = pd.DataFrame(
        {"Sales": [10, 11, 10, 12, 11, 10, 100]},
        index=[10, 20, 30, 40, 50, 60, 70],
    )

    result = detect_zscore_anomalies(
        df,
        threshold=1.5,
    )["Sales"]

    assert result["anomaly_indices"] == [70]


def test_zscore_excludes_boolean_columns():
    df = pd.DataFrame({
        "Sales": [10, 11, 10, 12],
        "Active": [True, False, True, False],
    })

    result = detect_zscore_anomalies(df)

    assert "Sales" in result
    assert "Active" not in result


# --------------------------------------------------
# Anomaly insight generation
# --------------------------------------------------

def test_generate_anomaly_insights_returns_summary():
    df = pd.DataFrame({
        "Sales": [10, 11, 10, 12, 11, 10, 100]
    })

    result = generate_anomaly_insights(
        df,
        threshold=1.5,
    )

    assert result["method"] == "z_score"
    assert result["total_anomalies"] == 1
    assert result["total_observations"] == 7
    assert result["overall_anomaly_percentage"] == pytest.approx(
        100 / 7
    )
    assert "Sales" in result["column_insights"]


def test_insights_identify_high_anomaly_rate():
    df = pd.DataFrame({
        "Sales": [10, 11, 10, 12, 11, 10, 100]
    })

    result = generate_anomaly_insights(
        df,
        threshold=1.5,
    )

    assert (
        result["column_insights"]["Sales"]["status"]
        == "high_anomaly_rate"
    )


def test_insights_report_unavailable_analysis():
    df = pd.DataFrame({
        "Sales": [10, 10, 10, 10]
    })

    result = generate_anomaly_insights(df)

    assert (
        result["column_insights"]["Sales"]["status"]
        == "not_analyzed"
    )


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        analyze_distribution([1, 2, 3])


def test_rejects_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        analyze_distribution(df)


def test_rejects_duplicate_column_names():
    df = pd.DataFrame(
        [[10, 20], [30, 40]],
        columns=["Sales", "Sales"],
    )

    with pytest.raises(ValueError):
        analyze_distribution(df)


@pytest.mark.parametrize(
    "threshold",
    [0, -1, np.inf, -np.inf, np.nan, True, "3"],
)
def test_rejects_invalid_threshold(threshold):
    df = pd.DataFrame({
        "Sales": [10, 20, 30]
    })

    with pytest.raises(ValueError):
        detect_zscore_anomalies(
            df,
            threshold=threshold,
        )


def test_rejects_nonexistent_column():
    df = pd.DataFrame({
        "Sales": [10, 20, 30]
    })

    with pytest.raises(ValueError):
        analyze_distribution(df, columns=["Profit"])


def test_rejects_non_numeric_selected_column():
    df = pd.DataFrame({
        "Product": ["A", "B", "C"]
    })

    with pytest.raises(ValueError):
        analyze_distribution(df, columns=["Product"])


def test_rejects_duplicate_requested_columns():
    df = pd.DataFrame({
        "Sales": [10, 20, 30]
    })

    with pytest.raises(ValueError):
        analyze_distribution(
            df,
            columns=["Sales", "Sales"],
        )


def test_rejects_invalid_columns_argument():
    df = pd.DataFrame({
        "Sales": [10, 20, 30]
    })

    with pytest.raises(TypeError):
        analyze_distribution(df, columns=123)
