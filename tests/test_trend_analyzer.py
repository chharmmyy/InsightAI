
import pandas as pd
import pytest

from data_engine.trend_analyzer import (
    aggregate_trend,
    calculate_growth,
    calculate_moving_average,
    classify_trend,
    analyze_trend
)


@pytest.fixture
def monthly_sales():
    return pd.DataFrame({
        "Date": [
            "2026-01-10",
            "2026-01-20",
            "2026-02-10",
            "2026-03-10",
            "2026-04-10",
            "2026-05-10"
        ],
        "Sales": [20000, 20000, 45000, 52000, 48000, 60000],
        "Quantity": [2, 3, 5, 6, 4, 8]
    })


# 1. Monthly aggregation.
def test_monthly_aggregation(monthly_sales):

    result = aggregate_trend(
        monthly_sales,
        "Date",
        "Sales",
        frequency="monthly"
    )

    assert len(result) == 5
    assert result.iloc[0]["sum_Sales"] == 40000
    assert result.iloc[1]["sum_Sales"] == 45000


# 2. Daily aggregation.
def test_daily_aggregation():

    df = pd.DataFrame({
        "Date": ["2026-01-01", "2026-01-02"],
        "Sales": [100, 200]
    })

    result = aggregate_trend(
        df, "Date", "Sales", frequency="daily"
    )

    assert len(result) == 2


# 3. Weekly aggregation.
def test_weekly_aggregation():

    df = pd.DataFrame({
        "Date": ["2026-01-05", "2026-01-07", "2026-01-15"],
        "Sales": [100, 200, 300]
    })

    result = aggregate_trend(
        df, "Date", "Sales", frequency="weekly"
    )

    assert len(result) == 2
    assert result.iloc[0]["sum_Sales"] == 300


# 4. Quarterly aggregation.
def test_quarterly_aggregation():

    df = pd.DataFrame({
        "Date": [
            "2026-01-10",
            "2026-02-10",
            "2026-04-10"
        ],
        "Sales": [100, 200, 300]
    })

    result = aggregate_trend(
        df, "Date", "Sales", frequency="quarterly"
    )

    assert len(result) == 2
    assert result.iloc[0]["sum_Sales"] == 300


# 5. Yearly aggregation.
def test_yearly_aggregation():

    df = pd.DataFrame({
        "Date": [
            "2025-01-10",
            "2025-06-10",
            "2026-01-10"
        ],
        "Sales": [100, 200, 300]
    })

    result = aggregate_trend(
        df, "Date", "Sales", frequency="yearly"
    )

    assert len(result) == 2
    assert result.iloc[0]["sum_Sales"] == 300


# 6. Mean aggregation.
def test_mean_aggregation(monthly_sales):

    result = aggregate_trend(
        monthly_sales,
        "Date",
        "Sales",
        frequency="monthly",
        aggregation="mean"
    )

    assert result.iloc[0]["mean_Sales"] == 20000


# 7. Missing dates are excluded.
def test_missing_dates_are_excluded():

    df = pd.DataFrame({
        "Date": ["2026-01-01", None, "2026-02-01"],
        "Sales": [100, 500, 200]
    })

    result = aggregate_trend(
        df, "Date", "Sales"
    )

    assert result["sum_Sales"].sum() == 300


# 8. Entirely missing metric period remains missing.
def test_all_missing_metric_period():

    df = pd.DataFrame({
        "Date": ["2026-01-01", "2026-02-01"],
        "Sales": [None, 200]
    })

    result = aggregate_trend(
        df, "Date", "Sales"
    )

    assert pd.isna(result.iloc[0]["sum_Sales"])
    assert result.iloc[1]["sum_Sales"] == 200


# 9. Reject invalid date values.
def test_invalid_date_values():

    df = pd.DataFrame({
        "Date": ["not-a-date"],
        "Sales": [100]
    })

    with pytest.raises(ValueError):
        aggregate_trend(df, "Date", "Sales")


# 10. Reject invalid frequency.
def test_invalid_frequency(monthly_sales):

    with pytest.raises(ValueError):
        aggregate_trend(
            monthly_sales,
            "Date",
            "Sales",
            frequency="hourly"
        )


# 11. Reject non-numeric metric.
def test_non_numeric_metric():

    df = pd.DataFrame({
        "Date": ["2026-01-01"],
        "Sales": ["high"]
    })

    with pytest.raises(ValueError):
        aggregate_trend(df, "Date", "Sales")


# 12. Reject missing date column.
def test_missing_date_column(monthly_sales):

    with pytest.raises(ValueError):
        aggregate_trend(
            monthly_sales,
            "Unknown",
            "Sales"
        )


# 13. Reject unsupported aggregation.
def test_invalid_aggregation(monthly_sales):

    with pytest.raises(ValueError):
        aggregate_trend(
            monthly_sales,
            "Date",
            "Sales",
            aggregation="mode"
        )


# 14. Calculate period-over-period growth.
def test_calculate_growth():

    df = pd.DataFrame({
        "Sales": [100, 150, 180]
    })

    result = calculate_growth(df, "Sales")

    assert pd.isna(result.iloc[0]["absolute_change"])
    assert result.iloc[1]["absolute_change"] == 50
    assert result.iloc[1]["percentage_change"] == 50
    assert result.iloc[2]["absolute_change"] == 30


# 15. Growth from zero has undefined percentage.
def test_growth_from_zero():

    df = pd.DataFrame({
        "Sales": [0, 100]
    })

    result = calculate_growth(df, "Sales")

    assert pd.isna(result.iloc[1]["percentage_change"])
    assert result.iloc[1]["absolute_change"] == 100


# 16. Moving average.
def test_moving_average():

    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40, 50]
    })

    result = calculate_moving_average(
        df, "Sales", window=3
    )

    assert pd.isna(result.iloc[0]["moving_average_3"])
    assert pd.isna(result.iloc[1]["moving_average_3"])
    assert result.iloc[2]["moving_average_3"] == 20
    assert result.iloc[3]["moving_average_3"] == 30
    assert result.iloc[4]["moving_average_3"] == 40


# 17. Reject invalid moving-average window.
def test_invalid_moving_average_window():

    df = pd.DataFrame({
        "Sales": [10, 20, 30]
    })

    with pytest.raises(ValueError):
        calculate_moving_average(
            df, "Sales", window=0
        )


# 18. Increasing trend.
def test_increasing_trend():

    result = classify_trend([100, 120, 150])

    assert result["direction"] == "increasing"
    assert result["percentage_change"] == 50


# 19. Decreasing trend.
def test_decreasing_trend():

    result = classify_trend([200, 150, 100])

    assert result["direction"] == "decreasing"
    assert result["percentage_change"] == -50


# 20. Stable trend.
def test_stable_trend():

    result = classify_trend(
        [100, 100.5, 100.8],
        threshold=1
    )

    assert result["direction"] == "stable"


# 21. Insufficient trend observations.
def test_insufficient_trend_data():

    result = classify_trend([100])

    assert result["direction"] == "insufficient_data"


# 22. Trend starting at zero.
def test_trend_starting_at_zero():

    result = classify_trend([0, 50, 100])

    assert result["direction"] == "increasing"
    assert result["percentage_change"] is None


# 23. Reject invalid trend threshold.
def test_invalid_trend_threshold():

    with pytest.raises(ValueError):
        classify_trend([100, 200], threshold=-1)


# 24. Complete trend analysis.
def test_complete_trend_analysis(monthly_sales):

    result = analyze_trend(
        monthly_sales,
        date_column="Date",
        metric="Sales",
        frequency="monthly",
        moving_average_window=3
    )

    assert result["metric"] == "Sales"
    assert result["frequency"] == "monthly"
    assert result["period_count"] == 5

    assert (
        result["trend_direction"]["direction"]
        == "increasing"
    )

    assert "absolute_change" in result["trend_data"].columns
    assert "percentage_change" in result["trend_data"].columns
    assert "moving_average_3" in result["trend_data"].columns


# 25. Original DataFrame remains unchanged.
def test_original_dataset_remains_unchanged(monthly_sales):

    original = monthly_sales.copy(deep=True)

    aggregate_trend(
        monthly_sales, "Date", "Sales"
    )

    pd.testing.assert_frame_equal(
        monthly_sales, original
    )


# 26. Empty input with valid columns.
def test_empty_dataset():

    df = pd.DataFrame({
        "Date": pd.Series(dtype="object"),
        "Sales": pd.Series(dtype="float64")
    })

    result = aggregate_trend(
        df, "Date", "Sales"
    )

    assert result.empty
    assert list(result.columns) == ["period", "sum_Sales"]


# 27. Reject duplicate column names.
def test_duplicate_columns():

    df = pd.DataFrame(
        [["2026-01-01", 100, 200]],
        columns=["Date", "Sales", "Sales"]
    )

    with pytest.raises(ValueError):
        aggregate_trend(df, "Date", "Sales")
