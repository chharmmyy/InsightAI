
import pandas as pd
import pytest

from data_engine.analyzer import (
    descriptive_statistics,
    group_by_aggregate,
    sort_data,
    filter_data,
    correlation_analysis,
    top_bottom_records
)


@pytest.fixture
def sales_df():
    return pd.DataFrame({
        "Product": [
            "Laptop", "Mobile", "Tablet",
            "Monitor", "Keyboard"
        ],
        "Sales": [50000, 30000, 20000, 15000, 5000],
        "Region": ["West", "North", "South", "East", "West"],
        "Quantity": [5, 10, 8, 4, 15]
    })


# 1. Descriptive statistics.
def test_descriptive_statistics(sales_df):

    result = descriptive_statistics(sales_df)

    assert result["statistics"]["Sales"]["count"] == 5
    assert result["statistics"]["Sales"]["mean"] == 24000
    assert result["statistics"]["Sales"]["median"] == 20000
    assert result["statistics"]["Sales"]["min"] == 5000
    assert result["statistics"]["Sales"]["max"] == 50000
    assert result["statistics"]["Sales"]["sum"] == 120000


# 2. Analyze selected numerical columns.
def test_descriptive_statistics_selected_columns(sales_df):

    result = descriptive_statistics(
        sales_df,
        columns=["Sales"]
    )

    assert result["columns_analyzed"] == ["Sales"]
    assert list(result["statistics"]) == ["Sales"]


# 3. Reject text columns in descriptive statistics.
def test_descriptive_statistics_rejects_text_column(sales_df):

    with pytest.raises(ValueError):
        descriptive_statistics(
            sales_df,
            columns=["Product"]
        )


# 4. Group by region and calculate total sales.
def test_group_by_sum(sales_df):

    result = group_by_aggregate(
        sales_df,
        group_by="Region",
        metric="Sales",
        aggregation="sum"
    )

    west_sales = result.loc[
        result["Region"] == "West",
        "sum_Sales"
    ].iloc[0]

    assert west_sales == 55000


# 5. Group by region and calculate average sales.
def test_group_by_mean(sales_df):

    result = group_by_aggregate(
        sales_df,
        group_by="Region",
        metric="Sales",
        aggregation="mean"
    )

    west_average = result.loc[
        result["Region"] == "West",
        "mean_Sales"
    ].iloc[0]

    assert west_average == 27500


# 6. Group by multiple columns.
def test_group_by_multiple_columns():

    df = pd.DataFrame({
        "Region": ["West", "West", "East"],
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [100, 200, 300]
    })

    result = group_by_aggregate(
        df,
        group_by=["Region", "Product"],
        metric="Sales",
        aggregation="sum"
    )

    assert len(result) == 3


# 7. Reject unsupported aggregation.
def test_reject_unsupported_aggregation(sales_df):

    with pytest.raises(ValueError):
        group_by_aggregate(
            sales_df,
            "Region",
            "Sales",
            aggregation="invalid"
        )


# 8. Sort data in descending order.
def test_sort_descending(sales_df):

    result = sort_data(
        sales_df,
        column="Sales",
        ascending=False
    )

    assert result.iloc[0]["Product"] == "Laptop"
    assert result.iloc[-1]["Product"] == "Keyboard"


# 9. Sort data in ascending order.
def test_sort_ascending(sales_df):

    result = sort_data(
        sales_df,
        column="Sales",
        ascending=True
    )

    assert result.iloc[0]["Product"] == "Keyboard"


# 10. Filter using greater-than.
def test_filter_greater_than(sales_df):

    result = filter_data(
        sales_df,
        column="Sales",
        operator="gt",
        value=20000
    )

    assert len(result) == 2
    assert (result["Sales"] > 20000).all()


# 11. Filter using equality.
def test_filter_equal(sales_df):

    result = filter_data(
        sales_df,
        column="Region",
        operator="eq",
        value="West"
    )

    assert len(result) == 2


# 12. Filter using isin.
def test_filter_isin(sales_df):

    result = filter_data(
        sales_df,
        column="Region",
        operator="isin",
        value=["West", "East"]
    )

    assert len(result) == 3


# 13. Filter text using contains.
def test_filter_contains(sales_df):

    result = filter_data(
        sales_df,
        column="Product",
        operator="contains",
        value="top"
    )

    assert result["Product"].tolist() == ["Laptop"]


# 14. Filter missing values.
def test_filter_missing_values():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    result = filter_data(
        df,
        column="Sales",
        operator="isna"
    )

    assert len(result) == 1


# 15. Filter non-missing values.
def test_filter_non_missing_values():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    result = filter_data(
        df,
        column="Sales",
        operator="notna"
    )

    assert len(result) == 2


# 16. Reject unsupported filter operators.
def test_reject_unsupported_filter_operator(sales_df):

    with pytest.raises(ValueError):
        filter_data(
            sales_df,
            "Sales",
            "invalid",
            100
        )


# 17. Correlation analysis.
def test_correlation_analysis(sales_df):

    result = correlation_analysis(
        sales_df,
        columns=["Sales", "Quantity"]
    )

    assert result.shape == (2, 2)
    assert result.loc["Sales", "Sales"] == 1
    assert result.loc["Quantity", "Quantity"] == 1


# 18. Reject correlation with fewer than two columns.
def test_reject_single_column_correlation(sales_df):

    with pytest.raises(ValueError):
        correlation_analysis(
            sales_df,
            columns=["Sales"]
        )


# 19. Find top records.
def test_top_records(sales_df):

    result = top_bottom_records(
        sales_df,
        column="Sales",
        n=3,
        largest=True
    )

    assert len(result) == 3
    assert result.iloc[0]["Product"] == "Laptop"


# 20. Find bottom records.
def test_bottom_records(sales_df):

    result = top_bottom_records(
        sales_df,
        column="Sales",
        n=2,
        largest=False
    )

    assert result["Sales"].tolist() == [5000, 15000]


# 21. Reject invalid N.
def test_reject_invalid_n(sales_df):

    with pytest.raises(ValueError):
        top_bottom_records(
            sales_df,
            "Sales",
            n=0
        )


# 22. Preserve original dataset during analysis.
def test_analysis_preserves_original_dataset(sales_df):

    original = sales_df.copy(deep=True)

    descriptive_statistics(sales_df)

    group_by_aggregate(
        sales_df,
        "Region",
        "Sales"
    )

    sort_data(sales_df, "Sales")

    filter_data(
        sales_df,
        "Sales",
        "gt",
        10000
    )

    top_bottom_records(sales_df, "Sales")

    pd.testing.assert_frame_equal(sales_df, original)


# 23. Reject nonexistent columns.
def test_reject_nonexistent_column(sales_df):

    with pytest.raises(ValueError):
        sort_data(sales_df, "Profit")


# 24. Reject duplicate column names.
def test_reject_duplicate_column_names():

    df = pd.DataFrame(
        [[100, 200]],
        columns=["Sales", "Sales"]
    )

    with pytest.raises(ValueError):
        descriptive_statistics(df)
