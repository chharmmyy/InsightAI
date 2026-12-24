import pandas as pd
import pytest

from data_engine.cleaner import handle_missing_values


# 1. Mean imputation
def test_fill_missing_values_with_mean():

    df = pd.DataFrame({
        "Sales": [50000, None, 30000]
    })

    cleaned_df = handle_missing_values(
        df, "Sales", "fill_mean"
    )

    assert cleaned_df["Sales"].isnull().sum() == 0
    assert cleaned_df["Sales"].iloc[1] == 40000


# 2. Median imputation
def test_fill_missing_values_with_median():

    df = pd.DataFrame({
        "Sales": [100, 200, None, 400, 500]
    })

    cleaned_df = handle_missing_values(
        df, "Sales", "fill_median"
    )

    assert cleaned_df["Sales"].isnull().sum() == 0
    assert cleaned_df["Sales"].iloc[2] == 300


# 3. Custom-value imputation
def test_fill_missing_values_with_custom_value():

    df = pd.DataFrame({
        "Region": ["West", None, "South"]
    })

    cleaned_df = handle_missing_values(
        df,
        "Region",
        "fill_value",
        value="Unknown"
    )

    assert cleaned_df["Region"].isnull().sum() == 0
    assert cleaned_df["Region"].iloc[1] == "Unknown"


# 4. Drop rows with missing values
def test_drop_rows_with_missing_values():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, None, 20000]
    })

    cleaned_df = handle_missing_values(
        df, "Sales", "drop_rows"
    )

    assert len(cleaned_df) == 2
    assert cleaned_df["Sales"].isnull().sum() == 0
    assert "Mobile" not in cleaned_df["Product"].values


# 5. Original dataset preservation
def test_original_dataset_remains_unchanged():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    original_df = df.copy()

    cleaned_df = handle_missing_values(
        df, "Sales", "fill_mean"
    )

    pd.testing.assert_frame_equal(df, original_df)

    assert cleaned_df["Sales"].isnull().sum() == 0


# 6. Invalid column
def test_invalid_column():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    with pytest.raises(
        ValueError,
        match="Column 'Profit' does not exist."
    ):
        handle_missing_values(
            df, "Profit", "fill_mean"
        )


# 7. Unsupported strategy
def test_unsupported_cleaning_strategy():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    with pytest.raises(
        ValueError,
        match="Unsupported cleaning strategy: fill_mode"
    ):
        handle_missing_values(
            df, "Sales", "fill_mode"
        )


# 8. Mean is not allowed on text columns
def test_mean_not_allowed_for_text_column():

    df = pd.DataFrame({
        "Product": ["Laptop", None, "Tablet"]
    })

    with pytest.raises(
        ValueError,
        match="Mean can only be used with numeric columns."
    ):
        handle_missing_values(
            df, "Product", "fill_mean"
        )


# 9. Median is not allowed on text columns
def test_median_not_allowed_for_text_column():

    df = pd.DataFrame({
        "Product": ["Laptop", None, "Tablet"]
    })

    with pytest.raises(
        ValueError,
        match="Median can only be used with numeric columns."
    ):
        handle_missing_values(
            df, "Product", "fill_median"
        )


# 10. Entire column contains missing values
def test_mean_rejects_entirely_missing_column():

    df = pd.DataFrame({
        "Sales": pd.Series([None, None, None], dtype="float64")
    })

    with pytest.raises(
        ValueError,
        match="Cannot calculate mean because the column has no valid values."
    ):
        handle_missing_values(
            df, "Sales", "fill_mean"
        )


# 11. Numeric column rejects text replacement
def test_numeric_column_rejects_text_replacement():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    with pytest.raises(
        ValueError,
        match="A numeric replacement value is required for this column."
    ):
        handle_missing_values(
            df, "Sales", "fill_value", value="Unknown"
        )


# 12. Custom value is required
def test_custom_value_cannot_be_missing():

    df = pd.DataFrame({
        "Region": ["West", None, "South"]
    })

    with pytest.raises(
        ValueError,
        match="A replacement value must be provided."
    ):
        handle_missing_values(
            df, "Region", "fill_value"
        )