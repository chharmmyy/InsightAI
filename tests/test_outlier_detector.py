
import pandas as pd
import pytest

from data_engine.outlier_detector import detect_outliers


# 1. Detect an obvious outlier.
def test_detect_outliers():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108, 5000]
    })

    result = detect_outliers(df)

    assert result["has_outliers"] is True
    assert result["column_results"]["Sales"]["outlier_count"] == 1
    assert result["outlier_rows"]["Sales"].tolist() == [5000]


# 2. No outliers in a normal dataset.
def test_no_outliers_found():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108]
    })

    result = detect_outliers(df)

    assert result["has_outliers"] is False
    assert result["outlier_row_count"] == 0


# 3. Automatically select numerical columns.
def test_automatic_numeric_column_selection():

    df = pd.DataFrame({
        "Product": ["A", "B", "C", "D", "E", "F", "G"],
        "Sales": [100, 110, 105, 120, 115, 108, 5000],
        "Quantity": [10, 12, 11, 13, 12, 10, 11]
    })

    result = detect_outliers(df)

    assert "Sales" in result["column_results"]
    assert "Quantity" in result["column_results"]
    assert "Product" not in result["column_results"]


# 4. Inspect only selected columns.
def test_detect_outliers_using_selected_columns():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108, 5000],
        "Quantity": [10, 12, 11, 13, 12, 10, 11]
    })

    result = detect_outliers(df, columns=["Quantity"])

    assert list(result["column_results"].keys()) == ["Quantity"]


# 5. Return rows containing outliers in multiple columns.
def test_outlier_rows_across_multiple_columns():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108, 5000],
        "Quantity": [10, 12, 11, 13, 12, 10, 11]
    })

    result = detect_outliers(df)

    assert result["outlier_row_count"] == 1
    assert result["outlier_rows"].iloc[0]["Sales"] == 5000


# 6. Original DataFrame remains unchanged.
def test_original_dataset_remains_unchanged():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108, 5000]
    })

    original_df = df.copy()

    detect_outliers(df)

    pd.testing.assert_frame_equal(df, original_df)


# 7. Custom IQR multiplier.
def test_custom_multiplier():

    df = pd.DataFrame({
        "Sales": [100, 110, 105, 120, 115, 108, 5000]
    })

    result = detect_outliers(df, multiplier=2.0)

    assert result["multiplier"] == 2.0
    assert result["column_results"]["Sales"]["upper_bound"] == (
        result["column_results"]["Sales"]["q3"]
        + 2.0 * result["column_results"]["Sales"]["iqr"]
    )


# 8. Reject a non-numerical column.
def test_reject_text_column():

    df = pd.DataFrame({
        "Product": ["A", "B", "C"]
    })

    with pytest.raises(
        ValueError,
        match="No eligible numerical columns"
    ):
        detect_outliers(df)


# 9. Reject an invalid column.
def test_invalid_column():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Columns do not exist"
    ):
        detect_outliers(df, columns=["Profit"])


# 10. Reject a string instead of a column list.
def test_invalid_column_selection_type():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Columns must be provided as a list"
    ):
        detect_outliers(df, columns="Sales")


# 11. Reject an empty column selection.
def test_empty_column_selection():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="At least one column must be selected"
    ):
        detect_outliers(df, columns=[])


# 12. Reject a non-positive multiplier.
def test_invalid_multiplier():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Multiplier must be a positive finite number"
    ):
        detect_outliers(df, multiplier=0)


# 13. Reject a non-numeric multiplier.
def test_non_numeric_multiplier():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Multiplier must be a positive finite number"
    ):
        detect_outliers(df, multiplier="high")


# 14. Handle missing values.
def test_missing_values_are_ignored():

    df = pd.DataFrame({
        "Sales": [100, 110, None, 120, 115, 108, 5000]
    })

    result = detect_outliers(df)

    assert result["column_results"]["Sales"]["outlier_count"] == 1


# 15. Handle an entirely missing numerical column.
def test_entirely_missing_column():

    df = pd.DataFrame({
        "Sales": pd.Series([None, None, None], dtype="float64")
    })

    result = detect_outliers(df)

    assert result["has_outliers"] is False
    assert result["column_results"]["Sales"]["lower_bound"] is None
    assert result["column_results"]["Sales"]["upper_bound"] is None


# 16. Reject duplicate selected columns.
def test_duplicate_selected_columns():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Selected columns must not contain duplicates"
    ):
        detect_outliers(df, columns=["Sales", "Sales"])
