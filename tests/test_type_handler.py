
import pandas as pd
import pytest

from data_engine.type_handler import (
    detect_data_types,
    convert_column_type
)


# 1. Detect numeric values stored as strings.
def test_detect_numeric_strings():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    result = detect_data_types(df)

    assert result["columns"]["Sales"]["suggested_type"] == "integer"
    assert result["columns"]["Sales"]["needs_conversion"] is True


# 2. Detect decimal values stored as strings.
def test_detect_float_strings():

    df = pd.DataFrame({
        "Price": ["10.5", "20.75", "30.25"]
    })

    result = detect_data_types(df)

    assert result["columns"]["Price"]["suggested_type"] == "float"


# 3. Detect boolean representations.
def test_detect_boolean_strings():

    df = pd.DataFrame({
        "Active": ["true", "false", "yes"]
    })

    result = detect_data_types(df)

    assert result["columns"]["Active"]["suggested_type"] == "boolean"


# 4. Detect ordinary text.
def test_detect_text_column():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"]
    })

    result = detect_data_types(df)

    assert result["columns"]["Product"]["suggested_type"] == "string"


# 5. Detect current integer type.
def test_detect_existing_integer_column():

    df = pd.DataFrame({
        "Quantity": [10, 20, 30]
    })

    result = detect_data_types(df)

    assert result["columns"]["Quantity"]["suggested_type"] == "integer"


# 6. Detect an entirely missing column.
def test_detect_entirely_missing_column():

    df = pd.DataFrame({
        "Sales": [None, None, None]
    })

    result = detect_data_types(df)

    assert result["columns"]["Sales"]["suggested_type"] == "unknown"


# 7. Convert numeric strings to integer.
def test_convert_string_to_integer():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    result = convert_column_type(df, "Sales", "integer")

    assert str(result["Sales"].dtype) == "Int64"
    assert result["Sales"].tolist() == [100, 200, 300]


# 8. Convert numeric strings to float.
def test_convert_string_to_float():

    df = pd.DataFrame({
        "Price": ["10.5", "20.75", "30.25"]
    })

    result = convert_column_type(df, "Price", "float")

    assert str(result["Price"].dtype) == "Float64"
    assert result["Price"].iloc[1] == 20.75


# 9. Convert values to string.
def test_convert_to_string():

    df = pd.DataFrame({
        "Quantity": [10, 20, 30]
    })

    result = convert_column_type(df, "Quantity", "string")

    assert str(result["Quantity"].dtype) == "string"
    assert result["Quantity"].tolist() == ["10", "20", "30"]


# 10. Convert text to datetime.
def test_convert_to_datetime():

    df = pd.DataFrame({
        "Date": ["2026-01-10", "2026-02-15"]
    })

    result = convert_column_type(df, "Date", "datetime")

    assert pd.api.types.is_datetime64_any_dtype(result["Date"])
    assert result["Date"].iloc[0] == pd.Timestamp("2026-01-10")


# 11. Convert boolean representations.
def test_convert_to_boolean():

    df = pd.DataFrame({
        "Active": ["yes", "no", "true", "false", "1", "0"]
    })

    result = convert_column_type(df, "Active", "boolean")

    assert str(result["Active"].dtype) == "boolean"
    assert result["Active"].tolist() == [
        True, False, True, False, True, False
    ]


# 12. Preserve missing values during conversion.
def test_missing_values_are_preserved():

    df = pd.DataFrame({
        "Sales": ["100", None, "300"]
    })

    result = convert_column_type(df, "Sales", "integer")

    assert result["Sales"].isna().sum() == 1
    assert result["Sales"].iloc[0] == 100
    assert result["Sales"].iloc[2] == 300


# 13. Reject invalid integer conversion.
def test_reject_invalid_integer_conversion():

    df = pd.DataFrame({
        "Sales": ["100", "invalid", "300"]
    })

    with pytest.raises(ValueError, match="Cannot convert column"):
        convert_column_type(df, "Sales", "integer")


# 14. Reject decimal values when converting to integer.
def test_reject_decimal_to_integer_conversion():

    df = pd.DataFrame({
        "Price": [10.5, 20.5]
    })

    with pytest.raises(ValueError, match="decimal values"):
        convert_column_type(df, "Price", "integer")


# 15. Reject invalid boolean values.
def test_reject_invalid_boolean_conversion():

    df = pd.DataFrame({
        "Active": ["yes", "maybe", "no"]
    })

    with pytest.raises(ValueError, match="Cannot convert column"):
        convert_column_type(df, "Active", "boolean")


# 16. Reject invalid column.
def test_invalid_column():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Column 'Profit' does not exist"
    ):
        convert_column_type(df, "Profit", "integer")


# 17. Reject unsupported target type.
def test_unsupported_target_type():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Unsupported target type"
    ):
        convert_column_type(df, "Sales", "currency")


# 18. Preserve original DataFrame.
def test_original_dataframe_remains_unchanged():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    original_df = df.copy()

    convert_column_type(df, "Sales", "integer")

    pd.testing.assert_frame_equal(df, original_df)

