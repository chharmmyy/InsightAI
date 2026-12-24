
import pandas as pd
import pytest

from data_engine.cleaning_workflow import (
    preview_cleaning_action,
    apply_cleaning_action
)


# 1. Preview missing-value handling.
def test_preview_missing_value_handling():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    result = preview_cleaning_action(
        df,
        action="handle_missing_values",
        column="Sales",
        strategy="fill_median"
    )

    assert result["summary"]["rows_before"] == 3
    assert result["summary"]["rows_after"] == 3
    assert result["preview_data"]["Sales"].isna().sum() == 0


# 2. Preview duplicate removal.
def test_preview_duplicate_removal():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [100, 200, 100]
    })

    result = preview_cleaning_action(
        df,
        action="remove_duplicates"
    )

    assert result["summary"]["rows_before"] == 3
    assert result["summary"]["rows_after"] == 2
    assert result["summary"]["rows_removed"] == 1


# 3. Preview data type conversion.
def test_preview_type_conversion():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    result = preview_cleaning_action(
        df,
        action="convert_column_type",
        column="Sales",
        target_type="integer"
    )

    assert str(result["preview_data"]["Sales"].dtype) == "Int64"
    assert result["summary"]["rows_before"] == 3


# 4. Preview must not modify original data.
def test_preview_preserves_original_dataframe():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    original_df = df.copy()

    preview_cleaning_action(
        df,
        action="handle_missing_values",
        column="Sales",
        strategy="fill_mean"
    )

    pd.testing.assert_frame_equal(df, original_df)


# 5. Apply missing-value handling after approval.
def test_apply_missing_value_handling():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    cleaned_df = apply_cleaning_action(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_median"
    )

    assert cleaned_df["Sales"].isna().sum() == 0
    assert cleaned_df["Sales"].iloc[1] == 200


# 6. Apply duplicate removal after approval.
def test_apply_duplicate_removal():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [100, 200, 100]
    })

    cleaned_df = apply_cleaning_action(
        df,
        action="remove_duplicates",
        approved=True
    )

    assert len(cleaned_df) == 2


# 7. Reject operations without approval.
def test_reject_unapproved_cleaning():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    with pytest.raises(
        ValueError,
        match="explicit user approval"
    ):
        apply_cleaning_action(
            df,
            action="handle_missing_values",
            approved=False,
            column="Sales",
            strategy="fill_mean"
        )


# 8. Apply type conversion after approval.
def test_apply_type_conversion():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    cleaned_df = apply_cleaning_action(
        df,
        action="convert_column_type",
        approved=True,
        column="Sales",
        target_type="integer"
    )

    assert str(cleaned_df["Sales"].dtype) == "Int64"


# 9. Reject unsupported operations.
def test_reject_unsupported_cleaning_action():

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    with pytest.raises(
        ValueError,
        match="Unsupported cleaning action"
    ):
        preview_cleaning_action(
            df,
            action="delete_entire_dataset"
        )


# 10. Preserve original data after applying an operation.
def test_apply_preserves_original_dataframe():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    original_df = df.copy()

    apply_cleaning_action(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_mean"
    )

    pd.testing.assert_frame_equal(df, original_df)
