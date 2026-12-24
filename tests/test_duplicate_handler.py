import pandas as pd
import pytest

from data_engine.duplicate_handler import (
    detect_duplicates,
    remove_duplicates
)


# Sample dataset used across tests
def create_sample_dataset():

    return pd.DataFrame({
        "Product": [
            "Laptop",
            "Mobile",
            "Laptop",
            "Tablet",
            "Mobile"
        ],
        "Region": [
            "West",
            "North",
            "West",
            "South",
            "North"
        ],
        "Sales": [
            50000,
            30000,
            50000,
            20000,
            30000
        ]
    })


# 1. Detect duplicate rows
def test_detect_duplicates():

    df = create_sample_dataset()

    result = detect_duplicates(df)

    assert result["duplicate_count"] == 2
    assert result["has_duplicates"] is True
    assert len(result["duplicate_rows"]) == 2


# 2. Dataset without duplicates
def test_no_duplicates_found():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, 30000, 20000]
    })

    result = detect_duplicates(df)

    assert result["duplicate_count"] == 0
    assert result["has_duplicates"] is False
    assert result["duplicate_rows"].empty


# 3. Remove duplicate rows
def test_remove_duplicates():

    df = create_sample_dataset()

    cleaned_df = remove_duplicates(df)

    assert len(cleaned_df) == 3
    assert not cleaned_df.duplicated().any()


# 4. Preserve original dataset
def test_original_dataset_remains_unchanged():

    df = create_sample_dataset()
    original_df = df.copy()

    remove_duplicates(df)

    pd.testing.assert_frame_equal(df, original_df)


# 5. Keep first occurrence
def test_keep_first_occurrence():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [50000, 30000, 60000]
    })

    cleaned_df = remove_duplicates(
        df,
        subset=["Product"],
        keep="first"
    )

    assert len(cleaned_df) == 2
    assert cleaned_df.iloc[0]["Sales"] == 50000


# 6. Keep last occurrence
def test_keep_last_occurrence():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [50000, 30000, 60000]
    })

    cleaned_df = remove_duplicates(
        df,
        subset=["Product"],
        keep="last"
    )

    assert len(cleaned_df) == 2
    assert cleaned_df.iloc[1]["Sales"] == 60000


# 7. Remove all occurrences of duplicated records
def test_remove_all_duplicate_occurrences():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop", "Tablet"],
        "Sales": [50000, 30000, 50000, 20000]
    })

    cleaned_df = remove_duplicates(
        df,
        keep=False
    )

    assert len(cleaned_df) == 2
    assert "Laptop" not in cleaned_df["Product"].values


# 8. Detect duplicates using selected columns
def test_detect_duplicates_using_subset():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [50000, 30000, 60000]
    })

    result = detect_duplicates(
        df,
        subset=["Product"]
    )

    assert result["duplicate_count"] == 1


# 9. Invalid column in subset
def test_invalid_subset_column():

    df = create_sample_dataset()

    with pytest.raises(
        ValueError,
        match="Columns do not exist"
    ):
        detect_duplicates(
            df,
            subset=["Profit"]
        )


# 10. Empty subset
def test_empty_subset():

    df = create_sample_dataset()

    with pytest.raises(
        ValueError,
        match="Subset cannot be empty."
    ):
        detect_duplicates(df, subset=[])


# 11. String instead of a list for subset
def test_invalid_subset_type():

    df = create_sample_dataset()

    with pytest.raises(
        ValueError,
        match="Subset must be a list of column names."
    ):
        detect_duplicates(df, subset="Product")


# 12. Invalid keep option
def test_invalid_keep_option():

    df = create_sample_dataset()

    with pytest.raises(
        ValueError,
        match="Keep must be 'first', 'last', or False."
    ):
        detect_duplicates(df, keep="middle")