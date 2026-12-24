import pandas as pd


def detect_duplicates(
    df: pd.DataFrame,
    subset=None,
    keep: str = "first"
) -> dict:
    """
    Detect duplicate rows in a DataFrame.

    Args:
        df: Input DataFrame.
        subset: Columns to consider when identifying duplicates.
                If None, all columns are considered.
        keep: Which occurrence to treat as original.
              Options: 'first', 'last', or False.

    Returns:
        Dictionary containing duplicate information.
    """

    if subset is not None:
        if isinstance(subset, str):
            raise ValueError(
                "Subset must be a list of column names."
            )

        invalid_columns = [
            column for column in subset
            if column not in df.columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Columns do not exist: {invalid_columns}"
            )

        if len(subset) == 0:
            raise ValueError(
                "Subset cannot be empty."
            )

    if keep not in ("first", "last", False):
        raise ValueError(
            "Keep must be 'first', 'last', or False."
        )

    duplicate_mask = df.duplicated(
        subset=subset,
        keep=keep
    )

    duplicate_rows = df.loc[duplicate_mask].copy()

    return {
        "duplicate_count": int(duplicate_mask.sum()),
        "duplicate_rows": duplicate_rows,
        "has_duplicates": not duplicate_rows.empty
    }


def remove_duplicates(
    df: pd.DataFrame,
    subset=None,
    keep: str = "first"
) -> pd.DataFrame:
    """
    Remove duplicate rows from a DataFrame.

    The original DataFrame remains unchanged.

    Args:
        df: Input DataFrame.
        subset: Columns to consider when identifying duplicates.
        keep: Which occurrence to retain.
              Options: 'first', 'last', or False.

    Returns:
        DataFrame without the selected duplicate rows.
    """

    result = detect_duplicates(
        df,
        subset=subset,
        keep=keep
    )

    cleaned_df = df.drop_duplicates(
        subset=subset,
        keep=keep
    ).copy()

    return cleaned_df