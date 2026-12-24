import pandas as pd
from numbers import Real


def handle_missing_values(
    df: pd.DataFrame,
    column: str,
    strategy: str,
    value=None
) -> pd.DataFrame:
    """
    Handle missing values in a selected DataFrame column.

    The original DataFrame is never modified.

    Supported strategies:
        fill_mean: Replace missing values with the column mean.
        fill_median: Replace missing values with the column median.
        fill_value: Replace missing values with a custom value.
        drop_rows: Remove rows where the selected column is missing.

    Returns:
        A cleaned copy of the DataFrame.

    Raises:
        ValueError: If the column or strategy is invalid,
                    or if the operation is not suitable.
    """

    # 1. Check whether the selected column exists.
    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    # 2. Work on a copy to preserve the original dataset.
    cleaned_df = df.copy()

    # 3. Handle mean imputation.
    if strategy == "fill_mean":

        if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
            raise ValueError(
                "Mean can only be used with numeric columns."
            )

        mean_value = cleaned_df[column].mean()

        if pd.isna(mean_value):
            raise ValueError(
                "Cannot calculate mean because the column has no valid values."
            )

        cleaned_df[column] = cleaned_df[column].fillna(mean_value)

    # 4. Handle median imputation.
    elif strategy == "fill_median":

        if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
            raise ValueError(
                "Median can only be used with numeric columns."
            )

        median_value = cleaned_df[column].median()

        if pd.isna(median_value):
            raise ValueError(
                "Cannot calculate median because the column has no valid values."
            )

        cleaned_df[column] = cleaned_df[column].fillna(median_value)

    # 5. Handle custom-value imputation.
    elif strategy == "fill_value":

        if value is None:
            raise ValueError(
                "A replacement value must be provided."
            )

        if (
            pd.api.types.is_numeric_dtype(cleaned_df[column])
            and (
                isinstance(value, bool)
                or not isinstance(value, Real)
            )
        ):
            raise ValueError(
                "A numeric replacement value is required for this column."
            )

        cleaned_df[column] = cleaned_df[column].fillna(value)

    # 6. Remove rows with missing values in the selected column.
    elif strategy == "drop_rows":

        cleaned_df = cleaned_df.dropna(subset=[column])

    # 7. Reject unsupported strategies.
    else:
        raise ValueError(
            f"Unsupported cleaning strategy: {strategy}"
        )

    return cleaned_df