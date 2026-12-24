
import math
from numbers import Real

import pandas as pd


def detect_outliers(
    df: pd.DataFrame,
    columns=None,
    multiplier: float = 1.5
) -> dict:
    """
    Detect potential outliers using the IQR method.

    Args:
        df: Input DataFrame.
        columns: Numerical columns to inspect.
                 If None, all eligible numerical columns are inspected.
        multiplier: IQR multiplier used to calculate boundaries.

    Returns:
        Dictionary containing:
            - method
            - multiplier
            - column_results
            - outlier_row_count
            - outlier_rows
            - has_outliers

    The original DataFrame is never modified.
    """

    # 1. Validate the multiplier.
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, Real)
        or not math.isfinite(float(multiplier))
        or multiplier <= 0
    ):
        raise ValueError(
            "Multiplier must be a positive finite number."
        )

    # 2. Select columns automatically or validate user selection.
    if columns is None:
        selected_columns = [
            column for column in df.select_dtypes(include="number").columns
            if not pd.api.types.is_bool_dtype(df[column])
            and not pd.api.types.is_complex_dtype(df[column])
        ]

    else:
        if isinstance(columns, str):
            raise ValueError(
                "Columns must be provided as a list of column names."
            )

        if not isinstance(columns, (list, tuple)):
            raise ValueError(
                "Columns must be provided as a list of column names."
            )

        if len(columns) == 0:
            raise ValueError(
                "At least one column must be selected."
            )

        if len(set(columns)) != len(columns):
            raise ValueError(
                "Selected columns must not contain duplicates."
            )

        invalid_columns = [
            column for column in columns
            if column not in df.columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Columns do not exist: {invalid_columns}"
            )

        selected_columns = list(columns)

    if not selected_columns:
        raise ValueError(
            "No eligible numerical columns found for outlier detection."
        )

    # 3. Validate selected column data types.
    for column in selected_columns:
        if (
            not pd.api.types.is_numeric_dtype(df[column])
            or pd.api.types.is_bool_dtype(df[column])
            or pd.api.types.is_complex_dtype(df[column])
        ):
            raise ValueError(
                f"Column '{column}' must contain real numerical values."
            )

    # 4. Prepare results.
    column_results = {}
    overall_outlier_mask = pd.Series(
        False,
        index=df.index
    )

    # 5. Calculate IQR boundaries for each selected column.
    for column in selected_columns:

        series = df[column].dropna()

        # Handle columns containing only missing values.
        if series.empty:
            column_results[column] = {
                "q1": None,
                "q3": None,
                "iqr": None,
                "lower_bound": None,
                "upper_bound": None,
                "outlier_count": 0,
                "outlier_indices": []
            }
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        # 6. Identify outliers.
        outlier_mask = (
            (df[column] < lower_bound)
            | (df[column] > upper_bound)
        ).fillna(False)

        overall_outlier_mask |= outlier_mask

        outlier_rows = df.loc[outlier_mask]

        # 7. Store column-level results.
        column_results[column] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": int(outlier_mask.sum()),
            "outlier_indices": outlier_rows.index.tolist()
        }

    # 8. Collect rows containing at least one outlier.
    all_outlier_rows = df.loc[overall_outlier_mask].copy()

    return {
        "method": "IQR",
        "multiplier": multiplier,
        "column_results": column_results,
        "outlier_row_count": int(overall_outlier_mask.sum()),
        "outlier_rows": all_outlier_rows,
        "has_outliers": not all_outlier_rows.empty
    }

