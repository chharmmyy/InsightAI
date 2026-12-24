
import pandas as pd


SUPPORTED_AGGREGATIONS = {
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count",
    "std"
}

SUPPORTED_FILTER_OPERATORS = {
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
    "isin",
    "isna",
    "notna"
}

SUPPORTED_CORRELATION_METHODS = {
    "pearson",
    "spearman",
    "kendall"
}


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Validate the input dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.columns.duplicated().any():
        raise ValueError(
            "Analysis does not support duplicate column names."
        )


def _validate_column(df: pd.DataFrame, column: str) -> None:
    """Check whether a column exists."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")


def _is_numeric_column(series: pd.Series) -> bool:
    """Identify real numeric columns, excluding boolean and complex data."""

    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and not pd.api.types.is_complex_dtype(series)
    )


def _get_numeric_columns(df: pd.DataFrame) -> list:
    """Return all supported numerical columns."""

    return [
        column
        for column in df.columns
        if _is_numeric_column(df[column])
    ]


def descriptive_statistics(
    df: pd.DataFrame,
    columns=None
) -> dict:
    """
    Calculate descriptive statistics for numerical columns.

    Returns count, mean, median, standard deviation,
    minimum, maximum, and sum.
    """

    _validate_dataframe(df)

    if columns is None:
        selected_columns = _get_numeric_columns(df)

    else:
        if isinstance(columns, str):
            selected_columns = [columns]

        elif isinstance(columns, (list, tuple)):
            selected_columns = list(columns)

        else:
            raise ValueError(
                "Columns must be a string, list, or tuple."
            )

        if not selected_columns:
            raise ValueError("At least one column must be selected.")

        if len(selected_columns) != len(set(selected_columns)):
            raise ValueError("Duplicate column selections are not allowed.")

        for column in selected_columns:
            _validate_column(df, column)

            if not _is_numeric_column(df[column]):
                raise ValueError(
                    f"Column '{column}' must be numerical."
                )

    results = {}

    for column in selected_columns:
        series = df[column]

        results[column] = {
            "count": int(series.count()),
            "mean": series.mean(),
            "median": series.median(),
            "std": series.std(),
            "min": series.min(),
            "max": series.max(),
            "sum": series.sum()
        }

    return {
        "columns_analyzed": selected_columns,
        "statistics": results
    }


def group_by_aggregate(
    df: pd.DataFrame,
    group_by,
    metric: str,
    aggregation: str = "sum"
) -> pd.DataFrame:
    """
    Group data by one or more columns and aggregate a metric.

    Supported aggregations:
        sum, mean, median, min, max, count, std
    """

    _validate_dataframe(df)

    if isinstance(group_by, str):
        group_columns = [group_by]

    elif isinstance(group_by, (list, tuple)):
        group_columns = list(group_by)

    else:
        raise ValueError(
            "group_by must be a column name, list, or tuple."
        )

    if not group_columns:
        raise ValueError("At least one grouping column is required.")

    if len(group_columns) != len(set(group_columns)):
        raise ValueError("Duplicate grouping columns are not allowed.")

    for column in group_columns:
        _validate_column(df, column)

    _validate_column(df, metric)

    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )

    if aggregation != "count" and not _is_numeric_column(df[metric]):
        raise ValueError(
            f"Aggregation '{aggregation}' requires a numerical metric."
        )

    result = (
        df.groupby(
            group_columns,
            dropna=False,
            sort=False
        )[metric]
        .agg(aggregation)
        .reset_index(name=f"{aggregation}_{metric}")
    )

    return result


def sort_data(
    df: pd.DataFrame,
    column: str,
    ascending: bool = True
) -> pd.DataFrame:
    """
    Sort a dataset by a selected column.

    Missing values remain at the bottom.
    The original dataset is not modified.
    """

    _validate_dataframe(df)
    _validate_column(df, column)

    if not isinstance(ascending, bool):
        raise ValueError("ascending must be a boolean.")

    return df.sort_values(
        by=column,
        ascending=ascending,
        na_position="last",
        kind="stable"
    ).copy()


def filter_data(
    df: pd.DataFrame,
    column: str,
    operator: str,
    value=None
) -> pd.DataFrame:
    """
    Filter rows using a controlled comparison operator.

    Supported operators:
        eq, ne, gt, gte, lt, lte,
        contains, isin, isna, notna
    """

    _validate_dataframe(df)
    _validate_column(df, column)

    if operator not in SUPPORTED_FILTER_OPERATORS:
        raise ValueError(
            f"Unsupported filter operator: {operator}"
        )

    series = df[column]

    if operator == "isna":
        mask = series.isna()

    elif operator == "notna":
        mask = series.notna()

    elif operator == "contains":

        if value is None:
            raise ValueError("A search value is required.")

        mask = (
            series.astype("string")
            .str.contains(
                str(value),
                case=False,
                regex=False,
                na=False
            )
        )

    elif operator == "isin":

        if not isinstance(value, (list, tuple, set)):
            raise ValueError(
                "The isin operator requires a list, tuple, or set."
            )

        mask = series.isin(value)

    else:

        if value is None:
            raise ValueError("A comparison value is required.")

        try:
            if operator == "eq":
                mask = series == value

            elif operator == "ne":
                mask = series != value

            elif operator == "gt":
                mask = series > value

            elif operator == "gte":
                mask = series >= value

            elif operator == "lt":
                mask = series < value

            elif operator == "lte":
                mask = series <= value

        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Cannot apply '{operator}' to column '{column}': {error}"
            ) from error

    return df.loc[mask.fillna(False)].copy()


def correlation_analysis(
    df: pd.DataFrame,
    columns=None,
    method: str = "pearson"
) -> pd.DataFrame:
    """
    Calculate correlations between numerical columns.

    Supported methods:
        pearson, spearman, kendall
    """

    _validate_dataframe(df)

    if method not in SUPPORTED_CORRELATION_METHODS:
        raise ValueError(
            f"Unsupported correlation method: {method}"
        )

    if columns is None:
        selected_columns = _get_numeric_columns(df)

    else:
        if isinstance(columns, str):
            raise ValueError(
                "Correlation requires at least two numerical columns."
            )

        if not isinstance(columns, (list, tuple)):
            raise ValueError(
                "Columns must be provided as a list or tuple."
            )

        selected_columns = list(columns)

        if len(selected_columns) < 2:
            raise ValueError(
                "Correlation requires at least two numerical columns."
            )

        if len(selected_columns) != len(set(selected_columns)):
            raise ValueError("Duplicate column selections are not allowed.")

        for column in selected_columns:
            _validate_column(df, column)

            if not _is_numeric_column(df[column]):
                raise ValueError(
                    f"Column '{column}' must be numerical."
                )

    if len(selected_columns) < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    return df[selected_columns].corr(method=method)


def top_bottom_records(
    df: pd.DataFrame,
    column: str,
    n: int = 5,
    largest: bool = True
) -> pd.DataFrame:
    """
    Return the top or bottom N records based on a numerical column.
    """

    _validate_dataframe(df)
    _validate_column(df, column)

    if not _is_numeric_column(df[column]):
        raise ValueError(
            f"Column '{column}' must be numerical."
        )

    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer.")

    if not isinstance(largest, bool):
        raise ValueError("largest must be a boolean.")

    return df.nlargest(
        n,
        columns=column,
        keep="first"
    ).copy() if largest else df.nsmallest(
        n,
        columns=column,
        keep="first"
    ).copy()
