
import pandas as pd


SUPPORTED_TREND_AGGREGATIONS = {
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count"
}

FREQUENCY_ALIASES = {
    "daily": "D",
    "weekly": "W",
    "monthly": "ME",
    "quarterly": "QE",
    "yearly": "YE"
}


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Validate the input DataFrame."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.columns.duplicated().any():
        raise ValueError(
            "Trend analysis does not support duplicate column names."
        )


def _validate_column(df: pd.DataFrame, column: str) -> None:
    """Check whether a requested column exists."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")


def _validate_numeric_metric(df: pd.DataFrame, metric: str) -> None:
    """Ensure the selected metric contains real numerical data."""

    _validate_column(df, metric)

    series = df[metric]

    if (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_complex_dtype(series)
    ):
        raise ValueError(
            f"Metric '{metric}' must be numerical."
        )


def aggregate_trend(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    frequency: str = "monthly",
    aggregation: str = "sum"
) -> pd.DataFrame:
    """
    Aggregate a numerical metric over time.

    Supported frequencies:
        daily, weekly, monthly, quarterly, yearly

    Supported aggregations:
        sum, mean, median, min, max, count

    Invalid dates raise an error.
    Rows with missing dates are excluded.
    The original DataFrame is never modified.
    """

    _validate_dataframe(df)
    _validate_column(df, date_column)
    _validate_numeric_metric(df, metric)

    if frequency not in FREQUENCY_ALIASES:
        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    if aggregation not in SUPPORTED_TREND_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )

    if date_column == metric:
        raise ValueError(
            "Date column and metric column must be different."
        )

    working_df = df[[date_column, metric]].copy()

    try:
        working_df[date_column] = pd.to_datetime(
            working_df[date_column],
            errors="raise"
        )
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(
            f"Column '{date_column}' contains invalid date values."
        ) from error

    # Rows without dates cannot be assigned to a time period.
    working_df = working_df.dropna(subset=[date_column])

    result_column = f"{aggregation}_{metric}"

    if working_df.empty:
        return pd.DataFrame(
            columns=["period", result_column]
        )

    # Preserve missing values instead of treating an entirely
    # missing period as having a total of zero.
    if aggregation == "sum":
        aggregation_function = (
            lambda values: values.sum(min_count=1)
        )
    else:
        aggregation_function = aggregation

    rule = FREQUENCY_ALIASES[frequency]

    result = (
        working_df
        .set_index(date_column)
        .resample(rule)[metric]
        .agg(aggregation_function)
        .reset_index()
    )

    result = result.rename(
        columns={
            date_column: "period",
            metric: result_column
        }
    )

    return result


def calculate_growth(
    df: pd.DataFrame,
    value_column: str
) -> pd.DataFrame:
    """
    Calculate absolute and percentage change between periods.

    The first period has no previous period, so its changes are NaN.
    Percentage change is NaN when the previous value is zero.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.columns.duplicated().any():
        raise ValueError(
            "Growth analysis does not support duplicate column names."
        )

    _validate_column(df, value_column)

    values = df[value_column]

    if (
        not pd.api.types.is_numeric_dtype(values)
        or pd.api.types.is_bool_dtype(values)
        or pd.api.types.is_complex_dtype(values)
    ):
        raise ValueError(
            f"Column '{value_column}' must be numerical."
        )

    result = df.copy(deep=True)

    previous_values = values.shift(1)

    absolute_change = values - previous_values

    percentage_change = (
        absolute_change / previous_values.abs()
    ) * 100

    # A percentage change from zero is undefined.
    percentage_change = percentage_change.where(
        previous_values.notna() & previous_values.ne(0)
    )

    result["absolute_change"] = absolute_change
    result["percentage_change"] = percentage_change

    return result


def calculate_moving_average(
    df: pd.DataFrame,
    value_column: str,
    window: int = 3
) -> pd.DataFrame:
    """
    Calculate a rolling moving average.

    A complete window is required before a value is returned.
    For example, a window of 3 means the first two values are NaN.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.columns.duplicated().any():
        raise ValueError(
            "Moving average does not support duplicate column names."
        )

    _validate_column(df, value_column)

    values = df[value_column]

    if (
        not pd.api.types.is_numeric_dtype(values)
        or pd.api.types.is_bool_dtype(values)
        or pd.api.types.is_complex_dtype(values)
    ):
        raise ValueError(
            f"Column '{value_column}' must be numerical."
        )

    if (
        isinstance(window, bool)
        or not isinstance(window, int)
        or window <= 0
    ):
        raise ValueError(
            "Window must be a positive integer."
        )

    result = df.copy(deep=True)

    result[f"moving_average_{window}"] = (
        values.rolling(
            window=window,
            min_periods=window
        ).mean()
    )

    return result


def classify_trend(
    values,
    threshold: float = 1.0
) -> dict:
    """
    Classify the overall direction using the first and last
    valid observations.

    Threshold represents the minimum percentage change
    required to classify a trend as increasing or decreasing.

    This is a simple endpoint comparison, not a statistical
    significance test.
    """

    if isinstance(values, pd.Series):
        series = values

    else:
        try:
            series = pd.Series(values)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Values must be a Series or an iterable of numbers."
            ) from error

    if (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_complex_dtype(series)
    ):
        raise ValueError("Trend values must be numerical.")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not pd.notna(threshold)
        or not pd.api.types.is_number(threshold)
        or threshold < 0
    ):
        raise ValueError(
            "Threshold must be a non-negative number."
        )

    valid_values = series.dropna()

    if len(valid_values) < 2:
        return {
            "direction": "insufficient_data",
            "percentage_change": None,
            "first_value": (
                valid_values.iloc[0]
                if len(valid_values) == 1
                else None
            ),
            "last_value": (
                valid_values.iloc[-1]
                if len(valid_values) == 1
                else None
            )
        }

    first_value = valid_values.iloc[0]
    last_value = valid_values.iloc[-1]

    if first_value == 0:
        percentage_change = None

        if last_value > first_value:
            direction = "increasing"
        elif last_value < first_value:
            direction = "decreasing"
        else:
            direction = "stable"

    else:
        percentage_change = (
            (last_value - first_value)
            / abs(first_value)
        ) * 100

        if percentage_change > threshold:
            direction = "increasing"

        elif percentage_change < -threshold:
            direction = "decreasing"

        else:
            direction = "stable"

    return {
        "direction": direction,
        "percentage_change": percentage_change,
        "first_value": first_value,
        "last_value": last_value
    }


def analyze_trend(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    frequency: str = "monthly",
    aggregation: str = "sum",
    moving_average_window: int = 3,
    threshold: float = 1.0
) -> dict:
    """
    Perform a complete historical trend analysis.

    Steps:
        1. Aggregate the metric over time.
        2. Calculate period-over-period growth.
        3. Calculate the moving average.
        4. Classify the overall trend direction.

    Returns structured analytical results.
    """

    trend_data = aggregate_trend(
        df=df,
        date_column=date_column,
        metric=metric,
        frequency=frequency,
        aggregation=aggregation
    )

    value_column = f"{aggregation}_{metric}"

    growth_data = calculate_growth(
        trend_data,
        value_column
    )

    moving_average_data = calculate_moving_average(
        growth_data,
        value_column,
        window=moving_average_window
    )

    direction = classify_trend(
        trend_data[value_column],
        threshold=threshold
    )

    return {
        "frequency": frequency,
        "aggregation": aggregation,
        "metric": metric,
        "period_count": len(trend_data),
        "trend_direction": direction,
        "trend_data": moving_average_data
    }
