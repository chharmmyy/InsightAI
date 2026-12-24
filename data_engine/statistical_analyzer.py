
"""Statistical analysis and anomaly detection utilities."""

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)


def _validate_dataframe(df):
    """Validate the input DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("DataFrame cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names.")


def _validate_threshold(threshold):
    """Validate the Z-score threshold."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError("Threshold must be a positive finite number.")


def _select_numeric_columns(df, columns=None):
    """Select eligible numerical columns."""
    if columns is None:
        selected = [
            column
            for column in df.columns
            if is_numeric_dtype(df[column].dtype)
            and not is_bool_dtype(df[column].dtype)
            and not is_complex_dtype(df[column].dtype)
        ]
    else:
        if isinstance(columns, str):
            columns = [columns]

        if not isinstance(columns, (list, tuple)):
            raise TypeError("Columns must be a list, tuple, or None.")

        if len(columns) != len(set(columns)):
            raise ValueError("Requested columns must not contain duplicates.")

        missing = [column for column in columns if column not in df.columns]

        if missing:
            raise ValueError(f"Columns not found: {missing}")

        invalid = [
            column
            for column in columns
            if not is_numeric_dtype(df[column].dtype)
            or is_bool_dtype(df[column].dtype)
            or is_complex_dtype(df[column].dtype)
        ]

        if invalid:
            raise ValueError(
                f"Columns must have eligible numerical types: {invalid}"
            )

        selected = list(columns)

    return selected


def _get_finite_values(series):
    """Return finite numerical values, excluding missing and infinite values."""
    numeric_values = pd.to_numeric(series, errors="coerce")
    finite_mask = np.isfinite(numeric_values.astype(float))

    return numeric_values[finite_mask].astype(float)


def analyze_distribution(df, columns=None):
    """
    Generate distribution statistics for numerical columns.

    Uses sample variance and sample standard deviation (ddof=1).
    Missing and infinite values are excluded from calculations.
    """
    _validate_dataframe(df)
    selected_columns = _select_numeric_columns(df, columns)

    results = {}

    for column in selected_columns:
        series = df[column]
        values = _get_finite_values(series)

        count = len(values)
        missing_count = int(series.isna().sum())
        non_finite_count = int(
            (series.notna() & ~np.isfinite(
                pd.to_numeric(series, errors="coerce").astype(float)
            )).sum()
        )

        if count == 0:
            results[column] = {
                "count": 0,
                "missing_count": missing_count,
                "non_finite_count": non_finite_count,
                "mean": None,
                "median": None,
                "variance": None,
                "std_dev": None,
                "min": None,
                "max": None,
                "q1": None,
                "q3": None,
                "skewness": None,
                "kurtosis": None,
                "warning": "No finite observations available.",
            }
            continue

        results[column] = {
            "count": count,
            "missing_count": missing_count,
            "non_finite_count": non_finite_count,
            "mean": float(values.mean()),
            "median": float(values.median()),
            "variance": (
                float(values.var(ddof=1)) if count >= 2 else None
            ),
            "std_dev": (
                float(values.std(ddof=1)) if count >= 2 else None
            ),
            "min": float(values.min()),
            "max": float(values.max()),
            "q1": float(values.quantile(0.25)),
            "q3": float(values.quantile(0.75)),
            "skewness": (
                float(values.skew()) if count >= 3 else None
            ),
            "kurtosis": (
                float(values.kurt()) if count >= 4 else None
            ),
            "warning": (
                "Insufficient observations for some statistics."
                if count < 4
                else None
            ),
        }

    return results


def detect_zscore_anomalies(df, columns=None, threshold=3.0):
    """
    Detect numerical anomalies using the Z-score method.

    An observation is flagged when its absolute Z-score is
    greater than the specified threshold.

    Original DataFrame values are never modified.
    """
    _validate_dataframe(df)
    _validate_threshold(threshold)

    selected_columns = _select_numeric_columns(df, columns)

    results = {}

    for column in selected_columns:
        values = _get_finite_values(df[column])
        count = len(values)

        result = {
            "threshold": float(threshold),
            "total_observations": count,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "anomaly_indices": [],
            "anomalies": [],
            "warning": None,
        }

        if count < 2:
            result["warning"] = (
                "Insufficient observations to calculate Z-scores."
            )
            results[column] = result
            continue

        mean = values.mean()
        std_dev = values.std(ddof=1)

        if std_dev == 0 or not np.isfinite(std_dev):
            result["warning"] = (
                "Z-scores cannot be calculated because "
                "standard deviation is zero or undefined."
            )
            results[column] = result
            continue

        z_scores = (values - mean) / std_dev
        anomaly_mask = z_scores.abs() > threshold

        anomaly_values = values[anomaly_mask]
        anomaly_scores = z_scores[anomaly_mask]

        anomalies = [
            {
                "index": index,
                "value": float(value),
                "z_score": float(score),
            }
            for index, value, score in zip(
                anomaly_values.index,
                anomaly_values,
                anomaly_scores,
            )
        ]

        anomaly_count = len(anomalies)

        result.update({
            "anomaly_count": anomaly_count,
            "anomaly_percentage": (
                float((anomaly_count / count) * 100)
            ),
            "anomaly_indices": [
                item["index"] for item in anomalies
            ],
            "anomalies": anomalies,
        })

        results[column] = result

    return results


def generate_anomaly_insights(df, columns=None, threshold=3.0):
    """
    Generate a structured summary of Z-score anomaly findings.

    Anomalies are statistical flags for investigation, not
    automatic evidence of incorrect data.
    """
    anomaly_results = detect_zscore_anomalies(
        df,
        columns=columns,
        threshold=threshold,
    )

    total_anomalies = sum(
        result["anomaly_count"]
        for result in anomaly_results.values()
    )

    total_observations = sum(
        result["total_observations"]
        for result in anomaly_results.values()
    )

    column_insights = {}

    for column, result in anomaly_results.items():
        count = result["anomaly_count"]
        percentage = result["anomaly_percentage"]

        if result["warning"]:
            status = "not_analyzed"
        elif count == 0:
            status = "no_anomalies_detected"
        elif percentage >= 10:
            status = "high_anomaly_rate"
        else:
            status = "anomalies_detected"

        column_insights[column] = {
            "status": status,
            "anomaly_count": count,
            "total_observations": result["total_observations"],
            "anomaly_percentage": percentage,
            "anomaly_indices": result["anomaly_indices"],
            "warning": result["warning"],
            "explanation": (
                f"{count} observation(s) exceeded the absolute "
                f"Z-score threshold of {threshold}."
                if count
                else (
                    "No observations exceeded the Z-score threshold."
                    if not result["warning"]
                    else result["warning"]
                )
            ),
        }

    overall_percentage = (
        float(total_anomalies / total_observations * 100)
        if total_observations
        else 0.0
    )

    return {
        "method": "z_score",
        "threshold": float(threshold),
        "columns_analyzed": list(anomaly_results.keys()),
        "total_anomalies": total_anomalies,
        "total_observations": total_observations,
        "overall_anomaly_percentage": overall_percentage,
        "column_insights": column_insights,
        "interpretation": (
            "Anomalies are statistical candidates for investigation. "
            "They are not automatically data errors."
        ),
    }
